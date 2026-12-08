"""第 7 步加餐：同样的事，用现成框架再做一遍，和手写版比。

第 5～7 步的模型结构和训练流程都是手写的（只用了 PyTorch）。这里换成业界常用的框架：
- Hugging Face transformers：现成的 Qwen3 模型结构（缩小到和第 5 步差不多大），Trainer 负责预训练
- TRL：SFTTrainer 做 SFT，DPOTrainer 做 DPO
- PEFT：LoRA，只训练每层旁边加的一小块低秩矩阵，原来的参数不动
DeepSpeed 不比：它管的是很多张 GPU 一起训练，Mac 只有一块 GPU，它也不支持 Mac。

数据、考试题、字表和前几步完全一样（按字切），只是分词器也按 Hugging Face 的方式包装，对话模板写进分词器里。

A. 预训练：手写 MiniLLM vs Qwen3 结构 + Trainer
B. SFT：手写 vs TRL 全参数 vs TRL + LoRA（都只学问答、不混小说，方便比较忘掉多少）
C. DPO：手写 vs TRL DPOTrainer
D. 代码量和速度

运行：.venv/bin/python journey/lab/step07b_frameworks.py（约 20 分钟）
      加 --reuse 跳过已经练好的阶段。需要先跑完 step05～07，并装好 trl、peft、accelerate、datasets。
模型存到 data/playground/hf/。
"""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import step05_gpt as s5  # noqa: E402
import step06_sft as s6  # noqa: E402
import step07_dpo as s7  # noqa: E402
from step02_bigram import load_text  # noqa: E402

OUT = ROOT / "data" / "playground" / "hf"
DEVICE = s5.DEVICE
SPECIALS = s6.SPECIALS + ["<|pad|>"]
TEMPLATE = ("{% for m in messages %}{% if m['role'] == 'user' %}<|user|>{{ m['content'] }}<|end|>"
            "{% else %}<|assistant|>{{ m['content'] }}<|end|>{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")
PRE_STEPS, PRE_LR = 1000, 1e-3
SFT_STEPS, SFT_LR, LORA_LR = 100, 3e-4, 2e-3
DPO_STEPS, DPO_LR = 60, 3e-5


def quiet() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore")
    logging.getLogger("transformers").setLevel(logging.ERROR)
    import datasets
    import transformers

    transformers.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    datasets.disable_progress_bars()


def mute(trainer):
    """框架默认每次记日志都把一整个字典打印出来，这里关掉，只看我们自己打印的。"""
    from transformers import PrinterCallback

    trainer.remove_callback(PrinterCallback)
    return trainer


# ---------- 分词器和模型：Hugging Face 的写法 ----------

def make_tokenizer(chars: list[str]):
    """按字切的分词器。字表和前几步一样，后面加 4 个特殊记号；对话模板写进分词器。"""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {c: i for i, c in enumerate(chars)} | {s: len(chars) + i for i, s in enumerate(SPECIALS)}
    core = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|pad|>"))
    core.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")  # 每个字单独一块
    core.decoder = decoders.Fuse()
    core.add_special_tokens([AddedToken(s, special=True) for s in SPECIALS])
    tok = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<|end|>", pad_token="<|pad|>", unk_token="<|pad|>",
                                  clean_up_tokenization_spaces=False)
    tok.chat_template = TEMPLATE
    return tok


def prompt_of(tok, q: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)


def make_model(tok):
    """和 Qwen3 同一种结构，缩小到约 1,200 万参数（第 5 步的 MiniLLM 是 1,188 万）。"""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=384, intermediate_size=896, num_hidden_layers=6,
                      num_attention_heads=6, num_key_value_heads=2, head_dim=64, max_position_embeddings=512,
                      tie_word_embeddings=False, bos_token_id=None,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg)


def load_hf(path: Path):
    from transformers import Qwen3ForCausalLM

    return Qwen3ForCausalLM.from_pretrained(path).to(DEVICE).eval()


# ---------- 训练：框架的写法 ----------

def pretrain_hf(tok, ids: np.ndarray, split: int, log) -> tuple[object, list, float]:
    """Trainer 负责循环、优化器、学习率、裁剪梯度。每 50 步它会触发一次考试，我们在那时用统一的考法打分、记下最好的一刻。"""
    from datasets import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments

    T = s5.SEQ
    chunk = lambda a: [a[i : i + T].tolist() for i in range(0, len(a) - T + 1, T)]  # noqa: E731
    train = Dataset.from_dict({"input_ids": chunk(ids[:split])}).map(lambda b: {"labels": b["input_ids"]}, batched=True)
    val = Dataset.from_dict({"input_ids": chunk(ids[split:])}).map(lambda b: {"labels": b["input_ids"]}, batched=True)
    novel_val = torch.tensor(ids[split:], device=DEVICE)
    evals, best = [], {"loss": float("inf"), "state": None}

    class Exam(TrainerCallback):
        t0 = time.time()

        def on_evaluate(self, args, state, control, model=None, **kw):
            va = hf_exam(model, novel_val)
            model.train()
            tr = [h["loss"] for h in state.log_history if "loss" in h and h["step"] == state.global_step]
            evals.append((state.global_step, tr[-1] if tr else None, va))
            flag = ""
            if va < best["loss"]:
                best.update(loss=va, step=state.global_step, state={k: v.detach().clone() for k, v in model.state_dict().items()})
                flag = " ← 目前最好"
            log(f"{state.global_step:>6}{(f'{tr[-1]:.2f}' if tr else '-'):>10}{va:>10.2f}{time.time() - self.t0:>8.0f}s{flag}")

    args = TrainingArguments(
        output_dir=str(OUT / "runs" / "pretrain"), max_steps=PRE_STEPS, per_device_train_batch_size=s5.BATCH,
        per_device_eval_batch_size=64, learning_rate=PRE_LR, lr_scheduler_type="cosine", warmup_steps=20,
        weight_decay=0.1, max_grad_norm=1.0, eval_strategy="steps", eval_steps=50, eval_on_start=True,
        logging_steps=50, save_strategy="no", report_to="none", seed=0, disable_tqdm=True)
    trainer = mute(Trainer(model=make_model(tok), args=args, train_dataset=train, eval_dataset=val, callbacks=[Exam()]))
    result = trainer.train()
    trainer.model.load_state_dict(best["state"])
    return trainer.model, evals, result.metrics["train_runtime"]


def sft_trl(tok, rows: list[dict], out: Path, lora: bool):
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    data = Dataset.from_list([{"prompt": prompt_of(tok, r["q"]), "completion": r["a"] + "<|end|>"} for r in rows])
    args = SFTConfig(output_dir=str(out), max_steps=SFT_STEPS, per_device_train_batch_size=16,
                     learning_rate=LORA_LR if lora else SFT_LR, lr_scheduler_type="cosine", warmup_steps=10,
                     logging_steps=20, save_strategy="no", report_to="none", seed=0, disable_tqdm=True, max_length=128,
                     bf16=False, gradient_checkpointing=False)
    peft = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]) if lora else None
    trainer = mute(SFTTrainer(model=load_hf(OUT / "base"), args=args, train_dataset=data, processing_class=tok, peft_config=peft))
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    result = trainer.train()
    model = trainer.model.merge_and_unload() if lora else trainer.model
    return model, trainable, result.metrics["train_runtime"]


def dpo_trl(tok, pairs: list[dict], out: Path):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    data = Dataset.from_list([{"prompt": prompt_of(tok, p["q"]), "chosen": p["chosen"] + "<|end|>",
                               "rejected": p["rejected"] + "<|end|>"} for p in pairs])
    args = DPOConfig(output_dir=str(out), max_steps=DPO_STEPS, per_device_train_batch_size=16, learning_rate=DPO_LR,
                     beta=s7.BETA, lr_scheduler_type="cosine", warmup_steps=6, logging_steps=10, save_strategy="no",
                     report_to="none", seed=0, disable_tqdm=True, max_length=128, bf16=False, gradient_checkpointing=False)
    trainer = mute(DPOTrainer(model=load_hf(OUT / "sft_full"), args=args, train_dataset=data, processing_class=tok))
    result = trainer.train()
    logs = [h for h in trainer.state.log_history if "rewards/chosen" in h]
    return trainer.model, logs, result.metrics["train_runtime"]


# ---------- 考试：两种模型用同一套题 ----------

@torch.no_grad()
def hf_exam(model, val: torch.Tensor) -> float:
    """和 step05_gpt.exam 一样：每个字都看得到前面 128～255 个字。"""
    model.eval()
    half = s5.SEQ // 2
    starts = torch.arange(0, len(val) - s5.SEQ - 1, half, device=val.device)
    offs = torch.arange(s5.SEQ, device=val.device)
    total, n = 0.0, 0
    for chunk in starts.split(32):
        x, y = val[chunk[:, None] + offs], val[chunk[:, None] + offs + 1]
        logits = model(input_ids=x).logits.float()
        total += F.cross_entropy(logits[:, half:].reshape(-1, logits.shape[-1]), y[:, half:].reshape(-1), reduction="sum").item()
        n += y[:, half:].numel()
    return total / n


def hf_answers(model, tok):
    """返回一个函数：给一组问题，用 model.generate 每次取最可能的字，写到 <|end|> 为止。"""
    @torch.no_grad()
    def run(qs: list[str]) -> list[tuple[str, bool]]:
        model.eval()
        tok.padding_side = "left"
        outs = []
        for i in range(0, len(qs), 64):
            enc = tok([prompt_of(tok, q) for q in qs[i : i + 64]], return_tensors="pt", padding=True,
                      return_token_type_ids=False).to(DEVICE)
            gen = model.generate(**enc, max_new_tokens=s6.MAX_REPLY, do_sample=False,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:].tolist():
                stopped = tok.eos_token_id in row
                row = row[: row.index(tok.eos_token_id)] if stopped else row
                outs.append((tok.decode(row, skip_special_tokens=True), stopped))
        tok.padding_side = "right"
        return outs
    return run


def hand_answers(model, voc):
    def run(qs: list[str]) -> list[tuple[str, bool]]:
        return [(voc.text(out), st) for out, st in (s6.reply(model, voc.prompt(q), voc.E) for q in qs)]
    return run


SFT_KINDS = [("train", "训练里见过的"), ("new_phrasing", "换个问法"), ("new_fact", "没教过的事实"),
             ("refuse", "书外的问题"), ("identity", "问它是谁")]


def sft_scores(answer, rows: list[dict]) -> dict:
    res = {}
    for kind, _ in SFT_KINDS:
        sel = [r for r in rows if (r["split"] == "train") == (kind == "train") and (kind == "train" or r["kind"] == kind)]
        outs = answer([r["q"] for r in sel])
        ok = [(s6.KEYS[r["topic"]] in o) if kind == "new_fact" else o == r["a"] for r, (o, _) in zip(sel, outs)]
        res[kind] = [sum(ok), sum(st for _, st in outs), len(sel)]
    return res


def dpo_scores(answer, gs) -> dict:
    res = {}
    for key, _, items in gs:
        v = [s7.verdict(o, a) for (q, a), (o, _) in zip(items, answer([q for q, _ in items]))]
        res[key] = {k: v.count(k) for k in ("right", "idk", "wrong")}
    return res


def speed(gpt: dict, tok, train_ids: np.ndarray, steps: int = 20) -> tuple[float, float]:
    """同样每步 32×256 个字，只算前向 + 反向 + 更新参数，不算考试，比较每步多少秒。"""
    from src.model import MiniLLM, ModelConfig
    from src.utils import build_optimizers, step_all

    x = torch.tensor(train_ids[: s5.BATCH * (s5.SEQ + 1)].reshape(s5.BATCH, s5.SEQ + 1), device=DEVICE)

    def run(step_fn) -> float:
        for i in range(steps + 3):
            if i == 3:  # 前几步是热身，不计时
                torch.mps.synchronize() if DEVICE.type == "mps" else None
                t0 = time.time()
            step_fn()
        torch.mps.synchronize() if DEVICE.type == "mps" else None
        return (time.time() - t0) / steps

    hand = MiniLLM(ModelConfig(**gpt["config"])).to(DEVICE).train()
    opts = build_optimizers(hand, "muon")

    def hand_step():
        _, loss = hand(x[:, :-1], x[:, 1:], return_logits=False)
        loss.backward()
        step_all(hand, opts)

    hf = make_model(tok).to(DEVICE).train()
    opt = torch.optim.AdamW(hf.parameters(), lr=1e-4)

    def hf_step():
        hf(input_ids=x[:, :-1], labels=x[:, :-1]).loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    return run(hand_step), run(hf_step)


ABLATE_STEPS = 600


def ablate(gpt: dict, ids: np.ndarray, split: int) -> list[dict]:
    """框架版预训练考得更好，是框架的功劳，还是配方（模型结构、优化器）的差别？
    把手写模型改两处分别再练 600 步：一是去掉 mHC 多流残差和 Engram 查表记忆，二是换成和框架一样的 AdamW + cosine。"""
    import dataclasses

    from src.model import MiniLLM, ModelConfig
    from src.utils import build_optimizers, lr_schedule, set_lr_factor, step_all

    train_ids, val_ids = torch.tensor(ids[:split], device=DEVICE), torch.tensor(ids[split:], device=DEVICE)
    base_cfg = ModelConfig(**gpt["config"])
    variants = [
        ("去掉 mHC 和 Engram（还是 Muon）", dataclasses.replace(base_cfg, n_streams=1, engram_orders=()), "muon", 1.0, "wsd"),
        ("结构不变，换成 AdamW + cosine", base_cfg, "adamw", PRE_LR / 3e-4, "cosine"),
    ]
    out = []
    for name, cfg, opt_name, lr_mult, sched in variants:
        torch.manual_seed(0)
        model = MiniLLM(cfg).to(DEVICE)
        opts = build_optimizers(model, opt_name, lr_mult=lr_mult)
        off = torch.arange(s5.SEQ, device=DEVICE)
        g = torch.Generator(device="cpu").manual_seed(0)
        curve, t0 = [], time.time()
        print(f"   {name}：{model.count_parameters() / 1e6:.2f}M 参数")
        for step in range(ABLATE_STEPS + 1):
            if step % s5.EVAL_EVERY == 0:
                curve.append((step, s5.exam(model, val_ids)))
                model.train()
                print(f"{step:>9}{curve[-1][1]:>10.2f}{time.time() - t0:>8.0f}s")
            if step == ABLATE_STEPS:
                break
            set_lr_factor(opts, lr_schedule(step, 1000, 20, schedule=sched))  # 学习率按 1000 步的计划走，和正式训练一样
            for o in opts:
                o.zero_grad(set_to_none=True)
            st = torch.randint(0, len(train_ids) - s5.SEQ - 1, (s5.BATCH,), generator=g).to(DEVICE)
            _, loss = model(train_ids[st[:, None] + off], train_ids[st[:, None] + off + 1], return_logits=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            step_all(model, opts)
        best = min(curve, key=lambda c: c[1])
        out.append({"name": name, "params": model.count_parameters(), "best_step": best[0], "exam": best[1],
                    "curve": curve, "sec_per_step": (time.time() - t0) / ABLATE_STEPS})
    return out


def lines(*fns) -> int:
    return sum(len([ln for ln in inspect.getsource(f).splitlines() if ln.strip() and not ln.strip().startswith("#")]) for f in fns)


# ---------- 主流程 ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="已经练好的阶段直接读，不重练")
    ap.add_argument("--ablate-only", action="store_true", help="只跑 A2：手写模型改结构 / 改优化器的对照实验")
    args = ap.parse_args()
    quiet()
    from transformers import Qwen3ForCausalLM

    text = load_text()
    gpt = torch.load(s5.SAVE, map_location="cpu", weights_only=False)
    chars = gpt["chars"]
    tok = make_tokenizer(chars)
    sample = "<|user|>孫悟空\n是誰？<|end|>"
    expect = [len(chars)] + [chars.index(c) for c in "孫悟空\n是誰？"] + [len(chars) + 2]
    assert tok(sample)["input_ids"] == expect, tok(sample)["input_ids"]
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.int64)
    split = int(len(ids) * 0.9)
    novel_val = torch.tensor(ids[split:], device=DEVICE)
    rows = s6.load_rows()
    unknown = [json.loads(line) for line in s7.UNKNOWN.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]
    summary = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}
    if args.ablate_only:
        print(f"A2. 对照实验：手写模型改一处，练 {ABLATE_STEPS} 步，看考试 loss 最低到多少")
        summary["ablation"] = ablate(gpt, ids, split)
        for a in summary["ablation"]:
            print(f"   {s7.pad(a['name'], 34)}第 {a['best_step']} 步最好，考试 loss {a['exam']:.2f}")
        (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False))
        return

    # A. 预训练
    hand_hist = gpt["history"]
    print(f"A. 预训练：同样 {PRE_STEPS} 步、每步 {s5.BATCH}×{s5.SEQ} 字，每 50 步考一次，留下考得最好的那一刻")
    if args.reuse and (OUT / "base").exists():
        base = load_hf(OUT / "base")
        pre = json.loads((OUT / "pretrain.json").read_text())
    else:
        print(f"   Hugging Face：Qwen3 结构 + Trainer（AdamW，学习率 {PRE_LR}，cosine）")
        print(f"{'步数':>6}{'训练 loss':>10}{'考试 loss':>10}{'用时':>9}")
        model, evals, runtime = pretrain_hf(tok, ids, split, print)
        base = model.to(DEVICE).eval()
        base.save_pretrained(OUT / "base")
        tok.save_pretrained(OUT / "base")
        best = min(evals, key=lambda e: e[2])
        pre = {"evals": evals, "best_step": best[0], "runtime": runtime, "params": base.num_parameters()}
        (OUT / "pretrain.json").write_text(json.dumps(pre))
    pre["exam"] = hf_exam(base, novel_val)
    hand_best = min(hand_hist, key=lambda h: h[2])
    hand_sec, hf_sec = speed(gpt, tok, ids[:split])
    print(f"\n   {s7.pad('', 26)}{s7.pad('参数', 10)}{s7.pad('最好的一刻', 12)}{s7.pad('考试 loss', 11)}每步用时（只算训练）")
    table = [("手写 MiniLLM（第 5 步）", gpt["info"]["params"], hand_best[0], gpt["info"]["val"], hand_sec),
             ("Qwen3 结构 + Trainer", pre["params"], pre["best_step"], pre["exam"], hf_sec)]
    for name, params, best_step, exam, sec in table:
        print(f"   {s7.pad(name, 26)}{s7.pad(f'{params / 1e6:.2f}M', 10)}{s7.pad(f'第 {best_step} 步', 12)}"
              f"{s7.pad(f'{exam:.2f}', 11)}{sec:.3f}s")
    summary["pretrain"] = {"hand": {"params": gpt["info"]["params"], "best_step": hand_best[0], "exam": gpt["info"]["val"],
                                    "sec_per_step": hand_sec, "curve": [[s, (t if t == t else None), v] for s, t, v in hand_hist]},
                           "hf": {"params": pre["params"], "best_step": pre["best_step"], "exam": pre["exam"],
                                  "sec_per_step": hf_sec, "curve": [list(e) for e in pre["evals"]]}}

    # B. SFT
    print(f"\nB. SFT：同样 {len(train_rows)} 条问答、{SFT_STEPS} 步、每步 16 条，都不混小说")
    hand_base, chars_, _ = s6.load_base()
    voc = s6.Vocab(chars_)
    train_ex = [voc.example(r["q"], r["a"]) for r in train_rows]
    val_ex = [voc.example(r["q"], r["a"]) for r in rows if r["kind"] == "new_phrasing"]
    torch.manual_seed(0)
    t0 = time.time()
    hand_sft = s6.with_specials(hand_base, len(chars_))
    s6.sft(hand_sft, train_ex, val_ex, voc.E, log=lambda s: None)
    hand_sft_time = time.time() - t0
    models = {"手写": (hand_answers(hand_sft, voc), s5.exam(hand_sft, torch.tensor(ids[split:], device=DEVICE)),
                     sum(p.numel() for p in hand_sft.parameters()), hand_sft_time)}
    for name, lora, sub in [("TRL 全参数", False, "sft_full"), ("TRL + LoRA", True, "sft_lora")]:
        if args.reuse and (OUT / sub).exists():
            m = load_hf(OUT / sub)
            meta = json.loads((OUT / f"{sub}.json").read_text())
        else:
            m, trainable, runtime = sft_trl(tok, train_rows, OUT / "runs" / sub, lora)
            m = m.to(DEVICE).eval()
            m.save_pretrained(OUT / sub)
            tok.save_pretrained(OUT / sub)
            meta = {"trainable": trainable, "runtime": runtime}
            (OUT / f"{sub}.json").write_text(json.dumps(meta))
        models[name] = (hf_answers(m, tok), hf_exam(m, novel_val), meta["trainable"], meta["runtime"])
    before = {"手写": gpt["info"]["val"], "TRL 全参数": pre["exam"], "TRL + LoRA": pre["exam"]}
    print(f"   {'':<22}" + "".join(f"{n:<16}" for n in models))
    sft_res = {}
    for name, (answer, _, _, _) in models.items():
        sft_res[name] = sft_scores(answer, rows)
    for kind, title in SFT_KINDS:
        n = sft_res["手写"][kind][2]
        print(f"   {s7.pad(f'{title}（{n}）', 22)}" + "".join(f"{f'{sft_res[m][kind][0]} 对，{sft_res[m][kind][1]} 停':<15}" for m in models))
    print(f"   {s7.pad('训练的参数', 22)}" + "".join(f"{f'{v[2] / 1e6:.2f}M':<16}" for v in models.values()))
    print(f"   {s7.pad('续写小说 loss（前→后）', 22)}" + "".join(f"{f'{before[m]:.2f}→{v[1]:.2f}':<16}" for m, v in models.items()))
    print(f"   {s7.pad('用时', 22)}" + "".join(f"{f'{v[3]:.0f}s':<16}" for v in models.values()))
    summary["sft"] = {m: {"scores": sft_res[m], "novel_before": before[m], "novel_after": v[1], "trainable": v[2], "secs": v[3]}
                      for m, v in models.items()}

    # C. DPO
    print(f"\nC. DPO：同样的做法造偏好对（坏回答取各自 SFT 模型自己编的），{DPO_STEPS} 步、每步 16 对、β={s7.BETA}")
    hf_sft = load_hf(OUT / "sft_full")
    sft_answer = hf_answers(hf_sft, tok)
    known = [p for p in s7.build_pairs(hand_base, voc, rows, []) if p["kind"] == "known"]
    unk_train = [r["q"] for r in unknown if r["split"] == "train"]
    made_up = [o for o, _ in sft_answer(unk_train)]
    hf_pairs = known + [{"kind": "unknown", "q": q, "chosen": s7.IDK, "rejected": o} for q, o in zip(unk_train, made_up)]
    if args.reuse and (OUT / "dpo").exists():
        hf_dpo = load_hf(OUT / "dpo")
        dmeta = json.loads((OUT / "dpo.json").read_text())
    else:
        m, logs, runtime = dpo_trl(tok, hf_pairs, OUT / "runs" / "dpo")
        hf_dpo = m.to(DEVICE).eval()
        hf_dpo.save_pretrained(OUT / "dpo")
        tok.save_pretrained(OUT / "dpo")
        dmeta = {"logs": logs, "runtime": runtime}
        (OUT / "dpo.json").write_text(json.dumps(dmeta))
    for h in dmeta["logs"]:
        print(f"   第 {h['step']:>2} 步：好回答奖励 {h['rewards/chosen']:+.2f}，坏回答奖励 {h['rewards/rejected']:+.2f}，好>坏 {h['rewards/accuracies']:.0%}")
    dpo_blob = torch.load(s7.SAVE, map_location="cpu", weights_only=False)
    gs = s7.groups(rows, unknown, dpo_blob["pairs"])
    hand_dpo_res = {k: v["DPO 之后"] for k, v in dpo_blob["exam"].items()}
    hand_sft_res = {k: v["第 6 步（SFT）"] for k, v in dpo_blob["exam"].items()}
    hf_sft_res, hf_dpo_res = dpo_scores(sft_answer, gs), dpo_scores(hf_answers(hf_dpo, tok), gs)
    cols = [("手写 SFT→", hand_sft_res), ("手写 DPO", hand_dpo_res), ("TRL SFT→", hf_sft_res), ("TRL DPO", hf_dpo_res)]
    print("   " + s7.pad("", 30) + "".join(s7.pad(c, 16) for c, _ in cols) + "（对/不知道/错）")
    for key, title, items in gs:
        cells = "".join(s7.pad(f"{r[key]['right']}/{r[key]['idk']}/{r[key]['wrong']}", 16) for _, r in cols)
        print("   " + s7.pad(f"{title}（{len(items)}）", 30) + cells)
    summary["dpo"] = {"hand_sft": hand_sft_res, "hand_dpo": hand_dpo_res, "hf_sft": hf_sft_res, "hf_dpo": hf_dpo_res,
                      "groups": [[k, t, len(i)] for k, t, i in gs], "hf_logs": dmeta["logs"], "hf_secs": dmeta["runtime"]}

    # D. 代码量
    print("\nD. 代码量（不算空行和注释）")
    model_src = len([ln for ln in (ROOT / "src" / "model.py").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")])
    code = [
        ("模型结构", f"src/model.py {model_src} 行", f"make_model {lines(make_model)} 行"),
        ("预训练", f"step05 train/exam {lines(s5.train, s5.exam)} 行", f"pretrain_hf {lines(pretrain_hf)} 行"),
        ("SFT", f"step06 Vocab/batch/sft {lines(s6.Vocab, s6.batch, s6.sft)} 行", f"sft_trl {lines(sft_trl)} 行"),
        ("DPO", f"step07 seq_logp/dpo {lines(s7.seq_logp, s7.dpo)} 行", f"dpo_trl {lines(dpo_trl)} 行"),
    ]
    for part, hand, fw in code:
        print(f"   {s7.pad(part, 10)}手写：{s7.pad(hand, 34)}框架：{fw}")
    summary["code"] = code
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
