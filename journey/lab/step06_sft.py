"""第 6 步：从续写到对话（SFT，监督微调）。

第 5 步的模型只会接着往下写小说。这一步拿一小份「问题 → 回答」数据（sft_xiyouji.jsonl）继续训练它：
- 词表里加 3 个特殊记号：<|user|> 用户说话开始、<|assistant|> 助手说话开始、<|end|> 一段话说完。
  真模型也这么做，比如 Qwen 的对话模板是 <|im_start|>user …<|im_end|>（仓库里 src/utils.py 的 format_chat_sft 同理）。
- 每条数据拼成：<|user|>问题<|end|><|assistant|>回答<|end|>
- 只在「回答 + <|end|>」上算 loss：问题是用户给的，不用学；<|end|> 要学，它学会了才知道什么时候停。

A. 训练数据长什么样，哪些字算 loss
B. 训练：100 步，每步 16 条问答 + 16 段小说原文一起学；看训练 loss 和没见过的问法上的 loss
C. 前后对比：同一个问题，第 5 步的模型 vs SFT 之后
D. 考它：见过的问题、换个问法、没教过的事实、书外的问题、问它是谁；
   再查 SFT 之前它知不知道那些没教过的事实
E. 代价：只学问答、不混小说的话，续写小说的本事会被冲掉多少

运行：.venv/bin/python journey/lab/step06_sft.py（约 3 分钟）。要先跑过 step05_gpt.py。
模型存到 data/playground/sft.pt。
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from src.model import MiniLLM, ModelConfig  # noqa: E402
from src.utils import build_optimizers, lr_schedule, set_lr_factor, step_all  # noqa: E402
import step05_gpt as s5  # noqa: E402
from step02_bigram import load_text, show  # noqa: E402

DEVICE = s5.DEVICE
DATA = HERE / "sft_xiyouji.jsonl"
SAVE = ROOT / "data" / "playground" / "sft.pt"
SPECIALS = ["<|user|>", "<|assistant|>", "<|end|>"]
STEPS = 100
BATCH = 16
LR_MULT = 0.2  # 和仓库 src/sft.py 默认一样：微调用比预训练小的学习率
EVAL_EVERY = 20
MIX_LEN = 128  # 混进来的小说每段多长
MAX_REPLY = 80


class Vocab:
    def __init__(self, chars: list[str]):
        self.chars = list(chars) + SPECIALS
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.U, self.A, self.E = (len(chars) + i for i in range(3))

    def text(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)

    def prompt(self, q: str) -> list[int]:
        return [self.U] + [self.stoi[c] for c in q] + [self.E, self.A]

    def example(self, q: str, a: str) -> tuple[list[int], list[int]]:
        """返回 (ids, mask)：mask=1 的位置是要学的（回答和结尾的 <|end|>）。"""
        p = self.prompt(q)
        body = [self.stoi[c] for c in a] + [self.E]
        return p + body, [0] * len(p) + [1] * len(body)


def load_rows() -> list[dict]:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        r["q"], r["a"] = r["messages"][0]["content"], r["messages"][1]["content"]
    return rows


def load_base() -> tuple[MiniLLM, list[str], dict]:
    blob = torch.load(s5.SAVE, map_location=DEVICE, weights_only=False)
    model = MiniLLM(ModelConfig(**blob["config"])).to(DEVICE)
    model.load_state_dict(blob["state"])
    return model.eval(), blob["chars"], blob


def with_specials(base: MiniLLM, n_old: int, seed: int = 0) -> MiniLLM:
    """词表多 3 个位置：原来的参数原样搬过去，新记号的词向量随机、输出层那 3 行从 0 开始。"""
    torch.manual_seed(seed)
    cfg = dataclasses.replace(base.cfg, vocab_size=n_old + len(SPECIALS))
    model = MiniLLM(cfg).to(DEVICE)
    new = model.state_dict()
    for k, v in base.state_dict().items():
        if k == "embed.weight":
            new[k][:n_old] = v
        elif k == "head.weight":
            new[k][:n_old] = v
            new[k][n_old:] = 0
        else:
            new[k] = v
    model.load_state_dict(new)
    return model


def batch(examples: list[tuple[list[int], list[int]]], pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    T = max(len(ids) for ids, _ in examples) - 1
    x = torch.full((len(examples), T), pad, dtype=torch.long)
    y = torch.full((len(examples), T), -100, dtype=torch.long)
    for i, (ids, mask) in enumerate(examples):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1])
        y[i, :n] = torch.tensor([t if m else -100 for t, m in zip(ids[1:], mask[1:])])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def answer_loss(model: MiniLLM, examples, pad: int) -> float:
    model.eval()
    x, y = batch(examples, pad)
    logits, _ = model(x)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
    model.train()
    return loss.item()


def sft(model: MiniLLM, train_ex, val_ex, pad: int, steps: int = STEPS, log=print, lr_mult: float = LR_MULT,
        mix: torch.Tensor | None = None):
    """mix 给了的话，每一步除了 BATCH 条问答，再读 BATCH 段小说原文一起学（防止忘掉怎么写小说）。"""
    opts = build_optimizers(model, "muon", lr_mult=lr_mult)
    off = torch.arange(MIX_LEN + 1, device=DEVICE)
    rng = np.random.default_rng(0)
    history, recent = [], []
    t0 = time.time()
    model.train()
    for step in range(steps + 1):
        if step % EVAL_EVERY == 0 or step == steps:
            tr = sum(recent) / len(recent) if recent else answer_loss(model, train_ex, pad)
            va = answer_loss(model, val_ex, pad)
            recent = []
            history.append((step, tr, va))
            log(f"{step:>6}{tr:>10.2f}{va:>12.2f}{time.time() - t0:>8.0f}s")
        if step == steps:
            break
        set_lr_factor(opts, lr_schedule(step, steps, max(1, steps // 10), schedule="cosine", min_lr_frac=0.05))
        for o in opts:
            o.zero_grad(set_to_none=True)
        x, y = batch([train_ex[i] for i in rng.integers(0, len(train_ex), BATCH)], pad)
        _, loss = model(x, y, return_logits=False)
        recent.append(loss.item())
        if mix is not None:
            s = torch.tensor(rng.integers(0, len(mix) - MIX_LEN - 1, BATCH), device=DEVICE)
            w = mix[s[:, None] + off]
            _, novel = model(w[:, :-1], w[:, 1:], return_logits=False)
            loss = loss + novel
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step_all(model, opts)
    model.eval()
    return history


@torch.no_grad()
def reply(model: MiniLLM, ids: list[int], stop: int | None, n: int = MAX_REPLY, temp: float = 0.0,
          rng: np.random.Generator | None = None) -> tuple[list[int], bool]:
    """从 ids 往下写，遇到 stop 记号就停。temp=0 时每次取概率最高的字。返回 (写出的 id, 是否自己停下)。"""
    model.eval()
    state = model.new_state()
    logits, _ = model(torch.tensor([ids], device=DEVICE), state=state)
    out = []
    for _ in range(n):
        last = logits[0, -1].float()
        if temp == 0:
            nxt = int(last.argmax())
        else:
            p = torch.softmax(last / temp, -1).cpu().numpy().astype(np.float64)
            nxt = int(rng.choice(len(p), p=p / p.sum()))
        if nxt == stop:
            return out, True
        out.append(nxt)
        logits, _ = model(torch.tensor([[nxt]], device=DEVICE), state=state)
    return out, False


def ask(model: MiniLLM, voc: Vocab, q: str) -> tuple[str, bool]:
    ids, stopped = reply(model, voc.prompt(q), voc.E)
    return show(voc.text(ids)), stopped


def base_continue(base: MiniLLM, voc: Vocab, q: str, n: int = 60, seed: int = 0) -> str:
    """第 5 步的模型没见过特殊记号，就用最普通的「問：…⏎答：」格式问它。"""
    ids = [voc.stoi[c] for c in f"問：{q}\n答："]
    out, _ = reply(base, ids, None, n=n, temp=0.8, rng=np.random.default_rng(seed))
    return show(voc.text(out))


KEYS = {"八戒的兵器": "鈀", "沙僧的兵器": "杖", "唐僧的坐騎": "馬", "悟空的老家": "花果山", "八戒的前身": "天蓬"}


def exam_report(model: MiniLLM, voc: Vocab, rows: list[dict], verbose: bool = True) -> dict:
    res = {}
    for kind, title in [("train", "训练里见过的问题"), ("new_phrasing", "换个问法（事实教过，问法没见过）"),
                        ("new_fact", "没教过的事实"), ("refuse", "书外的问题，该说不知道"), ("identity", "问它是谁")]:
        sel = [r for r in rows if (r["split"] == "train") == (kind == "train") and (kind == "train" or r["kind"] == kind)]
        if not sel:
            continue
        right = stopped = 0
        lines = []
        for r in sel:
            out, st = ask(model, voc, r["q"])
            ok = KEYS[r["topic"]] in out if kind == "new_fact" else out == r["a"]
            right += ok
            stopped += st
            lines.append(f"     {'✓' if ok else '✗'} {r['q']} → {out}{'' if st else ' …（没停）'}")
        res[kind] = (right, stopped, len(sel))
        if verbose:
            print(f"   {title}：{right}/{len(sel)} 答对，{stopped}/{len(sel)} 自己停下")
            shown = lines if kind != "train" else lines[:3]
            if kind == "new_phrasing":
                shown = [line for line in lines if "✗" in line][:6] + [line for line in lines if "✓" in line][:3]
            for line in shown:
                print(line)
    return res


@torch.no_grad()
def knows(base: MiniLLM, voc: Vocab, rows: list[dict]) -> list[tuple[dict, int, int, str]]:
    """SFT 之前，在「問：…⏎答：」后面，把所有标准答案挨个打分（平均每字 loss），看正确答案排第几。"""
    answers = sorted({r["a"] for r in rows if r["kind"] in ("fact", "new_phrasing", "new_fact")})
    out = []
    for r in [r for r in rows if r["kind"] == "new_fact"]:
        prompt = [voc.stoi[c] for c in f"問：{r['q']}\n答："]
        scored = []
        for a in answers:
            ids = prompt + [voc.stoi[c] for c in a]
            logits, _ = base(torch.tensor([ids], device=DEVICE))
            lp = torch.log_softmax(logits[0, len(prompt) - 1 : -1].float(), -1)
            scored.append((-lp[torch.arange(len(a)), torch.tensor(ids[len(prompt):], device=DEVICE)].mean().item(), a))
        scored.sort()
        out.append((r, [a for _, a in scored].index(r["a"]) + 1, len(answers), scored[0][1]))
    return out


def main() -> None:
    torch.manual_seed(0)
    rows = load_rows()
    base, chars, blob = load_base()
    voc = Vocab(chars)
    text = load_text()
    split = int(len(text) * 0.9)
    novel_train = torch.tensor([voc.stoi[c] for c in text[:split]], device=DEVICE)
    novel_val = torch.tensor([voc.stoi[c] for c in text[split:]], device=DEVICE)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["kind"] == "new_phrasing"]
    train_ex = [voc.example(r["q"], r["a"]) for r in train_rows]
    val_ex = [voc.example(r["q"], r["a"]) for r in val_rows]

    print("A. 训练数据：", f"{len(train_rows)} 条问答（{sum(r['kind'] == 'fact' for r in train_rows)} 条讲书里的事、"
          f"{sum(r['kind'] == 'identity' for r in train_rows)} 条讲它是谁、{sum(r['kind'] == 'refuse' for r in train_rows)} 条教它说不知道）；"
          f"另外 {len(rows) - len(train_rows)} 条留着考试")
    ids, mask = voc.example(train_rows[0]["q"], train_rows[0]["a"])
    marked = "".join(f"[{voc.chars[t]}]" if m else voc.chars[t] for t, m in zip(ids, mask))
    print(f"   拼好的一条（方括号里的才算 loss）：{marked}")
    print(f"   问答一共 {sum(len(i) for i, _ in train_ex):,} 个字，其中 {sum(sum(m) for _, m in train_ex):,} 个算 loss；"
          f"第 5 步预训练读了 {s5.BATCH * s5.SEQ * blob['info']['step']:,} 个字")

    model = with_specials(base, len(chars))
    print(f"\nB. SFT：从第 5 步的模型出发，{STEPS} 步，每步 {BATCH} 条问答 + {BATCH} 段小说原文，学习率是预训练的 {LR_MULT}")
    print(f"{'步数':>6}{'训练 loss':>10}{'换个问法 loss':>12}{'用时':>9}")
    history = sft(model, train_ex, val_ex, voc.E, mix=novel_train)

    print("\nC. 同一个问题，前后对比")
    for q in ["孫悟空的師父是誰？", "豬八戒用甚麼兵器？", "今天天氣怎麼樣？"]:
        print(f"   問：{q}")
        print(f"     第 5 步的模型（只会续写）：{base_continue(base, voc, q)}")
        out, st = ask(model, voc, q)
        print(f"     SFT 之后：{out}{'' if st else ' …（没停）'}")

    print("\nD. 考它（每次取概率最高的字，答案要和标准答案一字不差才算对；没教过的事实只看关键词）")
    res = exam_report(model, voc, rows)
    print("\n   SFT 之前它知道这些事实么？把 39 个标准答案都接在「問：…⏎答：」后面，让第 5 步的模型打分：")
    for r, rank, n, top in knows(base, voc, rows):
        print(f"     {r['q']} 正确答案排第 {rank}/{n}，它觉得最像的是「{top}」")

    print("\nE. 代价：续写小说的考试 loss（第 5 步那份考试题，SFT 之前 {:.2f}）".format(blob["info"]["val"]))
    after = s5.exam(model, novel_val)
    print(f"   问答 + 混小说：{after:.2f}")
    torch.manual_seed(0)
    plain = with_specials(base, len(chars))
    sft(plain, train_ex, val_ex, voc.E, log=lambda s: None)
    plain_after = s5.exam(plain, novel_val)
    print(f"   只学问答：    {plain_after:.2f}")

    SAVE.parent.mkdir(parents=True, exist_ok=True)
    info = {"kind": "sft", "name": "SFT 之后的对话模型", "steps": STEPS, "n_train": len(train_rows),
            "novel_before": blob["info"]["val"], "novel_after": after, "novel_plain": plain_after, "at": time.strftime("%H:%M")}
    torch.save({"chars": chars, "specials": SPECIALS, "info": info, "config": dataclasses.asdict(model.cfg),
                "state": model.state_dict(), "history": history,
                "exam": {k: list(v) for k, v in res.items()}}, SAVE)


if __name__ == "__main__":
    main()
