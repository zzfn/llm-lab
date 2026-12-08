"""第 5 步：完整的小 GPT。

直接用 llm-lab 仓库里现成的完整模型（src/model.py 的 MiniLLM，nano 规格）：
RoPE 位置编码、RMSNorm、GQA 注意力、多流残差、Muon 优化器、WSD 学习率……
只把输入换成和前几步一样的"按字切"，这样考试 loss 和前 4 步能直接比。

A. 训练：每 50 步考一次试，看训练 loss 和考试 loss；记下考得最好的那一刻
B. 从乱码到像样：训练过程中不同时刻写出来的字，以及其中最长的一段是不是从书里原样搬来的
C. 成绩对比：数数 → 看 4 个字 → attention → 完整 GPT
D. 前后连得上吗：引号；还有第 4 步没做到的"照抄前文里出现过的名字"

运行：
  .venv/bin/python journey/lab/step05_gpt.py                            # nano 练 1000 步 + 测试（约 25 分钟）
  .venv/bin/python journey/lab/step05_gpt.py --eval-only                # 只用存好的模型做测试
  .venv/bin/python journey/lab/step05_gpt.py --preset pico --steps 400  # 换小一号的模型（约 4 分钟）
nano 存到 data/playground/gpt.pt（考得最好的那一刻），其他规格存到 gpt_<规格>.pt。
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from src.model import MiniLLM, ModelConfig, PRESETS  # noqa: E402
from src.utils import build_optimizers, lr_schedule, set_lr_factor, step_all  # noqa: E402
from step02_bigram import load_text, show  # noqa: E402
from step04_attention import quote_errors  # noqa: E402

SAVE = ROOT / "data" / "playground" / "gpt.pt"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEQ = 256  # 一次看前 256 个字
BATCH = 32
EVAL_EVERY = 50
SAMPLE_AT = {0, 25, 50, 100, 200, 400, 700, 1000}


@torch.no_grad()
def exam(model: MiniLLM, val: torch.Tensor) -> float:
    """考试：窗口每次挪 128 个字，只算后 128 个位置，每个字都看得到前面 128~255 个字。"""
    model.eval()
    half = SEQ // 2
    starts = torch.arange(0, len(val) - SEQ - 1, half, device=val.device)
    offs = torch.arange(SEQ, device=val.device)
    total, n = 0.0, 0
    for chunk in starts.split(32):
        x, y = val[chunk[:, None] + offs], val[chunk[:, None] + offs + 1]
        logits, _ = model(x)
        total += F.cross_entropy(logits[:, half:].reshape(-1, logits.shape[-1]), y[:, half:].reshape(-1), reduction="sum").item()
        n += y[:, half:].numel()
    model.train()
    return total / n


@torch.no_grad()
def generate_many(model: MiniLLM, ids: list[int], copies: int, n: int, rng: np.random.Generator, temp: float = 1.0) -> list[list[int]]:
    """同一个开头并排写 copies 段。用 KV cache：前文算过一次就记住，每步只算新的一个字。"""
    model.eval()
    state = model.new_state()
    logits, _ = model(torch.tensor([ids] * copies, device=DEVICE), state=state)
    outs = [list(ids) for _ in range(copies)]
    for _ in range(n):
        p = F.softmax(logits[:, -1].float() / temp, -1).cpu().numpy().astype(np.float64)
        nxt = [int(rng.choice(p.shape[1], p=row / row.sum())) for row in p]
        for o, j in zip(outs, nxt):
            o.append(j)
        logits, _ = model(torch.tensor(nxt, device=DEVICE)[:, None], state=state)
    model.train()
    return outs


def generate(model: MiniLLM, ids: list[int], n: int, rng: np.random.Generator, temp: float = 1.0) -> list[int]:
    return generate_many(model, ids, 1, n, rng, temp)[0]


def train(model, train_ids, val_ids, steps, chars, stoi, log=print):
    opts = build_optimizers(model, "muon")
    off = torch.arange(SEQ, device=DEVICE)
    g = torch.Generator(device="cpu").manual_seed(0)
    best = (math.inf, -1, None)
    history, samples, recent = [], {}, []
    t0 = time.time()
    seed_ids = [stoi[c] for c in "唐僧道：「"]
    for step in range(steps + 1):
        if step in SAMPLE_AT and step <= steps:
            out = generate(model, seed_ids, 50, np.random.default_rng(step))
            samples[step] = show("".join(chars[i] for i in out))
        if step % EVAL_EVERY == 0 or step == steps:
            va = exam(model, val_ids)
            tr = sum(recent) / len(recent) if recent else float("nan")
            recent = []
            history.append((step, tr, va))
            flag = ""
            if va < best[0]:
                best = (va, step, {k: v.detach().clone() for k, v in model.state_dict().items()})
                flag = " ← 目前最好"
            log(f"{step:>6}{(f'{tr:.2f}' if tr == tr else '-'):>10}{va:>10.2f}{time.time() - t0:>8.0f}s{flag}")
        if step == steps:
            break
        set_lr_factor(opts, lr_schedule(step, steps, 20, schedule="wsd"))
        for o in opts:
            o.zero_grad(set_to_none=True)
        s = torch.randint(0, len(train_ids) - SEQ - 1, (BATCH,), generator=g).to(DEVICE)
        _, loss = model(train_ids[s[:, None] + off], train_ids[s[:, None] + off + 1], return_logits=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step_all(model, opts)
        recent.append(loss.item())
    return best, history, samples


def longest_copy(sample: str, book: str) -> str:
    """sample 里最长的一段、在 book 里原样出现过的文字。"""
    best = ""
    for i in range(len(sample)):
        n = len(best) + 1
        while i + n <= len(sample) and sample[i : i + n] in book:
            best = sample[i : i + n]
            n += 1
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="nano", choices=list(PRESETS))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    PRESET = args.preset
    save = SAVE if PRESET == "nano" else SAVE.with_name(f"gpt_{PRESET}.pt")

    torch.manual_seed(0)
    text = load_text()
    chars = sorted(set(text))
    V = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.int64)
    split = int(len(ids) * 0.9)
    train_ids = torch.tensor(ids[:split], device=DEVICE)
    val_ids = torch.tensor(ids[split:], device=DEVICE)

    cfg = ModelConfig(vocab_size=V, **PRESETS[PRESET])
    model = MiniLLM(cfg).to(DEVICE)
    n_params = model.count_parameters()

    if not args.eval_only:
        epoch_steps = (split) / (BATCH * SEQ)
        print(f"A. 完整小 GPT（llm-lab 的 MiniLLM，{PRESET} 规格）：{cfg.n_layers} 层、宽 {cfg.dim}、{cfg.n_heads} 个头，"
              f"一次看前 {SEQ} 个字，{n_params:,} 个可调的数字")
        print(f"   训练数据 {split:,} 字，每步 {BATCH}×{SEQ} 字，约 {epoch_steps:.0f} 步过一遍全书；共 {args.steps} 步 ≈ {args.steps / epoch_steps:.0f} 遍")
        print(f"{'步数':>6}{'训练 loss':>10}{'考试 loss':>10}{'用时':>9}")
        best, history, samples = train(model, train_ids, val_ids, args.steps, chars, stoi)
        va, step, state = best
        print(f"   考得最好的是第 {step} 步：考试 loss {va:.2f} ≈ 每次在 {math.exp(va):.0f} 个字里猜")
        last = history[-1]
        print(f"   练到最后（第 {last[0]} 步）：训练 loss {last[1]:.2f}，考试 loss {last[2]:.2f}")
        if last[0] > step:
            print(f"   第 {step} 步以后，练习题越做越好，考试却越考越差：它在背书，不是在学规律")
        save.parent.mkdir(parents=True, exist_ok=True)
        info = {"kind": "gpt", "name": f"完整小 GPT（{PRESET}），看前 {SEQ} 个字", "val": va, "step": step,
                "params": n_params, "at": time.strftime("%H:%M")}
        torch.save({"chars": chars, "info": info, "config": dataclasses.asdict(cfg), "state": state,
                    "history": history, "samples": samples}, save)

    blob = torch.load(save, map_location=DEVICE, weights_only=False)
    if blob["samples"]:
        book = text[:split]
        print("\nB. 训练过程中，从「唐僧道：「」开始写的字（后面是其中最长的一段书里原样有的文字）：")
        for s, t in blob["samples"].items():
            body = t.replace("⏎", "\n")[len("唐僧道：「"):]
            c = longest_copy(body, book)
            print(f"   第 {s:>4} 步：{t}")
            print(f"            最长原样搬来的一段：{len(c)} 个字「{show(c)}」")

    model.load_state_dict(blob["state"])
    model.eval()
    va = blob["info"]["val"]

    print(f"\nC. 成绩对比（考试 loss，越低越好；完整小 GPT 用的是第 {blob['info']['step']} 步那一刻）")
    for name, v in [("数数（看 1 个字）", 5.25), ("神经网络（看 4 个字）", 4.72), ("attention（看 64 个字）", 4.34),
                    (f"完整小 GPT（看 {SEQ} 个字）", va)]:
        print(f"   {v:.2f}  ≈ 在 {math.exp(v):>3.0f} 个字里猜  {'█' * int((v - 3) * 10):<24}{name}")

    print("\nD. 前后连得上吗")
    real = text[split:]
    is_open, depth = [], 0
    for c in real:
        depth = 1 if c == "「" else 0 if c == "」" else depth
        is_open.append(depth)
    pos = [i for i, c in enumerate(real) if c in "。！？" and SEQ <= i < len(real) - 1]
    opened = np.array([is_open[i] for i in pos], dtype=bool)
    pc = []
    with torch.no_grad():
        for k in range(0, len(pos), 64):
            idx = torch.tensor(pos[k : k + 64], device=DEVICE)
            logits, _ = model(val_ids[idx[:, None] + torch.arange(-SEQ + 1, 1, device=DEVICE)])
            pc.append(F.softmax(logits[:, -1].float(), -1)[:, stoi["」"]].cpu().numpy())
    pc = np.concatenate(pc)
    print(f"   句号后面押「」」的平均概率：在引号里 {pc[opened].mean():.0%}，不在引号里 {pc[~opened].mean():.0%}"
          f"（书里真实 51% / 0%；attention 62% / 14%）")

    rng = np.random.default_rng(0)
    seeds = [[stoi[c] for c in "行者道：「"], [stoi[c] for c in "唐僧"], [stoi[c] for c in "那妖精"]]
    outs = ["".join(chars[i] for i in o) for k in range(3) for o in generate_many(model, seeds[k], 14 if k == 0 else 13, 300, rng)]
    o, e = (sum(v) for v in zip(*(quote_errors(t) for t in outs)))
    print(f"   写 40 段、每段 300 字：{o} 个「，配错 {e} 处（{1 - e / max(o, 1):.0%} 正确；attention 89%，书里 99%）")

    print("\n   照抄前文里编的名字（书里没有这些名字）：")

    @torch.no_grad()
    def p_next(sentence: str, target: str) -> tuple[float, str]:
        logits, _ = model(torch.tensor([[stoi[c] for c in sentence]], device=DEVICE))
        p = F.softmax(logits[0, -1].float(), -1)
        return p[stoi[target]].item(), show(chars[int(p.argmax())])

    for nm in ["金角猴", "青毛獅", "鐵背狼", "九尾貂", "花皮豹"]:
        a, ta = p_next(f"那洞裏的妖精名叫{nm}。行者道：「這{nm[:2]}", nm[2])
        b, tb = p_next(f"行者道：「這{nm[:2]}", nm[2])
        print(f"     {nm}：前面提过 → 押「{nm[2]}」{a:.0%}（最想猜「{ta}」）；没提过 → {b:.0%}（最想猜「{tb}」）")

    print("\n   随便写几段（温度 0.8）：")
    for k, start in enumerate(["行者道：「", "話說唐僧", "八戒笑道："]):
        out = generate(model, [stoi[c] for c in start], 120, np.random.default_rng(100 + k), temp=0.8)
        print(f"     {show(''.join(chars[i] for i in out))}")


if __name__ == "__main__":
    main()
