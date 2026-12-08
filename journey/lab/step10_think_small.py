"""第 10 步（上）：用我们自己的小模型，看"想一想"为什么有用，以及推理能力怎么用强化学习练出来。

任务：猜球游戏。5 个杯子，球一开始在 1 号杯下面，然后两两交换 20 次，问球最后在几号杯下面。
人来做也得一步步跟着记，扫一眼是答不出来的。从零开始练一个小模型（不用《西游记》那个）。

A. 直接写答案 vs 先写过程：同样的模型、同样练 STEPS 步，两种写法
   题目：1;12,35,24,…=          （球在 1 号；先换 1、2 号杯，再换 3、5 号……）
   直接：3
   过程：2,2,4,…|3              （每换一次，写下球现在在几号，最后写答案）
B. 强化学习（RL）：不给标准答案，只告诉它答对 +1、答错 0
   从一个"会写过程、但经常错"的模型出发，每道题让它写 8 遍，
   答对的那几遍往上推、答错的往下压（GRPO，仓库 src/rl_grpo.py 用的是同一个思路）。
C. RL 的前提：模型本来就得偶尔真能做对。只会瞎猜的模型（没练过的、或只会直接写答案的），
   猜对也拿分，RL 只会把它练成更会瞎猜，学不会跟踪球

运行：.venv/bin/python journey/lab/step10_think_small.py（约 15 分钟）
模型和结果存到 data/playground/think_small.pt，实验台 ⑬ 会用到。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.model import MiniLLM, ModelConfig  # noqa: E402
from src.utils import build_optimizers, lr_schedule, set_lr_factor, step_all  # noqa: E402

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SAVE = ROOT / "data" / "playground" / "think_small.pt"
CHARS = list("12345;,=|E")
STOI = {c: i for i, c in enumerate(CHARS)}
END = STOI["E"]
CUPS = 5
SWAPS = 20
STEPS = 800
BATCH = 128
EVAL_EVERY = 25
N_TEST = 500
MAX_NEW = 2 * SWAPS + 4
CFG = dict(vocab_size=len(CHARS), dim=192, n_layers=4, n_heads=6, n_kv_heads=2, max_seq_len=128, window=128,
           n_streams=1, engram_orders=())  # 普通的小 Transformer：不要多流残差和 Engram


# ---------- 题目和两种写法 ----------

def make_problems(rng: np.random.Generator, n: int) -> list[tuple[int, tuple]]:
    """(球一开始在几号, ((换的两个杯子), …))。"""
    out = []
    for _ in range(n):
        swaps = tuple(tuple(int(c) + 1 for c in rng.choice(CUPS, 2, replace=False)) for _ in range(SWAPS))
        out.append((1, swaps))
    return out


def track(p) -> list[int]:
    """每换一次之后，球在几号。"""
    pos, path = p[0], []
    for x, y in p[1]:
        pos = y if pos == x else x if pos == y else pos
        path.append(pos)
    return path


def question(p) -> str:
    return f"{p[0]};" + ",".join(f"{x}{y}" for x, y in p[1]) + "="


def right(p) -> str:
    return str(track(p)[-1])


def answer_text(p, style: str) -> str:
    return (right(p) if style == "direct" else ",".join(map(str, track(p))) + "|" + right(p)) + "E"


def final_answer(out: str) -> str:
    """从模型写的东西里取最后的答案：过程写法取 | 后面的。"""
    return out.split("E", 1)[0].rsplit("|", 1)[-1]


def encode(s: str) -> list[int]:
    return [STOI[c] for c in s]


def decode(ids: list[int]) -> str:
    return "".join(CHARS[i] for i in ids)


# ---------- 训练和考试 ----------

def new_model(seed: int = 0) -> MiniLLM:
    torch.manual_seed(seed)
    return MiniLLM(ModelConfig(**CFG)).to(DEVICE)


def batch_of(problems, style: str) -> tuple[torch.Tensor, torch.Tensor]:
    """只在回答部分算 loss（和第 6 步 SFT 一样，题目不用学）。"""
    seqs = [(encode(question(p)), encode(answer_text(p, style))) for p in problems]
    T = max(len(q) + len(r) for q, r in seqs) - 1
    x = torch.full((len(seqs), T), END, dtype=torch.long)
    y = torch.full((len(seqs), T), -100, dtype=torch.long)
    for i, (q, r) in enumerate(seqs):
        ids = q + r
        x[i, : len(ids) - 1] = torch.tensor(ids[:-1])
        y[i, len(q) - 1 : len(ids) - 1] = torch.tensor(r)
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def write(model: MiniLLM, problems, temp: float = 0.0, copies: int = 1, seed: int = 0) -> list[str]:
    """一批题一起写（题目长度都一样，不用补齐），用 KV cache。temp=0 每次选最可能的。"""
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    qs = [encode(question(p)) for p in problems for _ in range(copies)]
    state = model.new_state()
    logits, _ = model(torch.tensor(qs, device=DEVICE), state=state)
    outs = torch.zeros((len(qs), 0), dtype=torch.long, device=DEVICE)
    done = torch.zeros(len(qs), dtype=torch.bool, device=DEVICE)
    for _ in range(MAX_NEW):
        last = logits[:, -1].float()
        if temp == 0:
            nxt = last.argmax(-1)
        else:
            nxt = torch.multinomial(F.softmax(last / temp, -1).cpu(), 1, generator=gen)[:, 0].to(DEVICE)
        nxt = torch.where(done, torch.full_like(nxt, END), nxt)
        outs = torch.cat([outs, nxt[:, None]], 1)
        done |= nxt == END
        if bool(done.all()):
            break
        logits, _ = model(nxt[:, None], state=state)
    model.train()
    return [decode(row) for row in outs.tolist()]


def score(model: MiniLLM, problems) -> tuple[float, list[str]]:
    outs = write(model, problems)
    ok = [final_answer(o) == right(p) for o, p in zip(outs, problems)]
    return sum(ok) / len(ok), outs


def train(style: str, test, log=print, keep_every: bool = False) -> tuple[MiniLLM, list, dict]:
    model = new_model()
    opts = build_optimizers(model, "muon")
    rng = np.random.default_rng(1)
    hist, snaps, t0 = [], {}, time.time()
    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0:
            acc, _ = score(model, test)
            hist.append((step, acc))
            if keep_every:
                snaps[step] = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
            log(f"{step:>6}{acc:>9.0%}{time.time() - t0:>7.0f}s")
        if step == STEPS:
            break
        set_lr_factor(opts, lr_schedule(step, STEPS, 50, schedule="cosine", min_lr_frac=0.1))
        for o in opts:
            o.zero_grad(set_to_none=True)
        x, y = batch_of(make_problems(rng, BATCH), style)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step_all(model, opts)
    return model, hist, snaps


# ---------- 强化学习：只看答对没有 ----------

def rl(model: MiniLLM, test, steps: int, group: int = 8, n_q: int = 32, lr_mult: float = 0.3, log=print,
       seed: int = 2) -> list[tuple]:
    """GRPO 的简化版：每道题写 group 遍（温度 1），奖励 = 答对 1、答错 0。
    优势 = 这一遍的奖励 − 这道题 group 遍的平均奖励：比平均好的往上推，比平均差的往下压。
    全对或全错的题，优势全是 0，什么也学不到。"""
    opts = build_optimizers(model, "adamw", lr_mult=lr_mult)
    rng = np.random.default_rng(seed)
    hist, t0 = [], time.time()
    for step in range(steps + 1):
        if step % 10 == 0 or step == steps:
            acc, _ = score(model, test)
        problems = make_problems(rng, n_q)
        outs = write(model, problems, temp=1.0, copies=group, seed=step)
        rewards = torch.tensor([float(final_answer(o) == right(p)) for o, p in
                                zip(outs, [p for p in problems for _ in range(group)])])
        r = rewards.view(n_q, group)
        adv = (r - r.mean(1, keepdim=True)).view(-1)
        useful = float((r.std(1) > 0).float().mean())  # 有对有错、能学到东西的题占多少
        if step % 10 == 0 or step == steps:
            hist.append((step, acc, float(rewards.mean()), useful))
            log(f"{step:>6}{acc:>9.0%}{float(rewards.mean()):>10.0%}{useful:>10.0%}{time.time() - t0:>7.0f}s")
        if step == steps or float(adv.abs().sum()) == 0:
            continue
        qs = [encode(question(p)) for p in problems for _ in range(group)]
        seqs = [q + encode(o.split("E", 1)[0] + "E") for q, o in zip(qs, outs)]
        T = max(len(s) for s in seqs) - 1
        x = torch.full((len(seqs), T), END, dtype=torch.long)
        y = torch.full((len(seqs), T), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, : len(s) - 1] = torch.tensor(s[:-1])
            y[i, len(qs[i]) - 1 : len(s) - 1] = torch.tensor(s[len(qs[i]):])
        x, y = x.to(DEVICE), y.to(DEVICE)
        for o in opts:
            o.zero_grad(set_to_none=True)
        logits, _ = model(x)
        lp = -F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), ignore_index=-100,
                              reduction="none").view(y.shape)
        seq_lp = (lp * (y != -100)).sum(1)
        loss = -(adv.to(DEVICE) * seq_lp).sum() / (len(seqs) * MAX_NEW)  # Dr. GRPO：除以固定的长度，不按每条长短归一
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step_all(model, opts)
    return hist


# ---------- 主流程 ----------

def main() -> None:
    test = make_problems(np.random.default_rng(12345), N_TEST)
    blob: dict = {"chars": CHARS, "config": CFG, "cups": CUPS, "swaps": SWAPS, "steps": STEPS, "batch": BATCH}
    n_params = sum(p.numel() for p in new_model().parameters())
    print(f"A. 猜球游戏：{CUPS} 个杯子，球在 1 号，两两交换 {SWAPS} 次。从零练两个一样的小模型（{n_params / 1e6:.2f}M 参数），"
          f"各练 {STEPS} 步、每步 {BATCH} 道新题；考试 {N_TEST} 道没见过的题。瞎猜能对 {1 / CUPS:.0%}")
    p = test[0]
    print(f"   直接写：{question(p)}{answer_text(p, 'direct')[:-1]}")
    print(f"   写过程：{question(p)}{answer_text(p, 'cot')[:-1]}")
    models, hists = {}, {}
    for style, name in [("direct", "直接写答案"), ("cot", "先写过程")]:
        print(f"   {name}：{'步数':>4}{'答对':>8}{'用时':>8}")
        models[style], hists[style], snaps = train(style, test, keep_every=(style == "cot"))
        if style == "cot":
            cot_snaps = snaps
    outs = {}
    for style in ("direct", "cot"):
        acc, outs[style] = score(models[style], test)
        blob.setdefault("acc", {})[style] = acc
    print(f"\n   练完：直接写答对 {blob['acc']['direct']:.0%}（瞎猜 {1 / CUPS:.0%}），先写过程答对 {blob['acc']['cot']:.0%}")
    print("   直接写时它答的分布：" + "、".join(f"{c} 号 {sum(final_answer(o) == c for o in outs['direct'])}" for c in "12345"))
    blob.update({"hist": hists, "examples": [(question(p), right(p), outs["direct"][i], outs["cot"][i]) for i, p in enumerate(test[:20])],
                 "direct_state": {k: v.cpu() for k, v in models["direct"].state_dict().items()},
                 "cot_state": {k: v.cpu() for k, v in models["cot"].state_dict().items()}})

    # B. 强化学习
    cand = [(st, acc) for st, acc in hists["cot"] if 0.3 <= acc <= 0.7]
    start_step, start_acc = cand[0] if cand else min(hists["cot"], key=lambda h: abs(h[1] - 0.5))
    print(f"\nB. 强化学习：从「先写过程」练到第 {start_step} 步的模型出发（答对 {start_acc:.0%}），不给标准答案，只看答没答对")
    print(f"   {'RL 步数':>6}{'考试答对':>8}{'练习答对':>8}{'有对有错的题':>10}{'用时':>7}")
    rl_model = new_model()
    rl_model.load_state_dict({k: v.to(DEVICE) for k, v in cot_snaps[start_step].items()})
    rl_hist = rl(rl_model, test, steps=150)
    _, rl_outs = score(rl_model, test)
    blob.update({"rl_start": start_step, "rl_start_acc": start_acc, "rl_hist": rl_hist,
                 "rl_examples": [rl_outs[i] for i in range(20)],
                 "rl_start_state": cot_snaps[start_step],
                 "rl_state": {k: v.cpu() for k, v in rl_model.state_dict().items()}})

    # C. RL 的前提
    print("\nC1. 从完全没练过的模型直接做 RL（它连格式都不会，偶尔碰巧写出一个数字）")
    print(f"   {'RL 步数':>6}{'考试答对':>8}{'练习答对':>8}{'有对有错的题':>10}{'用时':>7}")
    blob["rl_zero_hist"] = rl(new_model(), test, steps=30)
    print("\nC2. 从「直接写答案」的模型做 RL（它只会瞎猜，猜对也有奖励）")
    print(f"   {'RL 步数':>6}{'考试答对':>8}{'练习答对':>8}{'有对有错的题':>10}{'用时':>7}")
    direct_copy = new_model()
    direct_copy.load_state_dict(models["direct"].state_dict())
    blob["rl_direct_hist"] = rl(direct_copy, test, steps=60)
    SAVE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, SAVE)
    print(f"   结果存到 {SAVE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
