"""第 3 步：让神经网络来学。

同样是《西游记》、同样是"猜下一个字"，这次不数数：
模型一开始是一堆随机数字，每猜一批字就算一次 loss，再把每个数字往"让 loss 变小"的方向挪一点点。

A. 只看前 1 个字：能不能靠训练学到和数数一样的东西？看 loss 一步步降下来。
B. 看前 4 个字：数数做不到（表格会爆炸），神经网络能不能做到？
   先不加任何防护直接练，会看到它开始死记硬背（过拟合）；再加上防护重练一次。
C. 打开模型看看：它给每个字学出来的向量，哪些字彼此相像。

运行：.venv/bin/python journey/lab/step03_neural.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step02_bigram import SMOOTH, load_text, show  # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CTX = 4  # B 部分看前几个字
DIM = 64  # 每个字用几个数字表示
BATCH = 1024


class Prev1(nn.Module):
    """只看前 1 个字：查出它的向量，再算出下一个字的打分。"""

    def __init__(self, V: int):
        super().__init__()
        self.emb = nn.Embedding(V, DIM)
        self.out = nn.Linear(DIM, V)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.out(self.emb(ctx[:, -1]))


class PrevN(nn.Module):
    """看前 CTX 个字：把几个字的向量拼起来，过一层隐藏层，再算下一个字的打分。

    dropout：训练时随机遮掉一部分数字，逼模型不能只靠个别线索死记。
    """

    def __init__(self, V: int, dropout: float):
        super().__init__()
        self.emb = nn.Embedding(V, DIM)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(CTX * DIM, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, V)
        )

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.drop(self.emb(ctx)).flatten(1))


def windows(data: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """对每个位置 i，取前 CTX 个字当题目，第 i 个字当答案。"""
    ctx = torch.stack([data[pos - CTX + k] for k in range(CTX)], dim=1)
    return ctx, data[pos]


@torch.no_grad()
def val_loss(model: nn.Module, val: torch.Tensor) -> float:
    model.eval()
    pos = torch.arange(CTX, len(val), device=DEVICE)
    total = 0.0
    for chunk in pos.split(8192):
        x, y = windows(val, chunk)
        total += F.cross_entropy(model(x), y, reduction="sum").item()
    model.train()
    return total / len(pos)


@torch.no_grad()
def write(model: nn.Module, chars: list[str], stoi: dict, start: str, n: int, seed: int = 0) -> str:
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = [stoi[c] for c in start]
    for _ in range(n):
        x = torch.tensor([out[-CTX:]], device=DEVICE)
        p = F.softmax(model(x)[0].float(), dim=-1).cpu()
        out.append(int(torch.multinomial(p, 1, generator=g)))
    model.train()
    return show("".join(chars[i] for i in out))


def train(model, train_ids, val_ids, steps, lr, report, on_report, weight_decay=0.01):
    # weight_decay：每步把所有数字往 0 拉一点，防止个别数字长得太大
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 20)
    g = torch.Generator(device="cpu").manual_seed(0)
    recent = []
    t0 = time.time()
    for step in range(steps + 1):
        if step in report:
            avg = sum(recent) / len(recent) if recent else float("nan")
            on_report(step, avg, val_loss(model, val_ids))
            recent = []
        if step == steps:
            break
        pos = torch.randint(CTX, len(train_ids), (BATCH,), generator=g).to(DEVICE)
        x, y = windows(train_ids, pos)
        loss = F.cross_entropy(model(x), y)  # 猜 → 算扣分
        opt.zero_grad()
        loss.backward()  # 算出每个数字该往哪边挪
        opt.step()  # 挪一小步
        sched.step()
        recent.append(loss.item())
    return time.time() - t0


def main() -> None:
    torch.manual_seed(0)
    text = load_text()
    chars = sorted(set(text))
    V = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.int64)
    split = int(len(ids) * 0.9)
    train_np, val_np = ids[:split], ids[split:]
    train_ids = torch.tensor(train_np, device=DEVICE)
    val_ids = torch.tensor(val_np, device=DEVICE)

    # 第 2 步数数模型的成绩，在同一批考题上算一遍，方便对比
    counts = np.zeros((V, V), dtype=np.int64)
    np.add.at(counts, (train_np[:-1], train_np[1:]), 1)
    probs = (counts + SMOOTH) / (counts + SMOOTH).sum(axis=1, keepdims=True)
    count_loss = float(-np.log(probs[val_np[CTX - 1 : -1], val_np[CTX:]]).mean())
    print(f"设备：{DEVICE}。考试题和第 2 步一样，是没参与训练的后 10%。")
    print(f"对照：完全瞎猜 loss {math.log(V):.2f}，第 2 步数数（看前 1 个字）loss {count_loss:.2f}\n")

    # ---------- A ----------
    m1 = Prev1(V).to(DEVICE)
    n1 = sum(p.numel() for p in m1.parameters())
    wu, kong = stoi["悟"], stoi["空"]
    print(f"A. 神经网络，只看前 1 个字（{n1:,} 个可调的数字；数数的表格有 {V * V:,} 格）")
    print(f"{'训练步数':>8}{'训练 loss':>10}{'考试 loss':>10}   「悟」后面押「空」的概率")
    snaps = {}

    def report1(step, tr, va):
        with torch.no_grad():
            p = F.softmax(m1(torch.tensor([[wu]], device=DEVICE))[0], -1)[kong].item()
        tr_s = f"{tr:.2f}" if tr == tr else "-"
        print(f"{step:>8}{tr_s:>10}{va:>10.2f}   {p:7.2%}")
        if step in (0, 200, 3000):
            snaps[step] = write(m1, chars, stoi, "唐僧", 50, seed=step)

    secs = train(m1, train_ids, val_ids, 3000, 3e-3, {0, 50, 100, 200, 500, 1000, 2000, 3000}, report1)
    print(f"（用时 {secs:.0f} 秒）\n")
    print("同一个开头「唐僧」，训练过程中写出来的字：")
    for step, s in snaps.items():
        print(f"  第 {step:>4} 步：{s}")

    # ---------- B ----------
    print(f"\nB. 神经网络，看前 {CTX} 个字（数数要 {V}^{CTX + 1} ≈ {V ** (CTX + 1):.1e} 格，根本存不下）")

    def report4(step, tr, va):
        tr_s = f"{tr:.2f}" if tr == tr else "-"
        print(f"{step:>8}{tr_s:>10}{va:>10.2f}")

    raw = PrevN(V, dropout=0.0).to(DEVICE)
    n4 = sum(p.numel() for p in raw.parameters())
    print(f"B1. 不加防护直接练（{n4:,} 个可调的数字）")
    print(f"{'训练步数':>8}{'训练 loss':>10}{'考试 loss':>10}")
    secs = train(raw, train_ids, val_ids, 4000, 3e-3, {0, 500, 1000, 2000, 3000, 4000}, report4)
    print(f"（用时 {secs:.0f} 秒）")

    m4 = PrevN(V, dropout=0.2).to(DEVICE)
    print("\nB2. 加上防护（dropout + weight decay）重练")
    print(f"{'训练步数':>8}{'训练 loss':>10}{'考试 loss':>10}")
    marks = {0, 500, 1000, 2000, 4000, 6000, 8000}
    secs = train(m4, train_ids, val_ids, 8000, 3e-3, marks, report4, weight_decay=0.1)
    print(f"（用时 {secs:.0f} 秒）")
    print("\n从「唐僧道：「」开始写：")
    for seed in range(3):
        print(f"  {write(m4, chars, stoi, '唐僧道：「', 60, seed)}")

    # ---------- C ----------
    freq = np.bincount(train_np, minlength=V)
    common = torch.tensor(freq >= 100, device=DEVICE)  # 只在常用字里找，生僻字的向量没练出来
    print(f"\nC. 模型给每个字学出了 {DIM} 个数字。在 {int(common.sum())} 个常用字里，哪些字的数字最像（B2 模型）：")
    emb = F.normalize(m4.emb.weight.detach().float(), dim=1)
    for c in "一東山師說妖哥":
        sim = (emb @ emb[stoi[c]]).masked_fill(~common, -2)
        sim[stoi[c]] = -2
        top = sim.argsort(descending=True)[:6].tolist()
        print(f"  {c} 最像：" + "  ".join(show(chars[i]) for i in top))

if __name__ == "__main__":
    main()
