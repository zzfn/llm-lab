"""第 4 步：加上 attention，让模型能看前文。

第 3 步的模型最多看前 4 个字，而且第 1 个字和第 4 个字各用一套参数，没法看更远。
attention 让每个字自己去前文里找"跟我有关的字"：
  每个字算出 Q（我在找什么）、K（我能提供什么）、V（我的内容），
  用 Q 和前面所有字的 K 打分，softmax 变成权重，再按权重把它们的 V 加起来。
这个模型一次能看前 64 个字。

A. 训练：考试 loss 和第 2、3 步比
B. 前文越长，猜得越准吗：同一个模型，只看前 k 个字时的考试 loss
C. 它在看哪里：打开 attention 权重
D. 前后连得上吗：句号后面该不该关引号；自己写的文字里引号配不配得上

运行：.venv/bin/python journey/lab/step04_attention.py（约 3 分钟）
练好的模型存到 data/playground/attn.pt，实验台可以直接用。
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
import step03_neural as s3  # noqa: E402
from step02_bigram import SMOOTH, load_text, show  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SAVE = ROOT / "data" / "playground" / "attn.pt"
DEVICE = s3.DEVICE
BLOCK = 64  # 一次最多看前面多少个字
DIM = 128
HEADS = 4
LAYERS = 2


class SelfAttention(nn.Module):
    """多头自注意力，按公式手写：softmax(Q·Kᵀ / √d + mask) · V"""

    def __init__(self, dropout: float):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)  # 一次算出 Q、K、V
        self.proj = nn.Linear(DIM, DIM)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(BLOCK, BLOCK, dtype=torch.bool)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        hd = C // HEADS
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, HEADS, hd).transpose(1, 2) for t in (q, k, v))  # (B, 头, T, hd)
        score = q @ k.transpose(-2, -1) / math.sqrt(hd)  # 每个字对每个字的相关分数
        score = score.masked_fill(~self.mask[:T, :T], float("-inf"))  # 不许偷看后面的字
        weight = F.softmax(score, dim=-1)  # 变成权重，每行加起来是 1
        y = self.drop(weight) @ v  # 按权重把前面各字的内容加起来
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.proj(y), weight


class Block(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(DIM)
        self.attn = SelfAttention(dropout)
        self.ln2 = nn.LayerNorm(DIM)
        self.mlp = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM), nn.Dropout(dropout))

    def forward(self, x):
        a, w = self.attn(self.ln1(x))
        x = x + a  # attention：字和字之间交换信息
        x = x + self.mlp(self.ln2(x))  # MLP：每个字自己加工
        return x, w


class AttnLM(nn.Module):
    def __init__(self, V: int, dropout: float = 0.2):
        super().__init__()
        self.tok = nn.Embedding(V, DIM)  # 每个字的向量（第 3 步见过）
        self.pos = nn.Embedding(BLOCK, DIM)  # 每个位置的向量：告诉模型字的先后
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(dropout) for _ in range(LAYERS))
        self.ln = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, V, bias=False)
        self.head.weight = self.tok.weight  # 输入和输出共用一张字表，省一半参数
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        # 随机数要小：一开始每个字的概率差不多，loss 从"完全瞎猜"附近起步
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, want_weights: bool = False):
        T = idx.shape[1]
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        weights = []
        for blk in self.blocks:
            x, w = blk(x)
            weights.append(w)
        logits = self.head(self.ln(x))
        return (logits, weights) if want_weights else logits


def batch(data: torch.Tensor, n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    start = torch.randint(0, len(data) - BLOCK - 1, (n,), generator=g).to(data.device)
    offs = torch.arange(BLOCK, device=data.device)
    x = data[start[:, None] + offs]
    return x, data[start[:, None] + offs + 1]


@torch.no_grad()
def exam(model: AttnLM, val: torch.Tensor) -> float:
    """考试：窗口每次挪 32 个字，只算后 32 个位置，这样每个字都看得到前面 32~63 个字。"""
    model.eval()
    half = BLOCK // 2
    starts = torch.arange(0, len(val) - BLOCK - 1, half, device=val.device)
    offs = torch.arange(BLOCK, device=val.device)
    total, n = 0.0, 0
    for chunk in starts.split(512):
        x, y = val[chunk[:, None] + offs], val[chunk[:, None] + offs + 1]
        logits = model(x)[:, half:]
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[:, half:].reshape(-1), reduction="sum").item()
        n += y[:, half:].numel()
    model.train()
    return total / n


@torch.no_grad()
def loss_by_context(model: AttnLM, val: torch.Tensor) -> np.ndarray:
    """从窗口开头算起，第 t 个位置正好只看得到 t+1 个字（含它自己）。返回每个位置的平均 loss。"""
    model.eval()
    starts = torch.arange(0, len(val) - BLOCK - 1, BLOCK // 8, device=val.device)
    offs = torch.arange(BLOCK, device=val.device)
    sums = torch.zeros(BLOCK, device=val.device)
    for chunk in starts.split(512):
        x, y = val[chunk[:, None] + offs], val[chunk[:, None] + offs + 1]
        logits = model(x)
        sums += F.cross_entropy(logits.transpose(1, 2), y, reduction="none").sum(0)
    model.train()
    return (sums / len(starts)).cpu().numpy()


def train(model, train_ids, val_ids, steps, report, on_report, lr=2e-3, bs=64):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    )
    g = torch.Generator(device="cpu").manual_seed(0)
    recent, t0 = [], time.time()
    for step in range(steps + 1):
        if step in report:
            avg = sum(recent) / len(recent) if recent else float("nan")
            on_report(step, avg, exam(model, val_ids))
            recent = []
        if step == steps:
            break
        x, y = batch(train_ids, bs, g)
        logits = model(x)  # 64 个位置同时猜，一次算完（第 1 课讲的训练并行）
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        recent.append(loss.item())
    return time.time() - t0


@torch.no_grad()
def generate(model, ids: list[int], n: int, ctx: int, rng: np.random.Generator, pad: int) -> list[int]:
    model.eval()
    ids = list(ids)
    for _ in range(n):
        x = torch.tensor([([pad] * ctx + ids)[-ctx:]], device=DEVICE)
        out = model(x)
        logits = out[0, -1] if out.dim() == 3 else out[0]
        p = F.softmax(logits.float(), -1).cpu().numpy().astype(np.float64)
        ids.append(int(rng.choice(len(p), p=p / p.sum())))
    return ids


def quote_errors(text: str) -> tuple[int, int]:
    """数引号配对：「 要等到 」 才能再开；」 前面必须有没关的 「。返回 (开引号数, 出错数)。"""
    depth, opens, errors = 0, 0, 0
    for c in text:
        if c == "「":
            opens += 1
            if depth:
                errors += 1
            depth = 1
        elif c == "」":
            if not depth:
                errors += 1
            depth = 0
    return opens, errors


def main() -> None:
    torch.manual_seed(0)
    text = load_text()
    chars = sorted(set(text))
    V = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.int64)
    split = int(len(ids) * 0.9)
    train_ids = torch.tensor(ids[:split], device=DEVICE)
    val_ids = torch.tensor(ids[split:], device=DEVICE)
    counts = np.zeros((V, V), dtype=np.int64)
    np.add.at(counts, (ids[: split - 1], ids[1:split]), 1)
    vals = ids[split:]
    count_loss = float(-np.log((counts[vals[:-1], vals[1:]] + SMOOTH) / (counts[vals[:-1]].sum(1) + SMOOTH * V)).mean())

    # ---------- A ----------
    model = AttnLM(V).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"A. attention 模型：{LAYERS} 层，每层 {HEADS} 个头，一次看前 {BLOCK} 个字，{n_params:,} 个可调的数字")
    print(f"   对照：数数（看前 1 个字）{count_loss:.2f}；第 3 步神经网络（看前 4 个字）约 4.72")
    print(f"{'训练步数':>8}{'训练 loss':>10}{'考试 loss':>10}")

    def report(step, tr, va):
        print(f"{step:>8}{(f'{tr:.2f}' if tr == tr else '-'):>10}{va:>10.2f}")

    STEPS = 5000
    secs = train(model, train_ids, val_ids, STEPS, {0, 250, 500, 1000, 2000, 3000, 4000, 5000}, report)
    final = exam(model, val_ids)
    print(f"（用时 {secs:.0f} 秒）考试 loss {final:.2f} ≈ 每次在 {math.exp(final):.0f} 个字里猜")
    SAVE.parent.mkdir(parents=True, exist_ok=True)
    info = {"kind": "attn", "name": f"attention，看前 {BLOCK} 个字", "val": final, "params": n_params, "at": time.strftime("%H:%M")}
    torch.save({"chars": chars, "info": info, "state": model.state_dict()}, SAVE)

    # ---------- B ----------
    curve = loss_by_context(model, val_ids)
    print("\nB. 同一个模型，只让它看到最近 k 个字时的考试 loss：")
    for k in [1, 2, 4, 8, 16, 32, 64]:
        print(f"   看 {k:>2} 个字：{curve[k - 1]:.2f}  " + "█" * int((curve[k - 1] - 3.5) * 10))

    # ---------- C ----------
    model.eval()
    probe = "行者道：「師父，你且在此坐著，等老孫去看看是甚麼妖怪。」"
    x = torch.tensor([[stoi[c] for c in probe]], device=DEVICE)
    with torch.no_grad():
        logits, weights = model(x, want_weights=True)
    probs = F.softmax(logits[0], -1)
    print(f"\nC. 它在看哪里。句子：{probe}")
    for target in ["孫", "」"]:
        t = probe.index(target, 5) - 1  # 在这个位置猜 target
        heads = [(layer, h, weights[layer][0, h, t, : t + 1].cpu().numpy()) for layer in range(LAYERS) for h in range(HEADS)]
        avg = np.mean([w for _, _, w in heads], axis=0)
        layer, h, w = max(heads, key=lambda t: t[2].max())
        fmt = lambda w: "  ".join(f"{show(probe[i])}{w[i]:.0%}" for i in np.argsort(w)[::-1][:4])  # noqa: E731
        print(f"   读到「{probe[: t + 1][-6:]}」要猜「{target}」（押了 {probs[t, stoi[target]].item():.0%}）")
        print(f"     8 个头平均：{fmt(avg)}")
        print(f"     最专注的头（第 {layer + 1} 层第 {h + 1} 个）：{fmt(w)}")

    # ---------- D ----------
    print("\nD. 前后连得上吗")
    mlp = s3.PrevN(V, dropout=0.2).to(DEVICE)
    print("   （先按第 3 步的配方重练一个「看前 4 个字」的模型做对照）")
    s3.train(mlp, train_ids, val_ids, 8000, 3e-3, set(), lambda *a: None, weight_decay=0.1)
    mlp.eval()

    # D1：考试文本里每个句号后面，模型押「」」的概率，按"引号开着/没开着"分开平均
    real = text[split:]
    is_open, depth = [], 0
    for c in real:
        depth = 1 if c == "「" else 0 if c == "」" else depth
        is_open.append(depth)
    pos = [i for i, c in enumerate(real) if c in "。！？" and BLOCK <= i < len(real) - 1]
    nxt = np.array([real[i + 1] == "」" for i in pos])
    opened = np.array([is_open[i] for i in pos], dtype=bool)
    close = stoi["」"]

    @torch.no_grad()
    def p_close(m, ctx):
        out = []
        for k in range(0, len(pos), 512):
            idx = torch.tensor([pos[j] for j in range(k, min(k + 512, len(pos)))], device=DEVICE)
            x = val_ids[idx[:, None] + torch.arange(-ctx + 1, 1, device=DEVICE)]
            lg = m(x)
            lg = lg[:, -1] if lg.dim() == 3 else lg
            out.append(F.softmax(lg.float(), -1)[:, close].cpu().numpy())
        return np.concatenate(out)

    print(f"   考试文本里有 {len(pos):,} 个句号（。！？），其中 {opened.sum():,} 个在引号里面。句号后面接「」」的比例：")
    print(f"     书里真实：在引号里 {nxt[opened].mean():.0%}，不在引号里 {nxt[~opened].mean():.0%}")
    for name, m, ctx in [("看前 4 个字的模型", mlp, s3.CTX), ("attention 模型", model, BLOCK)]:
        pc = p_close(m, ctx)
        print(f"     {name}平均押：在引号里 {pc[opened].mean():.0%}，不在引号里 {pc[~opened].mean():.0%}")

    # D2：让两个模型各写 40 段，数引号配对
    print("\n   各写 40 段、每段 300 字，引号「」配对对不对：")
    rng = np.random.default_rng(0)
    seeds = [[stoi[c] for c in "行者道：「"], [stoi[c] for c in "唐僧"], [stoi[c] for c in "那妖精"]]
    o, e = quote_errors(real)
    print(f"     书里真实的文字：{o} 个「，配错 {e} 处（{1 - e / max(o, 1):.0%} 正确）")
    for name, m, ctx in [("看前 4 个字的模型", mlp, s3.CTX), ("attention 模型", model, BLOCK)]:
        outs = ["".join(chars[i] for i in generate(m, seeds[k % 3], 300, ctx, rng, stoi["\n"])) for k in range(40)]
        o, e = (sum(v) for v in zip(*(quote_errors(t) for t in outs)))
        print(f"     {name}：{o} 个「，配错 {e} 处（{1 - e / max(o, 1):.0%} 正确）")
        print(f"       例：{show(outs[0][:110])}")

if __name__ == "__main__":
    main()
