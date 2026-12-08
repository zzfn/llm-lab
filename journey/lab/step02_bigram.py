"""第 2 步：最笨的语言模型——只看前一个字。

不用神经网络：数一数《西游记》里每个字后面最常跟哪个字，然后照着这个规律写字。
同时算一个分数（loss），看它比"瞎猜"强多少。后面几步的模型都用同一个分数比较。

运行：.venv/bin/python journey/lab/step02_bigram.py
语料：data/corpus/xiyouji/pg23962.txt（Project Gutenberg 公版《西游记》，繁体）
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "xiyouji" / "pg23962.txt"
SMOOTH = 0.01  # 打分时给没见过的组合一点概率，否则 loss 会变成无穷大


def load_text() -> str:
    raw = CORPUS.read_text(encoding="utf-8")
    body = raw.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
    lines = [ln.strip().strip("　") for ln in body.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def show(s: str) -> str:
    return s.replace("\n", "⏎")


def main() -> None:
    text = load_text()
    chars = sorted(set(text))
    V = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.int64)
    split = int(len(ids) * 0.9)
    train, val = ids[:split], ids[split:]
    print(f"全书 {len(text):,} 个字，其中不同的字 {V:,} 个")
    print(f"前 90% 用来数（{len(train):,} 字），后 10% 留着考试（{len(val):,} 字）\n")

    # 数：counts[a, b] = 字 a 后面紧跟字 b 出现了几次
    counts = np.zeros((V, V), dtype=np.int32)
    np.add.at(counts, (train[:-1], train[1:]), 1)

    print("每个字后面最常跟的字（在训练部分里数出来的）：")
    for c in "孫悟師妖唐":
        row = counts[stoi[c]]
        top = np.argsort(row)[::-1][:5]
        total = row.sum()
        tops = "  ".join(f"{show(chars[j])} {row[j] / total:.0%}" for j in top)
        print(f"  {c} 后面：{tops}   （共 {total:,} 次）")

    # 写字用真实数出来的比例；打分用加了平滑的版本
    rows = counts.sum(axis=1, keepdims=True)
    probs = (counts + SMOOTH) / (counts + SMOOTH).sum(axis=1, keepdims=True)
    sample = np.where(rows > 0, counts / np.maximum(rows, 1), probs)

    rng = np.random.default_rng(42)
    out = list("唐僧")
    for _ in range(120):
        out.append(chars[rng.choice(V, p=sample[stoi[out[-1]]])])
    print("\n按概率抽字，从「唐僧」开始写 120 个字：")
    print("  " + show("".join(out)))

    out = list("行者")
    for _ in range(40):
        out.append(chars[int(np.argmax(sample[stoi[out[-1]]]))])
    print("\n每次都选最常见的那个字，从「行者」开始写 40 个字：")
    print("  " + show("".join(out)))

    # 考试：在没数过的后 10% 上，模型给"真正的下一个字"多大概率
    uniform = math.log(V)
    freq = (np.bincount(train, minlength=V) + SMOOTH) / (len(train) + SMOOTH * V)
    unigram = -np.log(freq[val[1:]]).mean()
    bigram = -np.log(probs[val[:-1], val[1:]]).mean()
    print("\n考试成绩（loss，越低越好；e^loss ≈ 每次相当于在几个字里猜）：")
    print(f"  完全瞎猜：        loss {uniform:.2f}   ≈ 在 {math.exp(uniform):,.0f} 个字里猜")
    print(f"  只看字频：        loss {unigram:.2f}   ≈ 在 {math.exp(unigram):,.0f} 个字里猜")
    print(f"  看前一个字：      loss {bigram:.2f}   ≈ 在 {math.exp(bigram):,.0f} 个字里猜")
    print(f"\n这张表要记住的格子数：{V:,} × {V:,} = {V * V:,}，其中真正出现过的只有 {np.count_nonzero(counts):,} 个")


if __name__ == "__main__":
    main()
