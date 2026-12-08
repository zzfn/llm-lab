"""第 2 步补充：loss 到底怎么算出来的。

拿一句话，看第 2 步的「看前一个字」模型，在每个位置给正确答案押了多少概率、扣了多少分。

运行：.venv/bin/python journey/lab/step02_loss_demo.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step02_bigram import SMOOTH, load_text  # noqa: E402

SENTENCE = "孫悟空道：「師父，那妖精"


def main() -> None:
    text = load_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.int64)
    train = ids[: int(len(ids) * 0.9)]
    V = len(chars)
    counts = np.zeros((V, V), dtype=np.int32)
    np.add.at(counts, (train[:-1], train[1:]), 1)
    probs = (counts + SMOOTH) / (counts + SMOOTH).sum(axis=1, keepdims=True)

    print("扣分规则：这一个字的 loss = -ln(押在正确答案上的概率)")
    for p in [1.0, 0.5, 0.1, 0.01, 0.0001]:
        print(f"  押了 {p:>7.2%}  →  扣 {abs(math.log(p)):.2f} 分")

    print(f"\n句子：{SENTENCE}\n")
    print(f"{'看到':<4}{'要猜':<4}{'押中的概率':>10}{'扣分':>8}   它最想猜的字")
    losses = []
    for a, b in zip(SENTENCE, SENTENCE[1:]):
        row = probs[stoi[a]]
        p = row[stoi[b]]
        loss = -math.log(p)
        losses.append(loss)
        best = chars[int(np.argmax(row))]
        print(f"{a:<5}{b:<5}{p:>10.2%}{loss:>8.2f}   {best}（{row.max():.0%}）")
    avg = sum(losses) / len(losses)
    print(f"\n这句话 {len(losses)} 次猜测，平均扣 {avg:.2f} 分 → 这句的 loss 是 {avg:.2f}")
    print(f"e^{avg:.2f} ≈ {math.exp(avg):.0f}：平均下来，相当于每次在约 {math.exp(avg):.0f} 个字里猜")


if __name__ == "__main__":
    main()
