"""第 1 步：模型看到的不是字，是一串整数。

把几句话分别交给两个分词器，看它们被切成了什么：
- llm-lab 自己训练的小分词器（词表 768）
- Qwen3.5 的真实分词器（几十万词表）

运行：.venv/bin/python journey/lab/step01_tokens.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from src.tokenizer import ByteBPETokenizer  # noqa: E402

QWEN = "mlx-community/Qwen3.5-0.8B-MLX-4bit"

SAMPLES = [
    "strawberry",
    "我爱北京天安门",
    "大模型是怎么工作的？",
    "12345678 * 87654321",
    "😀",
]

PAIR = (
    "今天天气很好，我们去公园散步吧。",
    "The weather is nice today, let's go for a walk in the park.",
)


def pieces(decode_one, ids: list[int]) -> str:
    """把每个 token 单独解码；只拿到半个汉字时显示成 ▯。"""
    out = []
    for i in ids:
        s = decode_one(i)
        out.append("▯" if "�" in s else s.replace(" ", "␣"))
    return " | ".join(out)


def main() -> None:
    mini = ByteBPETokenizer.load(ROOT / "data" / "tokenizer.json")
    qwen_dir = snapshot_download(QWEN, allow_patterns=["tokenizer*", "*.jinja", "*.json"])
    qwen = AutoTokenizer.from_pretrained(qwen_dir)

    print(f"llm-lab 分词器词表：{mini.vocab_size:,} 个 token")
    print(f"Qwen3.5 分词器词表：{len(qwen):,} 个 token\n")

    for text in SAMPLES:
        m_ids = mini.encode(text)
        q_ids = qwen.encode(text, add_special_tokens=False)
        print(f"原文：{text}   （{len(text)} 个字符，{len(text.encode('utf-8'))} 个字节）")
        print(f"  llm-lab  {len(m_ids):>2} 个 token：{pieces(lambda i: mini.decode([i]), m_ids)}")
        print(f"  Qwen3.5  {len(q_ids):>2} 个 token：{pieces(lambda i: qwen.decode([i]), q_ids)}")
        print(f"  Qwen3.5 实际看到的整数：{q_ids}\n")

    print("同一个意思，中文和英文各要多少 token（Qwen3.5）：")
    for text in PAIR:
        n = len(qwen.encode(text, add_special_tokens=False))
        print(f"  {n:>2} 个 token：{text}")


if __name__ == "__main__":
    main()
