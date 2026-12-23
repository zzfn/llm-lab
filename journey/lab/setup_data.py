"""准备 journey/lab/ 实验所需的本地数据（都在 .gitignore 里，不会进仓库）。

做的两件事（已存在则跳过）：
1. 检查 data/corpus/xiyouji/pg23962.txt（Project Gutenberg 公版繁体《西游记》），
   缺失时自动从 Gutenberg 下载并校验起止标记。
2. 检查 data/tokenizer.json（llm-lab 小分词器，词表 768），
   缺失时调用 `python -m src.data_gen --out data --vocab-size 768` 生成。

运行（在仓库根目录）：
    .venv/bin/python journey/lab/setup_data.py
"""
from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "xiyouji" / "pg23962.txt"
TOKENIZER = ROOT / "data" / "tokenizer.json"

CORPUS_URLS = [
    "https://www.gutenberg.org/cache/epub/23962/pg23962.txt",
    "https://www.gutenberg.org/files/23962/23962-0.txt",
]


def has_gutenberg_markers(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1_000_000:
        return False
    text = path.read_text(encoding="utf-8", errors="ignore")
    return "*** START OF" in text and "*** END OF" in text


def ensure_corpus() -> None:
    if has_gutenberg_markers(CORPUS):
        print(f"[ok] 《西游记》语料已就绪：{CORPUS.relative_to(ROOT)} ({CORPUS.stat().st_size / 1e6:.2f} MB)")
        return

    CORPUS.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in CORPUS_URLS:
        print(f"[..] 正在下载《西游记》公版语料：{url}")
        tmp = CORPUS.with_suffix(".tmp")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "llm-lab-setup/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                tmp.write_bytes(resp.read())
            if not has_gutenberg_markers(tmp):
                raise ValueError("下载文件内容不完整或缺少 Project Gutenberg 起止标记")
            tmp.replace(CORPUS)
            print(f"[ok] 已保存到 {CORPUS.relative_to(ROOT)} ({CORPUS.stat().st_size / 1e6:.2f} MB)")
            return
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            print(f"[warn] 下载失败：{exc}")

    print(
        "\n[error] 自动下载失败，请手动把 Project Gutenberg #23962（繁体《西游记》UTF-8 文本）\n"
        f"        保存到：{CORPUS}\n"
        f"        最后错误：{last_err}",
        file=sys.stderr,
    )
    sys.exit(1)


def ensure_tokenizer() -> None:
    if TOKENIZER.exists() and TOKENIZER.stat().st_size > 1000:
        print(f"[ok] 小分词器已就绪：{TOKENIZER.relative_to(ROOT)}")
        return

    print("[..] 未找到 data/tokenizer.json，正在运行 python -m src.data_gen --out data --vocab-size 768 ...")
    subprocess.check_call(
        [sys.executable, "-m", "src.data_gen", "--out", "data", "--vocab-size", "768"],
        cwd=ROOT,
    )
    if not TOKENIZER.exists():
        print("[error] src.data_gen 运行完成，但仍未找到 data/tokenizer.json", file=sys.stderr)
        sys.exit(1)
    print(f"[ok] 已生成 {TOKENIZER.relative_to(ROOT)}")


def main() -> None:
    ensure_corpus()
    ensure_tokenizer()
    print("\n基础数据已全部就绪，可以开始按顺序运行：")
    print("  1) 第 1 步分词对比需要 transformers + huggingface_hub（可先装）：")
    print("     uv pip install --python .venv/bin/python transformers huggingface_hub opencc-python-reimplemented")
    print("  2) 第 2–5 步仅需基础依赖 torch + numpy，可直接运行：")
    print("     .venv/bin/python journey/lab/step02_bigram.py")
    print("  3) 第 8–12 步需 Apple Silicon Mac + mlx-lm：")
    print("     uv pip install --python .venv/bin/python mlx-lm")
    print("  4) 打开交互实验台：")
    print("     .venv/bin/python journey/lab/playground.py")


if __name__ == "__main__":
    main()
