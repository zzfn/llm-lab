"""第 8 步：在 Mac 上跑真模型 Qwen3.5-4B，看 temperature 和 top-p 怎么改变回答。

前面几步的小模型只读过一本《西游记》。这一步换成阿里开源的 Qwen3.5-4B（40 亿参数，4-bit 量化后约 3 GB），
用 Apple 的 MLX 框架在 Mac 的 GPU 上跑。模型本身是现成的，但"每一步怎么从概率里挑一个词"（采样）是我们自己写的，
这样能看清 temperature 和 top-p 到底删掉了哪些候选、改了哪些概率。

A. 跑起来：多大、多快、对话模板长什么样
B. 下一个词的概率：温度怎么把分布变尖或变平，top-p 留下几个候选
C. 温度：同一个问题问 10 次，看答案有多不一样、多通顺
D. top-p：温度很高时，top-p 怎么把胡言乱语挡住
E. 官方推荐的设置跑一遍

运行：.venv/bin/python journey/lab/step08_qwen.py（第一次会下载约 3 GB 模型，之后约 3 分钟）
需要 mlx-lm：uv pip install --python .venv/bin/python mlx-lm
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
SAVE = ROOT / "data" / "playground" / "qwen_sampling.json"
N_SAMPLES = 10
MAX_NEW = 48
ODD = float(np.log(0.01))  # 模型原本给的概率不到 1%，就算怪词


# ---------- 读模型、拼对话模板 ----------

def load_qwen():
    from mlx_lm import load

    model, tok = load(REPO)
    return model, tok


def chat_text(tok, q: str) -> str:
    """把一句话包进 Qwen 的对话模板。这个模型默认会先"思考"一大段再回答（第 10 步再讲），
    这里关掉：enable_thinking=False 时模板会直接放一段空的 <think></think>，让它直接回答。"""
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def chat_ids(tok, q: str) -> list[int]:
    return tok.encode(chat_text(tok, q), add_special_tokens=False)


def stop_ids(tok) -> set[int]:
    ids = set(getattr(tok, "eos_token_ids", None) or [])
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0:
            ids.add(i)
    return ids


def piece(tok, i: int) -> str:
    """单个 token 的文字。有的汉字被拆成两个 token，单独一个解不出来，就显示成 ‹半个字›。"""
    s = tok.decode([i])
    return "‹半个字›" if "�" in s else s


# ---------- 采样：温度和 top-p，自己写 ----------

def shape(logits: mx.array, temp: float, top_p: float, top_k: int = 0) -> tuple[mx.array, mx.array]:
    """logits (B, V) → (调整后的概率, 留下的候选个数)。
    1. 温度：logits 除以 temp 再 softmax。temp<1 分布变尖（强的更强），temp>1 变平（弱的也有机会）。
    2. top-k：只留概率最高的 k 个（k=0 表示不限）。
    3. top-p：按概率从大到小排，累加到 top_p 为止，后面的全部删掉，剩下的重新归一。
    temp=0 表示每次直接取概率最大的那个（贪心）。"""
    if temp == 0:
        best = mx.argmax(logits, axis=-1, keepdims=True)
        p = mx.put_along_axis(mx.zeros(logits.shape), best, mx.ones(best.shape), axis=-1)
        return p, mx.ones(logits.shape[0])
    p = mx.softmax(logits / temp, axis=-1)
    if top_p >= 1.0 and top_k <= 0:
        return p, mx.full((logits.shape[0],), logits.shape[-1])
    order = mx.argsort(-p, axis=-1)
    sp = mx.take_along_axis(p, order, axis=-1)
    keep_sorted = (mx.cumsum(sp, axis=-1) - sp) < top_p  # 前面已经累加够了，才删；第一名永远留下
    if top_k > 0:
        keep_sorted = keep_sorted & (mx.arange(p.shape[-1]) < top_k)
    keep = mx.put_along_axis(mx.zeros(p.shape, dtype=mx.bool_), order, keep_sorted, axis=-1)
    p = mx.where(keep, p, 0.0)
    return p / p.sum(axis=-1, keepdims=True), keep_sorted.sum(axis=-1)


def sample_many(model, tok, q: str, n: int, temp: float, top_p: float = 1.0, max_new: int = MAX_NEW,
                seed: int = 0, prefix: list[int] | None = None, top_k: int = 0) -> list[dict]:
    """同一个问题并排写 n 份。每份记下：文字、是否自己停下、怪词个数、平均留下几个候选。
    怪词 = 模型原本（温度 1、不删候选）觉得可能性不到 1% 的词，却被抽中写了出来。"""
    from mlx_lm.models.cache import make_prompt_cache

    mx.random.seed(seed)
    ids = chat_ids(tok, q) + list(prefix or [])
    stops = stop_ids(tok)
    cache = make_prompt_cache(model)
    logits = model(mx.array([ids] * n), cache=cache)[:, -1, :].astype(mx.float32)
    outs, logps, kept = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)]
    done = [False] * n
    for _ in range(max_new):
        p, k = shape(logits, temp, top_p, top_k)
        nxt = mx.argmax(p, axis=-1) if temp == 0 else mx.random.categorical(mx.log(p))
        lp = mx.take_along_axis(logits - mx.logsumexp(logits, axis=-1, keepdims=True), nxt[:, None], axis=-1)[:, 0]
        mx.eval(nxt, lp, k)
        nxt_l, lp_l, k_l = nxt.tolist(), lp.tolist(), k.tolist()
        for i in range(n):
            if done[i]:
                continue
            if nxt_l[i] in stops:
                done[i] = True
                continue
            outs[i].append(nxt_l[i])
            logps[i].append(lp_l[i])
            kept[i].append(k_l[i])
        if all(done):
            break
        logits = model(nxt[:, None], cache=cache)[:, -1, :].astype(mx.float32)
    res = []
    for i in range(n):
        res.append({"text": tok.decode(outs[i]).strip(), "stopped": done[i], "n_tokens": len(outs[i]),
                    "odd": int(sum(lp < ODD for lp in logps[i])),
                    "kept": float(np.mean(kept[i])) if kept[i] else 0.0})
    return res


def next_dist(model, tok, q: str, prefix: list[int] | None = None, k: int = 12) -> dict:
    """回答已经写了 prefix（一串 token）时，下一个 token 的原始概率（温度 1）。"""
    ids = chat_ids(tok, q) + list(prefix or [])
    logits = model(mx.array([ids]))[:, -1, :].astype(mx.float32)
    p = mx.softmax(logits, axis=-1)[0]
    order = mx.argsort(-p)
    top = order[:k].tolist()
    return {"logits": logits, "top": [(i, piece(tok, i), p[i].item()) for i in top]}


def summary(rows: list[dict]) -> dict:
    texts = [r["text"] for r in rows]
    n_tok = sum(r["n_tokens"] for r in rows)
    return {"distinct": len(set(texts)), "odd_rate": sum(r["odd"] for r in rows) / max(n_tok, 1),
            "kept": float(np.mean([r["kept"] for r in rows])), "stopped": sum(r["stopped"] for r in rows)}


def show(s: str, n: int = 46) -> str:
    s = s.replace("\n", "⏎")
    return s if len(s) <= n else s[:n] + "…"


# ---------- 主流程 ----------

PROMPTS = {
    "fact": "中国的首都是哪个城市？只回答城市名。",
    "name": "给一只橘猫起个名字，只回答名字。",
    "open": "用一句话描述秋天。",
}
TEMPS = [0.0, 0.7, 1.0, 1.5, 2.0]
TOP_PS = [1.0, 0.95, 0.8, 0.5]
# Qwen3.5-4B 模型卡（huggingface.co/Qwen/Qwen3.5-4B）里 Best Practices 推荐的采样设置
RECOMMENDED = [
    ("思考模式，一般任务", {"temp": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}),
    ("思考模式，精确写代码", {"temp": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}),
    ("不思考模式，一般任务", {"temp": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}),
    ("不思考模式，推理题", {"temp": 1.0, "top_p": 1.0, "top_k": 40, "presence_penalty": 2.0}),
]
REC = RECOMMENDED[2][1]


def main() -> None:
    out: dict = {"repo": REPO, "prompts": PROMPTS}

    # A. 跑起来
    t0 = time.time()
    model, tok = load_qwen()
    load_s = time.time() - t0
    from mlx.utils import tree_flatten

    # 4-bit 量化：每 8 个参数挤在一个 32 位整数里，另存每 64 个一组的缩放系数（scales/biases，不算参数）
    flat = tree_flatten(model.parameters())
    params = sum(v.size * 8 if v.dtype == mx.uint32 else v.size for k, v in flat if not k.endswith((".scales", ".biases")))
    bytes_ = sum(v.nbytes for _, v in flat)
    q = "用一句话介绍孙悟空。"
    t0 = time.time()
    r = sample_many(model, tok, q, 1, 0.0, max_new=80)[0]
    gen_s = time.time() - t0
    peak = (getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory)() / 2**30
    template = chat_text(tok, q)
    print(f"A. {REPO}：读进来用了 {load_s:.1f} 秒，峰值内存 {peak:.1f} GB，词表 {len(tok.get_vocab()):,} 个 token")
    print(f"   {params / 1e9:.2f}B 个参数，4-bit 量化后权重文件 {bytes_ / 2**30:.1f} GB（不量化、每个参数 2 字节要 {params * 2 / 2**30:.1f} GB）")
    print(f"   問：{q}\n   答：{r['text']}")
    print(f"   写了 {r['n_tokens']} 个 token，用了 {gen_s:.1f} 秒，约 {r['n_tokens'] / gen_s:.0f} 个 token/秒")
    print("   模型实际看到的（和第 6 步我们自己定的模板是一回事）：")
    print("   " + template.replace("\n", "⏎\n   "))
    out["run"] = {"load_s": load_s, "peak_gb": peak, "vocab": len(tok.get_vocab()), "q": q, "a": r["text"],
                  "params": params, "weights_gb": bytes_ / 2**30,
                  "tok_per_s": r["n_tokens"] / gen_s, "template": template}

    # B. 下一个词的概率
    print("\nB. 下一个词的概率（「" + PROMPTS["name"] + "」，回答的第一个 token）")
    d = next_dist(model, tok, PROMPTS["name"])
    logits = d["logits"]
    ids = [i for i, _, _ in d["top"]]
    rows = {}
    for t in (0.5, 1.0, 1.5):
        p, _ = shape(logits, t, 1.0)
        rows[t] = [p[0, i].item() for i in ids]
    print(f"   {'候选':<10}{'温度 0.5':>10}{'温度 1':>10}{'温度 1.5':>10}")
    for j, (_, s, _) in enumerate(d["top"][:8]):
        print(f"   {s:<10}{rows[0.5][j]:>10.1%}{rows[1.0][j]:>10.1%}{rows[1.5][j]:>10.1%}")
    keeps = {}
    for t in (0.5, 1.0, 1.5):
        keeps[t] = {tp: int(shape(logits, t, tp)[1][0].item()) for tp in (0.5, 0.8, 0.95)}
        print(f"   温度 {t}：top-p 0.5 留 {keeps[t][0.5]} 个候选，0.8 留 {keeps[t][0.8]} 个，0.95 留 {keeps[t][0.95]} 个"
              f"（词表一共 {logits.shape[-1]:,} 个）")
    fact = next_dist(model, tok, PROMPTS["fact"])
    print(f"   对比事实题「{PROMPTS['fact']}」：第一名「{fact['top'][0][1]}」占 {fact['top'][0][2]:.1%}，"
          f"top-p 0.95 只留 {int(shape(fact['logits'], 1.0, 0.95)[1][0].item())} 个")
    out["dist"] = {"q": PROMPTS["name"], "top": [[s, *[rows[t][j] for t in (0.5, 1.0, 1.5)]] for j, (_, s, _) in enumerate(d["top"])],
                   "keeps": {str(t): v for t, v in keeps.items()}, "vocab": int(logits.shape[-1]),
                   "fact_top": [[s, pp] for _, s, pp in fact["top"][:5]]}

    # C. 温度
    print(f"\nC. 温度：每个问题写 {N_SAMPLES} 次（不用 top-p）")
    out["temps"] = {}
    for key, q in PROMPTS.items():
        print(f"   「{q}」")
        print(f"   {'温度':>6}{'不同答案':>8}{'怪词占比':>8}   举例")
        out["temps"][key] = []
        for t in TEMPS:
            rs = sample_many(model, tok, q, N_SAMPLES, t, seed=1)
            sm = summary(rs)
            ex = list(dict.fromkeys(r["text"] for r in rs))[:3]
            print(f"   {t:>6}{sm['distinct']:>6}/{N_SAMPLES}{sm['odd_rate']:>9.0%}   " + " | ".join(show(e, 30 if key == 'open' else 12) for e in ex))
            out["temps"][key].append({"temp": t, **sm, "samples": [r["text"] for r in rs]})

    # D. top-p
    q = PROMPTS["open"]
    print(f"\nD. top-p：「{q}」写 {N_SAMPLES} 次")
    print(f"   {'温度':>4}{'设置':>14}{'平均留下':>10}{'怪词占比':>8}   举例")
    out["top_p"] = []
    for t in (1.0, 1.5):
        for tp, tk in [(1.0, 0), (0.95, 0), (0.8, 0), (0.5, 0), (1.0, 20)]:
            rs = sample_many(model, tok, q, N_SAMPLES, t, tp, seed=1, top_k=tk)
            sm = summary(rs)
            label = f"top-k {tk}" if tk else ("不删" if tp >= 1 else f"top-p {tp}")
            print(f"   {t:>4}{label:>14}{sm['kept']:>10.0f}{sm['odd_rate']:>9.0%}   {show(rs[0]['text'], 34)} | {show(rs[1]['text'], 34)}")
            out["top_p"].append({"temp": t, "top_p": tp, "top_k": tk, "label": label, **sm, "samples": [r["text"] for r in rs]})

    # E. 官方推荐
    print(f"\nE. Qwen 官方推荐（不思考模式、一般任务）：温度 {REC['temp']}、top-p {REC['top_p']}、top-k {REC['top_k']}，每个问题写 {N_SAMPLES} 次")
    print(f"   {'':<8}{'不同答案':>8}{'怪词占比':>8}   举例")
    out["recommended"] = {"settings": REC, "all": RECOMMENDED, "rows": {}}
    for key, q in PROMPTS.items():
        rs = sample_many(model, tok, q, N_SAMPLES, REC["temp"], REC["top_p"], seed=1, top_k=REC["top_k"])
        sm = summary(rs)
        ex = list(dict.fromkeys(r["text"] for r in rs))[:3]
        print(f"   {key:<8}{sm['distinct']:>6}/{N_SAMPLES}{sm['odd_rate']:>9.0%}   " + " | ".join(show(e, 30 if key == 'open' else 12) for e in ex))
        out["recommended"]["rows"][key] = {**sm, "samples": [r["text"] for r in rs]}
    print("   官方还建议 presence_penalty=1.5：已经出现过的词再出现就扣分，防止它车轱辘话来回说（这里没做）。")
    SAVE.parent.mkdir(parents=True, exist_ok=True)
    SAVE.write_text(json.dumps(out, ensure_ascii=False))
    print(f"   结果存到 {SAVE.relative_to(ROOT)}，实验台 ⑪ 会用到")


if __name__ == "__main__":
    main()
