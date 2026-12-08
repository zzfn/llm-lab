"""第 9 步：速度。KV cache 开和关差多少，长对话为什么越来越慢。

模型写字分两段：
- 读题（prefill）：把整段输入一次性并行算完，很快；
- 写字（decode）：一次只能写一个 token，写完才知道下一个从哪接，只能一步一步来。
每写一个 token，attention 都要回头看前面所有 token 的 K 和 V（第 4 步讲过的"往前看"）。
KV cache 就是把前面算过的 K、V 存下来，下一步直接用，不再从头算。

A. 有没有 KV cache：同样写 100 个 token，每个 token 花多少时间
B. 上下文越长：读题多快、写字多快、cache 占多少内存
C. 多轮对话：每轮从头读整段历史 vs 复用上一轮的 cache
D. KV cache 的账：为什么长上下文贵，新模型怎么省

用的还是第 8 步的 Qwen3.5-4B（MLX，4-bit）。
运行：.venv/bin/python journey/lab/step09_speed.py（约 5 分钟）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import step08_qwen as s8  # noqa: E402
from step02_bigram import load_text  # noqa: E402

SAVE = ROOT / "data" / "playground" / "speed.json"
CHUNK = 2048  # 读长输入时每次读 2048 个 token，免得一次占太多内存


# ---------- 两种写法 ----------

def prefill(model, ids: list[int], cache) -> mx.array:
    """把 ids 读进 cache，返回最后一个位置的 logits。"""
    logits = None
    for i in range(0, len(ids), CHUNK):
        logits = model(mx.array([ids[i : i + CHUNK]]), cache=cache)
        mx.eval(logits)
    return logits[:, -1, :]


def write_with_cache(model, ids: list[int], n: int, cache=None) -> tuple[list[int], list[float], float]:
    """有 KV cache：先读题，之后每步只把新写的 1 个 token 喂进去。返回 (写出的 token, 每个 token 的毫秒数, 读题秒数)。"""
    from mlx_lm.models.cache import make_prompt_cache

    cache = cache if cache is not None else make_prompt_cache(model)
    t0 = time.perf_counter()
    logits = prefill(model, ids, cache)
    nxt = mx.argmax(logits, axis=-1)
    out, times = [nxt.item()], []
    t_prefill = time.perf_counter() - t0
    times.append(t_prefill * 1000)
    for _ in range(n - 1):
        t = time.perf_counter()
        logits = model(nxt[:, None], cache=cache)[:, -1, :]
        nxt = mx.argmax(logits, axis=-1)
        out.append(nxt.item())
        times.append((time.perf_counter() - t) * 1000)
    return out, times, t_prefill


def write_without_cache(model, ids: list[int], n: int) -> tuple[list[int], list[float]]:
    """没有 KV cache：每写一个 token，都把"题目 + 已经写的全部"从头算一遍。"""
    seq, out, times = list(ids), [], []
    for _ in range(n):
        t = time.perf_counter()
        logits = model(mx.array([seq]))[:, -1, :]
        nxt = mx.argmax(logits, axis=-1).item()
        times.append((time.perf_counter() - t) * 1000)
        out.append(nxt)
        seq.append(nxt)
    return out, times


def cache_bytes(cache) -> dict:
    """KV cache（attention 层，随长度增长）和固定状态（linear attention 层，不随长度变）各占多少字节。"""
    kv = fixed = 0
    for c in cache:
        st = c.state
        if hasattr(c, "offset") and isinstance(st, tuple) and len(st) == 3:  # KVCache：(keys, values, offset)
            k, v, off = st
            if k is not None:
                kv += (k.nbytes + v.nbytes) * off // k.shape[2]
        else:
            fixed += nbytes(st)
    return {"kv": kv, "fixed": fixed}


def nbytes(x) -> int:
    if x is None:
        return 0
    if isinstance(x, (list, tuple)):
        return sum(nbytes(y) for y in x)
    return getattr(x, "nbytes", 0)


# ---------- 主流程 ----------

def main() -> None:
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = s8.load_qwen()
    book = load_text()
    out: dict = {"repo": s8.REPO}

    def passage(start: int, n_tokens: int) -> str:
        """从书里取一段，长度约 n_tokens 个 token。"""
        text = book[start : start + n_tokens * 2]
        ids = tok.encode(text, add_special_tokens=False)[:n_tokens]
        return tok.decode(ids)

    # A. 有没有 KV cache
    N = 100
    q = "下面是《西遊記》裏的一段：\n" + passage(20000, 1000) + "\n\n用自己的话复述这一段讲了什么。"
    ids = s8.chat_ids(tok, q)
    write_with_cache(model, ids[:200], 5)  # 热身
    a_out, a_times, a_pre = write_with_cache(model, ids, N)
    b_out, b_times = write_without_cache(model, ids, N)
    same = next((i for i, (x, y) in enumerate(zip(a_out, b_out)) if x != y), N)
    print(f"A. 题目 {len(ids):,} 个 token，接着写 {N} 个（每次选最可能的）")
    print(f"   {'':<14}{'第 1 个':>10}{'第 2 个':>10}{'第 50 个':>10}{'第 100 个':>10}{'一共':>10}")
    for name, ts in [("有 KV cache", a_times), ("没有 KV cache", b_times)]:
        print(f"   {s8.show(name):<14}" + "".join(f"{ts[i]:>8.0f}ms" for i in (0, 1, 49, 99)) + f"{sum(ts) / 1000:>9.1f}s")
    print(f"   两种写法写出来的前 {same} 个 token 完全一样：{s8.show(tok.decode(a_out), 60)}")
    print(f"   有 cache 时，第 1 个 token 包含读题（{a_pre * 1000:.0f}ms），之后每个约 {sum(a_times[1:]) / (N - 1):.0f}ms；"
          f"没有 cache，每个 token 都要把 {len(ids):,} 多个 token 重算一遍")
    out["race"] = {"prompt_tokens": len(ids), "n": N, "with": a_times, "without": b_times, "same": same,
                   "text": tok.decode(a_out)}

    # B. 上下文越长
    print("\nB. 上下文越长：读题多快、写字多快、cache 占多少内存")
    print(f"   {'上下文':>8}{'读题用时':>10}{'读题速度':>12}{'写字速度':>12}{'KV cache':>10}{'固定状态':>10}")
    out["lengths"] = []
    for L in (500, 2000, 8000, 32000):
        ctx = s8.chat_ids(tok, "下面是一段文字：\n" + passage(50000, L) + "\n\n这段文字的主角是谁？")
        cache = make_prompt_cache(model)
        _, ts, pre = write_with_cache(model, ctx, 33, cache)
        dec = 1000 / (sum(ts[1:]) / (len(ts) - 1))
        mem = cache_bytes(cache)
        print(f"   {len(ctx):>8,}{pre:>9.1f}s{len(ctx) / pre:>9,.0f}/秒{dec:>9.0f}/秒{mem['kv'] / 2**20:>8.0f}MB{mem['fixed'] / 2**20:>8.0f}MB")
        out["lengths"].append({"tokens": len(ctx), "prefill_s": pre, "prefill_tps": len(ctx) / pre, "decode_tps": dec, **mem})
        del cache
    per_tok = out["lengths"][-1]["kv"] / out["lengths"][-1]["tokens"]
    print(f"   KV cache 每个 token 约 {per_tok / 1024:.0f} KB；linear attention 层的状态固定 {out['lengths'][-1]['fixed'] / 2**20:.0f} MB，多长都不变")

    # C. 多轮对话
    TURNS, ANSWER = 10, 40
    print(f"\nC. 多轮对话：{TURNS} 轮，每轮贴一段约 600 个 token 的原文让它概括，回答最多 {ANSWER} 个 token")
    cache = make_prompt_cache(model)
    stream: list[int] = []
    turns = []
    for i in range(TURNS):
        msg = "下面是《西遊記》裏的一段：\n" + passage(100000 + i * 3000, 600) + "\n\n用一句话概括这一段。"
        if i == 0:
            new = s8.chat_ids(tok, msg)
        else:
            new = tok.encode("<|im_end|>\n<|im_start|>user\n" + msg + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                             add_special_tokens=False)
        start = len(stream)
        stream += new
        t0 = time.perf_counter()  # 复用：只读这一轮新加的
        logits = prefill(model, new, cache)
        nxt = mx.argmax(logits, axis=-1)
        nxt.item()
        ttft_reuse = time.perf_counter() - t0
        ans = [nxt.item()]
        stops = s8.stop_ids(tok)
        while len(ans) < ANSWER and ans[-1] not in stops:
            logits = model(nxt[:, None], cache=cache)[:, -1, :]
            nxt = mx.argmax(logits, axis=-1)
            ans.append(nxt.item())
        if ans[-1] in stops:
            ans = ans[:-1]
        else:
            model(nxt[:, None], cache=cache)  # 最后一个写出的 token 也要读进 cache，下一轮才接得上
        context = list(stream)
        fresh = make_prompt_cache(model)  # 从头读：整段历史重新读一遍
        t0 = time.perf_counter()
        mx.argmax(prefill(model, context, fresh), axis=-1).item()
        ttft_fresh = time.perf_counter() - t0
        del fresh
        stream += ans
        turns.append({"turn": i + 1, "context": len(context), "new": len(new), "fresh_s": ttft_fresh, "reuse_s": ttft_reuse,
                      "answer": tok.decode(ans)})
        print(f"   第 {i + 1:>2} 轮：历史 {len(context):>5,} 个 token，等第一个字：从头读 {ttft_fresh:>5.2f}s，复用 cache {ttft_reuse:>5.2f}s"
              f"   答：{s8.show(tok.decode(ans), 30)}")
    out["turns"] = turns
    print(f"   {TURNS} 轮加起来等第一个字：从头读 {sum(t['fresh_s'] for t in turns):.1f}s，复用 cache {sum(t['reuse_s'] for t in turns):.1f}s")

    # D. KV cache 的账
    from huggingface_hub import hf_hub_download

    cfg = json.loads(Path(hf_hub_download(s8.REPO, "config.json")).read_text())["text_config"]
    n_layers, kvh, hd = cfg["num_hidden_layers"], cfg["num_key_value_heads"], cfg["head_dim"]
    n_full = sum(t == "full_attention" for t in cfg["layer_types"])
    mine = 2 * n_full * kvh * hd * 2
    all_attn = 2 * n_layers * kvh * hd * 2
    big = 2 * 80 * 8 * 128 * 2  # Llama 3 70B：80 层、8 个 KV 头、每头 128 维，每层都是 attention
    rows = [("Qwen3.5-4B（只有 8 层 attention）", mine), ("假如 32 层全是 attention", all_attn), ("Llama 3 70B（80 层全是 attention）", big)]
    print("\nD. KV cache 的账：每个 token 要存 2（K 和 V）× attention 层数 × KV 头数 × 每头维数 × 2 字节")
    print(f"   {'':<30}{'每个 token':>10}{'3.2 万 token':>12}{'12.8 万 token':>13}")
    for name, b in rows:
        print(f"   {s8.show(name):<30}{b / 1024:>8.0f}KB{b * 32000 / 2**30:>10.1f}GB{b * 128000 / 2**30:>11.1f}GB")
    print(f"   实测（B 里 3.2 万 token）：{per_tok / 1024:.0f} KB/token")
    out["kv_rows"] = [[n, b] for n, b in rows]
    out["layers"] = {"total": n_layers, "full": n_full, "kv_heads": kvh, "head_dim": hd}
    SAVE.parent.mkdir(parents=True, exist_ok=True)
    SAVE.write_text(json.dumps(out, ensure_ascii=False))
    print(f"   结果存到 {SAVE.relative_to(ROOT)}，实验台 ⑫ 会用到")


if __name__ == "__main__":
    main()
