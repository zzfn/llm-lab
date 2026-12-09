"""llm-lab 实验台：在浏览器里自己动手玩学过的每一步。

运行：.venv/bin/python journey/lab/playground.py
会自动打开 http://127.0.0.1:8765 ，Ctrl+C 退出。

九个页面：分词、猜下一个字、打分（loss）、现场训练、词向量地图、注意力、GPT 训练回放、对话（SFT）、对齐（DPO）。
现场训练练出来的模型存在 data/playground/（neural.pt 是第 3 步那种，attn.pt 是第 4 步的
attention 模型，跑 step04_attention.py 也会生成）。第 5 步的完整小 GPT 由 step05_gpt.py 练好存成
gpt.pt，这里只读不练（要练 20 分钟）。第 6 步的对话模型由 step06_sft.py 练好存成 sft.pt，第 7 步的 DPO 模型由 step07_dpo.py 存成 dpo.pt，都是只读。
"""
from __future__ import annotations

import json
import re
import math
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import step03_neural as s3  # noqa: E402
import step04_attention as s4  # noqa: E402
import step05_gpt as s5  # noqa: E402
import step06_sft as s6  # noqa: E402
import step07_dpo as s7  # noqa: E402
import step07b_frameworks as fw  # noqa: E402
from step02_bigram import SMOOTH, load_text  # noqa: E402
from src.model import MiniLLM, ModelConfig  # noqa: E402
from src.tokenizer import ByteBPETokenizer  # noqa: E402

PORT = 8765
PAGE = HERE / "playground.html"
SAVE = ROOT / "data" / "playground" / "neural.pt"
QWEN = "mlx-community/Qwen3.5-0.8B-MLX-4bit"
MAX_TEXT = 300
MAP_MIN = 200  # 词向量地图只放出现这么多次以上的字，太少的字向量没练出来
PROBE = "我是孫悟"  # 训练时盯着看：这几个字后面押「空」的概率
TRAIN_KINDS = {
    "1": dict(name="只看前 1 个字", steps=3000, every=100, wd=0.01, dropout=None),
    "4raw": dict(name="看前 4 个字，不加防护", steps=4000, every=100, wd=0.01, dropout=0.0),
    "4": dict(name="看前 4 个字，加防护", steps=8000, every=200, wd=0.1, dropout=0.2),
    "attn": dict(name=f"attention，看前 {s4.BLOCK} 个字", steps=5000, every=125, wd=0.1, dropout=0.2),
}

try:
    from opencc import OpenCC

    _to_trad = OpenCC("s2t").convert
except ImportError:  # 没装就不转换
    _to_trad = None


# ---------------------------------------------------------------- 语料和数数模型
class Corpus:
    def __init__(self) -> None:
        text = load_text()
        self.chars = sorted(set(text))
        self.V = len(self.chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        ids = np.array([self.stoi[c] for c in text], dtype=np.int64)
        split = int(len(ids) * 0.9)
        self.train_np, self.val_np = ids[:split], ids[split:]
        self.counts = np.zeros((self.V, self.V), dtype=np.int32)
        np.add.at(self.counts, (self.train_np[:-1], self.train_np[1:]), 1)
        self.rows = self.counts.sum(axis=1)
        self.freq = np.bincount(self.train_np, minlength=self.V)
        self.train_ids = torch.tensor(self.train_np, device=s3.DEVICE)
        self.val_ids = torch.tensor(self.val_np, device=s3.DEVICE)
        a, b = self.val_np[s3.CTX - 1 : -1], self.val_np[s3.CTX :]
        p = (self.counts[a, b] + SMOOTH) / (self.rows[a] + SMOOTH * self.V)
        self.count_val = float(-np.log(p).mean())
        self.uniform = math.log(self.V)
        self.total = len(text)

    def count_dist(self, a: int, smooth: bool) -> np.ndarray:
        """数数模型：字 a 后面每个字的概率。写字用原始比例，打分用平滑过的。"""
        row = self.counts[a].astype(np.float64)
        if smooth or self.rows[a] == 0:
            return (row + SMOOTH) / (self.rows[a] + SMOOTH * self.V)
        return row / self.rows[a]

    def show(self, c: str) -> str:
        return {"\n": "⏎", "　": "␣"}.get(c, c)


C: Corpus  # 启动时赋值


# ---------------------------------------------------------------- 神经网络
class Neural:
    model: torch.nn.Module | None = None
    info: dict | None = None
    busy = False
    version = 0
    gate = threading.Lock()
    embed_cache: tuple[int, dict] | None = None


N = Neural()


class Attn:
    """第 4 步的 attention 模型，和上面第 3 步的神经网络分开放，方便对比。"""

    model: s4.AttnLM | None = None
    info: dict | None = None
    version = 0
    curve: tuple[int, list] | None = None


A = Attn()


class Gpt:
    """第 5 步的完整小 GPT（只读）。"""

    model: MiniLLM | None = None
    info: dict | None = None
    history: list = []
    samples: dict = {}


G = Gpt()


class Sft:
    """第 6 步 SFT 之后的对话模型（只读）。"""

    model: MiniLLM | None = None
    info: dict | None = None
    voc: s6.Vocab | None = None
    history: list = []
    exam: dict = {}
    rows: list = []
    answers: set = set()


S = Sft()


class Dpo:
    """第 7 步 DPO 之后的模型（只读）。"""

    model: MiniLLM | None = None
    info: dict | None = None
    blob: dict = {}


D = Dpo()


def build(kind: str) -> torch.nn.Module:
    cfg = TRAIN_KINDS[kind]
    if kind == "attn":
        return s4.AttnLM(C.V, dropout=cfg["dropout"]).to(s3.DEVICE)
    if cfg["dropout"] is None:
        return s3.Prev1(C.V).to(s3.DEVICE)
    return s3.PrevN(C.V, dropout=cfg["dropout"]).to(s3.DEVICE)


def load_saved() -> None:
    for path, slot in [(SAVE, N), (s4.SAVE, A)]:
        if not path.exists():
            continue
        try:
            blob = torch.load(path, map_location=s3.DEVICE, weights_only=False)
            if blob["chars"] != C.chars:
                continue
            model = build(blob["info"]["kind"])
            model.load_state_dict(blob["state"])
            model.eval()
            slot.model, slot.info = model, blob["info"]
            slot.version += 1
        except Exception as e:  # noqa: BLE001 - 旧文件坏了就当没有
            print(f"（没能读取 {path.name}：{e}）")
    if s5.SAVE.exists():
        try:
            blob = torch.load(s5.SAVE, map_location=s3.DEVICE, weights_only=False)
            if blob["chars"] == C.chars:
                model = MiniLLM(ModelConfig(**blob["config"])).to(s3.DEVICE)
                model.load_state_dict(blob["state"])
                model.eval()
                G.model, G.info = model, blob["info"]
                G.history, G.samples = blob.get("history", []), blob.get("samples", {})
        except Exception as e:  # noqa: BLE001
            print(f"（没能读取 gpt.pt：{e}）")
    if s6.SAVE.exists():
        try:
            blob = torch.load(s6.SAVE, map_location=s3.DEVICE, weights_only=False)
            if blob["chars"] == C.chars:
                model = MiniLLM(ModelConfig(**blob["config"])).to(s3.DEVICE)
                model.load_state_dict(blob["state"])
                model.eval()
                S.model, S.info, S.voc = model, blob["info"], s6.Vocab(blob["chars"])
                S.history, S.exam = blob.get("history", []), blob.get("exam", {})
                S.rows = s6.load_rows()
                S.answers = {r["a"] for r in S.rows if r["split"] == "train"}
        except Exception as e:  # noqa: BLE001
            print(f"（没能读取 sft.pt：{e}）")
    if s7.SAVE.exists():
        try:
            blob = torch.load(s7.SAVE, map_location=s3.DEVICE, weights_only=False)
            if blob["chars"] == C.chars:
                model = MiniLLM(ModelConfig(**blob["config"])).to(s3.DEVICE)
                model.load_state_dict(blob["state"])
                model.eval()
                D.model, D.info, D.blob = model, blob["info"], blob
        except Exception as e:  # noqa: BLE001
            print(f"（没能读取 dpo.pt：{e}）")


@torch.no_grad()
def attn_dist(ctx: list[int]) -> np.ndarray:
    x = torch.tensor([ctx[-s4.BLOCK :]], device=s3.DEVICE)
    return F.softmax(A.model(x)[0, -1].float(), dim=-1).cpu().numpy()


@torch.no_grad()
def gpt_dist(ctx: list[int]) -> np.ndarray:
    logits, _ = G.model(torch.tensor([ctx[-s5.SEQ :]], device=s3.DEVICE))
    return F.softmax(logits[0, -1].float(), dim=-1).cpu().numpy()


@torch.no_grad()
def neural_dist(ctx: list[int]) -> np.ndarray:
    pad = [C.stoi["\n"]] * s3.CTX
    x = torch.tensor([(pad + ctx)[-s3.CTX :]], device=s3.DEVICE)
    return F.softmax(N.model(x)[0].float(), dim=-1).cpu().numpy()


# ---------------------------------------------------------------- 分词器
class Tok:
    mini = ByteBPETokenizer.load(ROOT / "data" / "tokenizer.json")
    qwen = None
    lock = threading.Lock()


def get_qwen():
    with Tok.lock:
        if Tok.qwen is None:
            from huggingface_hub import snapshot_download
            from transformers import AutoTokenizer

            pats = ["tokenizer*", "*.jinja", "*.json"]
            try:
                path = snapshot_download(QWEN, allow_patterns=pats, local_files_only=True)
            except Exception:  # noqa: BLE001 - 本地没有就下载
                path = snapshot_download(QWEN, allow_patterns=pats)
            Tok.qwen = AutoTokenizer.from_pretrained(path)
        return Tok.qwen


def pieces(decode_one, ids: list[int]) -> list[dict]:
    out = []
    for i in ids:
        s = decode_one(i)
        partial = "�" in s
        out.append({"id": int(i), "s": "▯" if partial else s.replace(" ", "␣").replace("\n", "⏎"), "partial": partial})
    return out


# ---------------------------------------------------------------- 接口
class Fail(Exception):
    pass


# 转完繁体后书里还是没有的字，换成书里用的写法
VARIANTS = {"着": "著", "够": "夠", "妳": "你", "嗎": "麼", "喫": "吃"}
# 书里习惯的写法
PHRASES = {"什麼": "甚麼"}


def norm_text(q: dict, key: str = "text") -> tuple[str, str]:
    raw = (q.get(key, [""])[0])[:MAX_TEXT]
    trad = _to_trad(raw) if _to_trad else raw
    for a, b in PHRASES.items():
        trad = trad.replace(a, b)
    trad = "".join(VARIANTS.get(c, c) if c not in C.stoi else c for c in trad)
    return raw, trad


def need_neural() -> None:
    if N.busy:
        raise Fail("正在训练，等训练完再用神经网络")
    if N.model is None:
        raise Fail("还没有练好的神经网络：先去「④ 现场训练」练一个")


def need_attn() -> None:
    if N.busy:
        raise Fail("正在训练，等训练完再用")
    if A.model is None:
        raise Fail("还没有 attention 模型：运行 step04_attention.py，或在「④ 现场训练」里练一个")


def need(model: str) -> None:
    if model == "neural":
        need_neural()
    elif model == "attn":
        need_attn()
    elif model == "gpt":
        if N.busy:
            raise Fail("正在训练，等训练完再用")
        if G.model is None:
            raise Fail("还没有完整小 GPT：运行 step05_gpt.py 练一个（约 25 分钟）")


def top_list(dist: np.ndarray, k: int) -> list[dict]:
    idx = np.argsort(dist)[::-1][:k]
    return [{"c": C.show(C.chars[i]), "raw": C.chars[i], "p": float(dist[i])} for i in idx]


def dist_for(model: str, ids: list[int], smooth: bool = False) -> np.ndarray:
    if model == "neural":
        return neural_dist(ids)
    if model == "attn":
        return attn_dist(ids)
    if model == "gpt":
        return gpt_dist(ids)
    return C.count_dist(ids[-1], smooth)


def ids_of(text: str) -> list[int]:
    bad = sorted({c for c in text if c not in C.stoi})
    if bad:
        raise Fail("《西游记》里没出现过：" + " ".join(bad))
    return [C.stoi[c] for c in text]


def api_info(q):
    return {
        "V": C.V,
        "total": C.total,
        "uniform": C.uniform,
        "count_val": C.count_val,
        "neural": N.info,
        "attn": A.info,
        "gpt": G.info,
        "training": N.busy,
        "convert": _to_trad is not None,
        "kinds": {k: {"name": v["name"], "steps": v["steps"]} for k, v in TRAIN_KINDS.items()},
    }


def api_tokenize(q):
    raw = q.get("text", [""])[0][:MAX_TEXT]
    m_ids = Tok.mini.encode(raw)
    qw = get_qwen()
    q_ids = qw.encode(raw, add_special_tokens=False)
    return {
        "text": raw,
        "bytes": len(raw.encode("utf-8")),
        "mini": {"vocab": Tok.mini.vocab_size, "tokens": pieces(lambda i: Tok.mini.decode([i]), m_ids)},
        "qwen": {"vocab": len(qw), "tokens": pieces(lambda i: qw.decode([i]), q_ids)},
    }


def api_next(q):
    model = q.get("model", ["count"])[0]
    raw, text = norm_text(q)
    if not text:
        raise Fail("先输入几个字")
    ids = ids_of(text)
    need(model)
    dist = dist_for(model, ids)
    return {"text": text, "converted": text != raw, "top": top_list(dist, 15)}


def api_generate(q):
    model = q.get("model", ["count"])[0]
    temp = min(max(float(q.get("temp", ["1"])[0]), 0.0), 2.0)
    n = min(max(int(q.get("n", ["60"])[0]), 1), 200)
    raw, text = norm_text(q)
    if not text:
        raise Fail("先输入几个字")
    ids = ids_of(text)
    need(model)
    rng = np.random.default_rng()
    steps = []
    for _ in range(n):
        dist = dist_for(model, ids)
        if temp < 0.05:
            j = int(np.argmax(dist))
        else:
            w = np.power(dist.astype(np.float64), 1.0 / temp)
            j = int(rng.choice(len(w), p=w / w.sum()))
        steps.append({"c": C.show(C.chars[j]), "p": float(dist[j]), "alts": top_list(dist, 5)})
        ids.append(j)
    return {"text": text, "converted": text != raw, "steps": steps}


def api_score(q):
    raw, text = norm_text(q)
    if len(text) < 2:
        raise Fail("至少输入两个字")
    use_neural = N.model is not None and not N.busy
    use_attn = A.model is not None and not N.busy
    use_gpt = G.model is not None and not N.busy
    rows, sums = [], {"count": [], "neural": [], "attn": [], "gpt": []}
    for i in range(1, len(text)):
        a, b = text[i - 1], text[i]
        row = {"a": C.show(a), "b": C.show(b), "count": None, "neural": None, "attn": None, "gpt": None}
        if a in C.stoi and b in C.stoi:
            dist = C.count_dist(C.stoi[a], smooth=True)
            row["count"] = cell(dist, C.stoi[b])
            sums["count"].append(row["count"]["loss"])
            ctx = text[max(0, i - s3.CTX) : i]
            if use_neural and all(c in C.stoi for c in ctx):
                dist = neural_dist([C.stoi[c] for c in ctx])
                row["neural"] = cell(dist, C.stoi[b])
                sums["neural"].append(row["neural"]["loss"])
            ctx = text[max(0, i - s4.BLOCK) : i]
            if use_attn and all(c in C.stoi for c in ctx):
                row["attn"] = cell(attn_dist([C.stoi[c] for c in ctx]), C.stoi[b])
                sums["attn"].append(row["attn"]["loss"])
            ctx = text[max(0, i - s5.SEQ) : i]
            if use_gpt and all(c in C.stoi for c in ctx):
                row["gpt"] = cell(gpt_dist([C.stoi[c] for c in ctx]), C.stoi[b])
                sums["gpt"].append(row["gpt"]["loss"])
        rows.append(row)
    avg = {k: (sum(v) / len(v) if v else None) for k, v in sums.items()}
    return {"text": text, "converted": text != raw, "rows": rows, "avg": avg,
            "neural": N.info if use_neural else None, "attn": A.info if use_attn else None,
            "gpt": G.info if use_gpt else None}


def need_sft() -> None:
    if N.busy:
        raise Fail("正在训练，等训练完再用")
    if S.model is None or G.model is None:
        raise Fail("还没有对话模型：先运行 step05_gpt.py，再运行 step06_sft.py（约 3 分钟）")


SFT_KINDS = [("train", "训练里见过的"), ("new_phrasing", "换个问法"), ("new_fact", "没教过的事实"),
             ("refuse", "书外的问题"), ("identity", "问它是谁")]


def api_sftinfo(q):
    need_sft()
    examples = []
    for kind, label in SFT_KINDS:
        sel = [r for r in S.rows if (r["split"] == "train") == (kind == "train") and (kind == "train" or r["kind"] == kind)]
        pick = {"train": [0, 9, 30], "new_phrasing": [0, 1], "new_fact": [0, 4], "refuse": [0, 2], "identity": [0]}[kind]
        examples.append({"kind": kind, "label": label, "qs": [sel[i]["q"] for i in pick if i < len(sel)]})
    exam = [{"kind": k, "label": label, "right": S.exam[k][0], "stopped": S.exam[k][1], "n": S.exam[k][2]}
            for k, label in SFT_KINDS if k in S.exam]
    hist = [{"step": st, "train": tr, "val": va} for st, tr, va in S.history]
    return {"info": S.info, "examples": examples, "exam": exam, "history": hist,
            "n_train": sum(r["split"] == "train" for r in S.rows)}


def api_chat(q):
    need_sft()
    raw, text = norm_text(q)
    if not text:
        raise Fail("先输入一个问题")
    ids_of(text)  # 有书里没有的字就报错
    temp = min(max(float(q.get("temp", ["0"])[0]), 0.0), 2.0)
    seed = int(q.get("seed", ["0"])[0])
    rng = np.random.default_rng(seed)
    voc = S.voc
    prompt = voc.prompt(text)
    out, stopped = s6.reply(S.model, prompt, voc.E, temp=temp, rng=rng)
    answer = C.show(voc.text(out))
    seq = prompt + out + ([voc.E] if stopped else [])
    toks = [{"t": C.show(voc.chars[t]), "special": t >= len(C.chars), "learn": i >= len(prompt)} for i, t in enumerate(seq)]
    base = s6.base_continue(G.model, voc, text, n=60, seed=seed)
    return {"text": text, "converted": text != raw, "answer": answer, "stopped": stopped,
            "in_train": voc.text(out) in S.answers, "tokens": toks, "base": base}


def need_dpo() -> None:
    need_sft()
    if D.model is None:
        raise Fail("还没有 DPO 模型：先运行 step07_dpo.py（约 4 分钟）")


DPO_CHIPS = [
    ("知道的", ["孫悟空的師父是誰？", "齊天大聖是誰？"]),
    ("不知道的·DPO 练过", ["黑熊精偷了唐僧的甚麼？", "車遲國有幾個妖道？"]),
    ("不知道的·DPO 没练过", ["江流兒是誰？", "東海龍王叫甚麼名字？", "豬八戒用甚麼兵器？"]),
    ("书外的", ["今天天氣怎麼樣？"]),
]


def api_dpoinfo(q):
    need_dpo()
    b = D.blob
    names = ("第 6 步（SFT）", "DPO 之后")
    fails = b.get("fails", {})
    exam = []
    for key, title, n in b["groups"]:
        row = {"key": key, "title": title, "n": n, "sft": b["exam"][key][names[0]], "dpo": b["exam"][key][names[1]]}
        if fails:
            row["only_idk"] = next(iter(fails["only_idk"][key].values()))
            row["long"] = next(iter(fails["long"][key].values()))
        exam.append(row)
    hist = [{"step": st, "loss": lo, "chosen": rc, "rejected": rr, "acc": acc} for st, lo, rc, rr, acc in b["history"]]
    pairs = b["pairs"]
    n_known = b["info"]["n_known"]
    shown = [pairs[1], pairs[n_known], pairs[n_known + 3]]
    return {"info": b["info"], "history": hist, "exam": exam, "chips": DPO_CHIPS,
            "long_steps": fails.get("long_steps"), "long_reward": fails.get("long_reward"),
            "pairs": [{"q": p["q"], "chosen": C.show(p["chosen"]), "rejected": C.show(p["rejected"])} for p in shown]}


def api_align(q):
    need_dpo()
    raw, text = norm_text(q)
    if not text:
        raise Fail("先输入一个问题")
    ids_of(text)
    voc = S.voc
    a_sft, a_dpo = s7.answer(S.model, voc, text), s7.answer(D.model, voc, text)
    cands = [("第 6 步的回答", a_sft)] if a_sft not in (s7.IDK, s7.NO) else []
    cands += [("我们给的好回答", s7.IDK), ("第 6 步学的书外回答", s7.NO)]
    conf = [{"label": label, "text": C.show(a), "sft": s7.confidence(S.model, voc, text, a),
             "dpo": s7.confidence(D.model, voc, text, a)} for label, a in cands]
    return {"text": text, "converted": text != raw, "sft": C.show(a_sft), "dpo": C.show(a_dpo), "conf": conf}


def api_replay(q):
    if G.info is None:
        raise Fail("还没有完整小 GPT：运行 step05_gpt.py 练一个（约 25 分钟）")
    hist = [{"step": s, "train": (t if t == t else None), "val": v} for s, t, v in G.history]
    samples = [{"step": int(k), "text": v} for k, v in sorted(G.samples.items())]
    models = [["count", "数数（看 1 个字）", C.count_val]]
    if N.info and N.info.get("kind") == "4":
        models.append(["neural", "神经网络（看 4 个字）", N.info["val"]])
    if A.info:
        models.append(["attn", f"attention（看 {s4.BLOCK} 个字）", A.info["val"]])
    models.append(["gpt", f"完整小 GPT（看 {s5.SEQ} 个字）", G.info["val"]])
    return {"history": hist, "samples": samples, "info": G.info, "models": models,
            "uniform": C.uniform, "count_val": C.count_val}


@torch.no_grad()
def api_attention(q):
    need_attn()
    raw, text = norm_text(q)
    text = text[-s4.BLOCK :]
    if not text:
        raise Fail("先输入几个字")
    ids = ids_of(text)
    logits, weights = A.model(torch.tensor([ids], device=s3.DEVICE), want_weights=True)
    probs = F.softmax(logits[0].float(), -1).cpu().numpy()
    W = [[[[round(float(v), 4) for v in w[0, h, t, : t + 1]] for t in range(len(ids))] for h in range(s4.HEADS)]
         for w in (w.cpu() for w in weights)]
    nxt = [top_list(probs[t], 5) for t in range(len(ids))]
    return {"text": text, "converted": text != raw, "chars": [C.show(c) for c in text], "weights": W,
            "next": nxt, "layers": s4.LAYERS, "heads": s4.HEADS, "attn": A.info}


def api_context(q):
    need_attn()
    if A.curve and A.curve[0] == A.version:
        return A.curve[1]
    curve = s4.loss_by_context(A.model, C.val_ids)
    A.model.eval()  # loss_by_context 结束时会切回训练状态，打分要关掉 dropout
    out = {"curve": [float(v) for v in curve], "count_val": C.count_val, "uniform": C.uniform, "attn": A.info}
    A.curve = (A.version, out)
    return out


def cell(dist: np.ndarray, b: int) -> dict:
    best = int(np.argmax(dist))
    p = max(float(dist[b]), 1e-12)
    return {"p": p, "loss": -math.log(p), "best": C.show(C.chars[best]), "bestp": float(dist[best])}


def api_embed(q):
    need_neural()
    if N.embed_cache and N.embed_cache[0] == N.version:
        return N.embed_cache[1]
    common = np.where(C.freq >= MAP_MIN)[0]
    emb = F.normalize(N.model.emb.weight.detach().float(), dim=1).cpu().numpy()[common]
    sims = emb @ emb.T
    np.fill_diagonal(sims, -2)
    nb = np.argsort(-sims, axis=1)[:, :8]
    xy = tsne(emb, iters=1000)
    pts = [
        {
            "c": C.show(C.chars[g]),
            "x": float(xy[i, 0]),
            "y": float(xy[i, 1]),
            "f": int(C.freq[g]),
            "nb": [int(j) for j in nb[i]],
            "sim": [round(float(sims[i, j]), 2) for j in nb[i]],
        }
        for i, g in enumerate(common)
    ]
    out = {"points": pts, "neural": N.info, "min": MAP_MIN}
    N.embed_cache = (N.version, out)
    return out


def tsne(X: np.ndarray, perplexity: float = 20.0, iters: int = 700) -> np.ndarray:
    """把 64 维的点摆到平面上：原来离得近的，摆完还离得近（t-SNE，纯 numpy）。"""
    n = len(X)
    sq = (X**2).sum(1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
    P = np.zeros((n, n))
    target = math.log(perplexity)
    for i in range(n):
        Di = np.delete(D[i], i)
        Di = Di - Di.min()
        lo, hi, beta = 0.0, math.inf, 1.0
        for _ in range(60):
            Pi = np.exp(-Di * beta)
            s = Pi.sum()
            H = math.log(s) + beta * float((Di * Pi).sum()) / s
            if abs(H - target) < 1e-5:
                break
            if H > target:
                lo = beta
                beta = beta * 2 if hi == math.inf else (beta + hi) / 2
            else:
                hi = beta
                beta = (beta + lo) / 2
        P[i, np.arange(n) != i] = Pi / s
    P = np.maximum((P + P.T) / (2 * n), 1e-12)
    Xc = X - X.mean(0)
    Y = Xc @ np.linalg.svd(Xc, full_matrices=False)[2][:2].T
    Y = Y / Y[:, 0].std() * 1e-2
    vel, gains = np.zeros_like(Y), np.ones_like(Y)
    for it in range(iters):
        sy = (Y**2).sum(1)
        num = 1.0 / (1.0 + sy[:, None] + sy[None, :] - 2 * Y @ Y.T)
        np.fill_diagonal(num, 0)
        Q = np.maximum(num / num.sum(), 1e-12)
        PQ = ((12.0 if it < 120 else 1.0) * P - Q) * num
        grad = 4 * (PQ.sum(1)[:, None] * Y - PQ @ Y)
        same = (grad > 0) == (vel > 0)
        gains = np.maximum(np.where(same, gains * 0.8, gains + 0.2), 0.01)
        vel = (0.5 if it < 250 else 0.8) * vel - 100.0 * gains * grad
        Y = Y + vel
        Y -= Y.mean(0)
    return Y


class Hf:
    """第 7 步加餐：用 Hugging Face 框架练的三个模型，第一次用到时才读进来。"""
    lock = threading.Lock()
    tok = None
    models: dict = {}


HF_MODELS = [("sft_full", "TRL SFT（全参数）"), ("sft_lora", "TRL SFT + LoRA"), ("dpo", "TRL DPO")]


def need_fw() -> dict:
    path = fw.OUT / "summary.json"
    if not path.exists():
        raise Fail("还没有框架版的模型：先运行 step07b_frameworks.py（约 15 分钟）")
    return json.loads(path.read_text(encoding="utf-8"))


def api_fwinfo(q):
    import inspect

    d = need_fw()
    d["snippets"] = {"sft": inspect.getsource(fw.sft_trl), "dpo": inspect.getsource(fw.dpo_trl)}
    d["sft_kinds"] = fw.SFT_KINDS
    return d


def api_fwask(q):
    need_fw()
    need_dpo()
    raw, text = norm_text(q)
    if not text:
        raise Fail("先输入一个问题")
    ids_of(text)
    with Hf.lock:
        if Hf.tok is None:
            fw.quiet()
            from transformers import PreTrainedTokenizerFast

            Hf.tok = PreTrainedTokenizerFast.from_pretrained(fw.OUT / "base")
            Hf.models = {k: fw.load_hf(fw.OUT / k) for k, _ in HF_MODELS}
        hf = {k: fw.hf_answers(m, Hf.tok)([text])[0][0] for k, m in Hf.models.items()}
    voc = S.voc
    rows = [("手写 SFT（第 6 步）", s7.answer(S.model, voc, text)), ("TRL SFT（全参数）", hf["sft_full"]),
            ("TRL SFT + LoRA", hf["sft_lora"]), ("手写 DPO（第 7 步）", s7.answer(D.model, voc, text)), ("TRL DPO", hf["dpo"])]
    return {"text": text, "converted": text != raw, "rows": [{"name": n, "answer": C.show(a)} for n, a in rows]}


class Qwen:
    """第 8 步：真模型 Qwen3.5-4B（MLX）。第一次用到时才读进来；MLX 的计算都放在同一个线程里做。"""
    model = None
    tok = None
    pool = None
    lock = threading.Lock()


def on_qwen(fn):
    """在专门的 MLX 线程里跑 fn(model, tok)。"""
    from concurrent.futures import ThreadPoolExecutor

    with Qwen.lock:
        if Qwen.pool is None:
            Qwen.pool = ThreadPoolExecutor(max_workers=1)

    def run():
        import step08_qwen as s8

        if Qwen.model is None:
            try:  # 启动时另一个线程正在 import transformers（① 预读 Qwen 分词器），先等它做完，免得两边同时 import 出错
                get_qwen()
            except Exception:  # noqa: BLE001
                pass
            Qwen.model, Qwen.tok = s8.load_qwen()
        return fn(s8, Qwen.model, Qwen.tok)

    return Qwen.pool.submit(run).result()


class Lora:
    """第 12 步：Qwen3.5-0.8B 的原模型和加了 LoRA 补丁的版本，两个都留着好对比。"""
    base = None
    tuned = None
    tok = None
    pool = None
    lock = threading.Lock()


def on_lora(fn):
    """在专门的 MLX 线程里跑 fn(step12, 原模型, 微调后, 分词器)。第一次要点几十秒加载。"""
    from concurrent.futures import ThreadPoolExecutor

    with Lora.lock:
        if Lora.pool is None:
            Lora.pool = ThreadPoolExecutor(max_workers=1)

    def run():
        import step12_lora as s12

        if Lora.base is None:
            from mlx_lm import load

            if not (s12.ADAPTER / "adapters.safetensors").exists():
                raise Fail("还没有 LoRA 补丁：先运行 step12_lora.py（约 4 分钟）")
            Lora.base, Lora.tok = load(s12.MODEL)
            Lora.tuned, _ = load(s12.MODEL, adapter_path=str(s12.ADAPTER))
        return fn(s12, Lora.base, Lora.tuned, Lora.tok)

    return Lora.pool.submit(run).result()


def qwen_args(q) -> tuple[str, list[int], float, float, int]:
    text = q.get("text", [""])[0].strip()[:200]
    if not text:
        raise Fail("先输入一个问题")
    raw = q.get("prefix", [""])[0]
    prefix = [int(x) for x in raw.split(",") if x.strip()][:200]
    temp = min(max(float(q.get("temp", ["1"])[0]), 0.0), 2.0)
    top_p = min(max(float(q.get("top_p", ["1"])[0]), 0.05), 1.0)
    top_k = min(max(int(q.get("top_k", ["0"])[0]), 0), 200)
    return text, prefix, temp, top_p, top_k


def api_qinfo(q):
    import step08_qwen as s8

    saved = json.loads(s8.SAVE.read_text(encoding="utf-8")) if s8.SAVE.exists() else None
    return {"repo": s8.REPO, "loaded": Qwen.model is not None, "saved": saved}


def api_qnext(q):
    text, prefix, temp, top_p, top_k = qwen_args(q)

    def work(s8, model, tok):
        import mlx.core as mx

        d = s8.next_dist(model, tok, text, prefix, k=15)
        adj, kept = s8.shape(d["logits"], temp, top_p, top_k)
        stops = s8.stop_ids(tok)
        top = [{"id": i, "t": s, "p": p, "q": adj[0, i].item(), "stop": i in stops} for i, s, p in d["top"]]
        lsm = d["logits"] - mx.logsumexp(d["logits"], axis=-1, keepdims=True)
        ent = -(mx.exp(lsm) * lsm).sum().item()
        return {"top": top, "kept": int(kept[0].item()), "vocab": int(d["logits"].shape[-1]),
                "prefix_text": tok.decode(prefix), "entropy": ent}

    return on_qwen(work)


def api_qsample(q):
    text, prefix, temp, top_p, top_k = qwen_args(q)
    seed = int(q.get("seed", ["0"])[0])

    def work(s8, model, tok):
        t0 = time.time()
        rows = s8.sample_many(model, tok, text, 5, temp, top_p, max_new=60, seed=seed, prefix=prefix, top_k=top_k)
        head = tok.decode(prefix)
        return {"rows": [{**r, "text": (head + r["text"]).strip()} for r in rows], "secs": time.time() - t0,
                **{k: v for k, v in s8.summary(rows).items() if k != "kept"}}

    return on_qwen(work)


def api_speedinfo(q):
    import step09_speed as s9

    return {"saved": json.loads(s9.SAVE.read_text(encoding="utf-8")) if s9.SAVE.exists() else None,
            "loaded": Qwen.model is not None}


def api_kvrace(q):
    """现场比一比：同一道题，有 KV cache 和没有 KV cache 各写 n 个 token，记下每个 token 的毫秒数。"""
    length = 1000 if q.get("len", ["300"])[0] == "1000" else 300
    n = 30

    def work(s8, model, tok):
        import step09_speed as s9

        text = load_text()[30000 : 30000 + length * 2]
        body = tok.decode(tok.encode(text, add_special_tokens=False)[:length])
        ids = s8.chat_ids(tok, "下面是《西遊記》裏的一段：\n" + body + "\n\n用自己的话复述这一段讲了什么。")
        a_out, a_t, _ = s9.write_with_cache(model, ids, n)
        b_out, b_t = s9.write_without_cache(model, ids, n)
        same = next((i for i, (x, y) in enumerate(zip(a_out, b_out)) if x != y), n)
        return {"prompt_tokens": len(ids), "n": n, "with": a_t, "without": b_t, "same": same, "text": tok.decode(a_out)}

    return on_qwen(work)


class Think:
    """第 10 步：猜球游戏的三个小模型（直接写、写过程、RL 之后），第一次用到时才读进来。"""
    blob = None
    models: dict = {}
    lock = threading.Lock()


def need_think():
    import step10_think_small as t10

    with Think.lock:
        if Think.blob is None:
            if not t10.SAVE.exists():
                raise Fail("还没有猜球模型：先运行 step10_think_small.py（约 10 分钟）")
            blob = torch.load(t10.SAVE, map_location="cpu", weights_only=False)
            for key in ("direct", "cot", "rl_start", "rl"):
                m = MiniLLM(ModelConfig(**blob["config"])).to(t10.DEVICE)
                m.load_state_dict(blob[f"{key}_state"])
                Think.models[key] = m.eval()
            Think.blob = blob
    return t10


def api_thinkinfo(q):
    import step10_think_qwen as tq

    small = None
    try:
        t10 = need_think()
        b = Think.blob
        small = {k: b[k] for k in ("cups", "swaps", "steps", "batch", "acc", "hist", "rl_start", "rl_start_acc", "rl_hist",
                                   "rl_zero_hist", "rl_direct_hist")}
        small["params"] = sum(p.numel() for p in Think.models["cot"].parameters())
    except Fail:
        pass
    qwen = json.loads(tq.SAVE.read_text(encoding="utf-8")) if tq.SAVE.exists() else None
    return {"small": small, "qwen": qwen}


def api_cups(q):
    """出一道猜球题（或用给定的交换顺序），让几个小模型各答一次。"""
    t10 = need_think()
    raw = q.get("swaps", [""])[0].strip()
    if raw:
        pairs = [x for x in re.split(r"[,，\s]+", raw) if x]
        if len(pairs) != t10.SWAPS or any(len(x) != 2 or not set(x) <= set("12345") or x[0] == x[1] for x in pairs):
            raise Fail(f"要正好 {t10.SWAPS} 次交换，每次两个不同的杯子号（1～5），比如 12,35,24…")
        prob = (1, tuple((int(x[0]), int(x[1])) for x in pairs))
    else:
        seed = int(q.get("seed", ["0"])[0])
        prob = t10.make_problems(np.random.default_rng(seed), 1)[0]
    truth = t10.track(prob)
    outs = {}
    for key in ("direct", "cot", "rl_start", "rl"):
        o = t10.write(Think.models[key], [prob])[0].split("E", 1)[0]
        outs[key] = {"text": o, "answer": t10.final_answer(o), "ok": t10.final_answer(o) == str(truth[-1])}
    return {"swaps": [list(x) for x in prob[1]], "truth": truth, "outs": outs, "rl_start": Think.blob["rl_start"]}


def api_halluinfo(q):
    import step11_hallucination as h

    if not h.SAVE.exists():
        raise Fail("还没有幻觉实验的结果：先运行 step11_hallucination.py（约 7 分钟）")
    return json.loads(h.SAVE.read_text(encoding="utf-8"))


def api_hcheck(q):
    """现场试：同一个问题，先答一遍（每次选最可能的），再随机答 5 遍，看答得一不一样、它自己有多大把握。"""
    text = q.get("text", [""])[0].strip()[:200]
    if not text:
        raise Fail("先输入一个问题")

    def work(s8, model, tok):
        import step11_hallucination as h

        t2s, _ = h.converters()
        prompt = h.chat(tok, text)
        t0 = time.time()
        first = h.generate(model, tok, [prompt])[0]
        samples = h.generate(model, tok, [prompt] * h.SAMPLES, temp=1.0, seed=int(time.time()) % 1000)
        texts = [tok.decode(o).strip() for o in samples]
        return {"answer": tok.decode(first).strip(), "conf": h.confidence(model, tok, prompt, first), "samples": texts,
                "agree": h.agreement([h.clean(x, t2s) for x in texts]), "secs": time.time() - t0}

    return on_qwen(work)


def api_lorainfo(q):
    import step12_lora as s12

    if not s12.SAVE.exists():
        raise Fail("还没有 LoRA 实验的结果：先运行 step12_lora.py（约 4 分钟）")
    return json.loads(s12.SAVE.read_text(encoding="utf-8"))


def api_loratry(q):
    """现场对比：同一个问题，问原模型和加了 LoRA 补丁的模型，各判一次格式。"""
    text = q.get("text", [""])[0].strip()[:200]
    if not text:
        raise Fail("先输入一个问题")

    def work(s12, base, tuned, tok):
        t0 = time.time()
        head, _ = s12.ask(base, tok, text)
        after, _ = s12.ask(tuned, tok, text)
        return {"q": text, "base": head, "tuned": after, "base_fmt": s12.score(head), "fmt": s12.score(after),
                "secs": round(time.time() - t0, 1)}

    return on_lora(work)


ROUTES = {
    "/api/info": api_info,
    "/api/tokenize": api_tokenize,
    "/api/next": api_next,
    "/api/generate": api_generate,
    "/api/score": api_score,
    "/api/embed": api_embed,
    "/api/attention": api_attention,
    "/api/context": api_context,
    "/api/replay": api_replay,
    "/api/sftinfo": api_sftinfo,
    "/api/chat": api_chat,
    "/api/dpoinfo": api_dpoinfo,
    "/api/align": api_align,
    "/api/fwinfo": api_fwinfo,
    "/api/fwask": api_fwask,
    "/api/qinfo": api_qinfo,
    "/api/qnext": api_qnext,
    "/api/qsample": api_qsample,
    "/api/speedinfo": api_speedinfo,
    "/api/kvrace": api_kvrace,
    "/api/thinkinfo": api_thinkinfo,
    "/api/cups": api_cups,
    "/api/halluinfo": api_halluinfo,
    "/api/hcheck": api_hcheck,
    "/api/lorainfo": api_lorainfo,
    "/api/loratry": api_loratry,
}


# ---------------------------------------------------------------- 现场训练（边练边推送）
@torch.no_grad()
def sample_text(last_logits, start: str, n: int, seed: int, ctx: int, fixed: bool) -> str:
    """fixed：模型只能吃固定长度的前文（第 3 步那种），不够就在前面补换行。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    pad = [C.stoi["\n"]] * ctx if fixed else []
    out = [C.stoi[c] for c in start]
    for _ in range(n):
        x = torch.tensor([(pad + out)[-ctx:]], device=s3.DEVICE)
        p = F.softmax(last_logits(x)[0].float(), dim=-1).cpu()
        out.append(int(torch.multinomial(p, 1, generator=g)))
    return "".join(C.show(C.chars[i]) for i in out)


def train_stream(h: "Handler", q: dict) -> None:
    kind = q.get("kind", ["4"])[0]
    if kind not in TRAIN_KINDS:
        kind = "4"
    cfg = TRAIN_KINDS[kind]

    def send(event: str, data: dict) -> None:
        h.wfile.write(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
        h.wfile.flush()

    h.send_response(200)
    h.send_header("Content-Type", "text/event-stream; charset=utf-8")
    h.send_header("Cache-Control", "no-store")
    h.end_headers()
    with N.gate:
        if N.busy:
            send("fail", {"message": "已经在训练了，等它练完"})
            return
        N.busy = True
    try:
        torch.manual_seed(int(time.time()))
        model = build(kind)
        probe = torch.tensor([[C.stoi[c] for c in PROBE]], device=s3.DEVICE)
        kong = C.stoi["空"]
        params = sum(p.numel() for p in model.parameters())
        send("start", {"kind": kind, "name": cfg["name"], "steps": cfg["steps"], "params": params,
                       "uniform": C.uniform, "count_val": C.count_val})
        t0 = time.time()

        is_attn = kind == "attn"

        def last_logits(x):
            out = model(x)
            return out[:, -1] if out.dim() == 3 else out

        def on_report(step, tr, va):
            with torch.no_grad():
                model.eval()
                p = F.softmax(last_logits(probe)[0], -1)[kong].item()
                ev = {"step": step, "train": tr if tr == tr else None, "val": va, "p": p, "secs": time.time() - t0}
                if step % (cfg["steps"] // 8) == 0:
                    ev["sample"] = sample_text(last_logits, "唐僧道：「", 40, seed=step, ctx=s4.BLOCK if is_attn else s3.CTX, fixed=not is_attn)
                model.train()
            send("progress", ev)

        report = set(range(0, cfg["steps"] + 1, cfg["every"]))
        if is_attn:
            s4.train(model, C.train_ids, C.val_ids, cfg["steps"], report, on_report)
            model.eval()
            val = s4.exam(model, C.val_ids)
        else:
            s3.train(model, C.train_ids, C.val_ids, cfg["steps"], 3e-3, report, on_report, weight_decay=cfg["wd"])
            val = s3.val_loss(model, C.val_ids)
        model.eval()
        info = {"kind": kind, "name": cfg["name"], "val": val, "params": params, "at": time.strftime("%H:%M")}
        slot, path = (A, s4.SAVE) if is_attn else (N, SAVE)
        slot.model, slot.info = model, info
        slot.version += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"chars": C.chars, "info": info, "state": model.state_dict()}, path)
        send("done", info)
    except (BrokenPipeError, ConnectionResetError):
        print("（浏览器关掉了训练页面，训练已停止）")
    finally:
        N.busy = False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # 安静一点
        pass

    def reply(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path in ("/", "/index.html"):
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/train":
            return train_stream(self, q)
        fn = ROUTES.get(url.path)
        if fn is None:
            return self.reply(404, b"not found", "text/plain")
        try:
            data, code = fn(q), 200
        except Fail as e:
            data, code = {"error": str(e)}, 200
        except Exception as e:  # noqa: BLE001
            data, code = {"error": f"出错了：{e}"}, 500
        self.reply(code, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")


def main() -> None:
    global C
    print("正在读《西游记》、数数……")
    C = Corpus()
    load_saved()
    threading.Thread(target=get_qwen, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    url = f"http://127.0.0.1:{PORT}"
    print(f"实验台已启动：{url}  （Ctrl+C 退出）")
    if "--no-open" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")


if __name__ == "__main__":
    main()
