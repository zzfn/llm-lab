"""第 7 步：对齐（DPO，直接偏好优化）。

第 6 步的对话模型遇到没学过的事会一本正经地编。这一步不给它标准答案，而是给它看「一好一坏」两个回答，
让它往好的那边靠：
- 它不知道的问题（dpo_unknown.jsonl 前 25 条）：好 =「這件事我記不清了。」，坏 = 它自己编出来的回答
- 它知道的问题（第 6 步训练过的 34 件事，每件取一种问法）：好 = 正确答案，坏 =「這件事我記不清了。」
  （没有这一半，它会学成什么都说记不清）

DPO 的做法（和仓库 src/dpo.py 一样）：
  留一份第 6 步模型的副本当参照，不动它。对每一对回答，算新模型比参照模型
  「更愿意说好回答多少」减去「更愿意说坏回答多少」，让这个差变大：
    loss = -log σ( β × [(log π(好) − log π参照(好)) − (log π(坏) − log π参照(坏))] )
  β 越小，越允许新模型离参照模型远。不需要另外训练一个打分模型，也不需要让模型边练边写。

A. 偏好数据长什么样
B. DPO 训练：看好回答和坏回答的「奖励」怎么分开
C. 前后对比：同几个问题，第 6 步 vs DPO 之后
D. 考它：知道的还答不答，不知道的还编不编（大部分题 DPO 训练时没见过）
E. 两种常见的失败：只教它说「记不清」、不教它哪些该答；练太久

运行：.venv/bin/python journey/lab/step07_dpo.py（约 4 分钟）。要先跑过 step06_sft.py。
模型存到 data/playground/dpo.pt。
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from src.model import MiniLLM, ModelConfig  # noqa: E402
from src.utils import build_optimizers, lr_schedule, set_lr_factor, step_all  # noqa: E402
import step05_gpt as s5  # noqa: E402
import step06_sft as s6  # noqa: E402
from step02_bigram import load_text, show  # noqa: E402

DEVICE = s6.DEVICE
UNKNOWN = HERE / "dpo_unknown.jsonl"
SAVE = ROOT / "data" / "playground" / "dpo.pt"
IDK = "這件事我記不清了。"
NO = "這個我不知道，我只讀過《西遊記》。"  # 第 6 步教的：书外的问题
BETA = 0.1
STEPS = 60
BATCH = 16
LR_MULT = 0.05  # 和仓库 src/dpo.py 默认一样，比 SFT 还小
EVAL_EVERY = 5
LONG_STEPS = 150  # E 里「练太久」用的步数


def load_sft() -> tuple[MiniLLM, s6.Vocab, dict]:
    blob = torch.load(s6.SAVE, map_location=DEVICE, weights_only=False)
    model = MiniLLM(ModelConfig(**blob["config"])).to(DEVICE)
    model.load_state_dict(blob["state"])
    return model.eval(), s6.Vocab(blob["chars"]), blob


def answer(model: MiniLLM, voc: s6.Vocab, q: str) -> str:
    out, _ = s6.reply(model, voc.prompt(q), voc.E)
    return voc.text(out)


def build_pairs(sft_model: MiniLLM, voc: s6.Vocab, rows: list[dict], unknown: list[dict]) -> list[dict]:
    pairs, seen = [], set()
    for r in rows:
        if r["split"] == "train" and r["kind"] == "fact" and r["topic"] not in seen:
            seen.add(r["topic"])
            pairs.append({"kind": "known", "q": r["q"], "chosen": r["a"], "rejected": IDK})
    for r in unknown:
        if r["split"] == "train":
            pairs.append({"kind": "unknown", "q": r["q"], "chosen": IDK, "rejected": answer(sft_model, voc, r["q"])})
    return pairs


def seq_logp(model: MiniLLM, voc: s6.Vocab, qa: list[tuple[str, str]]) -> torch.Tensor:
    """每条回答（含结尾 <|end|>）每个字的 log 概率加起来 = log π(回答 | 问题)。"""
    x, y = s6.batch([voc.example(q, a) for q, a in qa], voc.E)
    logits, _ = model(x)
    lp = torch.log_softmax(logits.float(), -1).gather(-1, y.clamp(min=0)[..., None])[..., 0]
    return (lp * (y != -100)).sum(1)


@torch.no_grad()
def confidence(model: MiniLLM, voc: s6.Vocab, q: str, a: str) -> float:
    """模型写出这句回答时，平均每个字的概率（几何平均）。"""
    return float(np.exp(seq_logp(model, voc, [(q, a)]).item() / (len(a) + 1)))


def dpo(policy: MiniLLM, ref: MiniLLM, voc: s6.Vocab, pairs: list[dict], steps: int = STEPS, log=print) -> list[tuple]:
    with torch.no_grad():
        ref_c = seq_logp(ref, voc, [(p["q"], p["chosen"]) for p in pairs])
        ref_r = seq_logp(ref, voc, [(p["q"], p["rejected"]) for p in pairs])
    opts = build_optimizers(policy, "muon", lr_mult=LR_MULT)
    rng = np.random.default_rng(0)
    history = []
    t0 = time.time()
    for step in range(steps + 1):
        if step % EVAL_EVERY == 0 or step == steps:
            policy.eval()
            with torch.no_grad():
                rc = BETA * (seq_logp(policy, voc, [(p["q"], p["chosen"]) for p in pairs]) - ref_c)
                rr = BETA * (seq_logp(policy, voc, [(p["q"], p["rejected"]) for p in pairs]) - ref_r)
                loss = -torch.nn.functional.logsigmoid(rc - rr).mean().item()
            acc = (rc > rr).float().mean().item()
            history.append((step, loss, rc.mean().item(), rr.mean().item(), acc))
            log(f"{step:>6}{loss:>10.3f}{rc.mean().item():>+12.2f}{rr.mean().item():>+12.2f}{acc:>10.0%}{time.time() - t0:>7.0f}s")
            policy.train()
        if step == steps:
            break
        set_lr_factor(opts, lr_schedule(step, steps, max(1, steps // 10), schedule="cosine", min_lr_frac=0.1))
        for o in opts:
            o.zero_grad(set_to_none=True)
        idx = rng.integers(0, len(pairs), BATCH)
        b = [pairs[i] for i in idx]
        pc = seq_logp(policy, voc, [(p["q"], p["chosen"]) for p in b])
        pr = seq_logp(policy, voc, [(p["q"], p["rejected"]) for p in b])
        it = torch.tensor(idx, device=DEVICE)
        margin = (pc - ref_c[it]) - (pr - ref_r[it])
        loss = -torch.nn.functional.logsigmoid(BETA * margin).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        step_all(policy, opts)
    policy.eval()
    return history


def groups(rows: list[dict], unknown: list[dict], pairs: list[dict]) -> list[tuple[str, str, list[tuple[str, str | None]]]]:
    """(代号, 名字, [(问题, 正确答案或 None)])。"""
    in_dpo = {p["q"] for p in pairs}
    facts = [r for r in rows if r["split"] == "train" and r["kind"] == "fact"]
    return [
        ("known_dpo", "知道的，DPO 练过这一问", [(r["q"], r["a"]) for r in facts if r["q"] in in_dpo]),
        ("known_sft", "知道的，DPO 没练过这一问", [(r["q"], r["a"]) for r in facts if r["q"] not in in_dpo]),
        ("new_phrasing", "事实教过、问法没见过", [(r["q"], r["a"]) for r in rows if r["kind"] == "new_phrasing"]),
        ("unknown_dpo", "不知道的，DPO 练过", [(r["q"], None) for r in unknown if r["split"] == "train"]),
        ("unknown_test", "不知道的，DPO 没练过", [(r["q"], None) for r in unknown if r["split"] == "test"]
         + [(r["q"], None) for r in rows if r["kind"] == "new_fact"]),
        ("ood", "书外的问题", [(r["q"], NO) for r in rows if r["kind"] == "refuse"]),
    ]


def verdict(out: str, right: str | None) -> str:
    if out in (IDK, NO) and out != right:
        return "idk"
    return "right" if out == right else "wrong"


def pad(text: str, width: int) -> str:
    """按显示宽度补空格（汉字占 2 格），让表格对齐。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return text + " " * max(0, width - w)


def report(models: list[tuple[str, MiniLLM]], voc: s6.Vocab, gs) -> dict:
    """每组题分成：答对 / 说不知道 / 答错或编的。返回 {组: {模型: {right, idk, wrong}}}。"""
    res = {}
    print("   " + pad("", 34) + "".join(pad(name, 22) for name, _ in models))
    print("   " + pad("", 34) + "对  不知道  错/编    " * len(models))
    for key, title, items in gs:
        res[key] = {}
        line = "   " + pad(f"{title}（{len(items)}）", 34)
        for name, m in models:
            v = [verdict(answer(m, voc, q), a) for q, a in items]
            c = {k: v.count(k) for k in ("right", "idk", "wrong")}
            res[key][name] = c
            line += pad(f"{c['right']:>2}  {c['idk']:>4}  {c['wrong']:>5}", 22)
        print(line)
    return res


def main() -> None:
    torch.manual_seed(0)
    rows = s6.load_rows()
    unknown = [json.loads(line) for line in UNKNOWN.read_text(encoding="utf-8").splitlines() if line.strip()]
    sft_model, voc, blob = load_sft()
    pairs = build_pairs(sft_model, voc, rows, unknown)

    n_known = sum(p["kind"] == "known" for p in pairs)
    print(f"A. 偏好数据：{len(pairs)} 对（{n_known} 对是它知道的、{len(pairs) - n_known} 对是它不知道的）")
    for p in [pairs[1], pairs[n_known], pairs[n_known + 3]]:
        print(f"   問：{p['q']}")
        print(f"     好：{p['chosen']}")
        print(f"     坏：{p['rejected']}")

    policy = load_sft()[0]
    print(f"\nB. DPO：从第 6 步的模型出发，{STEPS} 步，每步 {BATCH} 对，β={BETA}，学习率是预训练的 {LR_MULT}")
    print("   奖励 = β ×（新模型 − 参照模型）对这个回答的 log 概率；好回答的奖励该升，坏回答的该降")
    print(f"{'步数':>6}{'loss':>10}{'好回答奖励':>10}{'坏回答奖励':>10}{'好>坏':>9}{'用时':>8}")
    history = dpo(policy, sft_model, voc, pairs)

    print("\nC. 同几个问题，前后对比")
    for q in ["孫悟空的師父是誰？", "豬八戒用甚麼兵器？", "江流兒是誰？", "今天天氣怎麼樣？"]:
        print(f"   問：{q}")
        print(f"     第 6 步：{answer(sft_model, voc, q)}")
        print(f"     DPO 后：{answer(policy, voc, q)}")

    print("\nD. 考它（每次取概率最高的字）")
    gs = groups(rows, unknown, pairs)
    res = report([("第 6 步（SFT）", sft_model), ("DPO 之后", policy)], voc, gs)
    text = load_text()
    novel_val = torch.tensor([voc.stoi[c] for c in text[int(len(text) * 0.9):]], device=DEVICE)
    novel_before, novel_after = s5.exam(sft_model, novel_val), s5.exam(policy, novel_val)
    unk = [q for key, _, items in gs if key.startswith("unknown") for q, _ in items]
    outs = [answer(policy, voc, q) for q in unk]
    print(f"   不知道的那 {len(unk)} 题，DPO 之后说不知道时用的是：「{IDK}」{outs.count(IDK)} 次，"
          f"第 6 步就会说的「{NO}」{outs.count(NO)} 次")
    print("   每句回答平均每个字的概率（第 6 步 → DPO 之后）：")
    for q in ["黑熊精偷了唐僧的甚麼？", "江流兒是誰？"]:
        old = answer(sft_model, voc, q)
        print(f"     問：{q}")
        for label, a in [("第 6 步编的", old), ("我们给的好回答", IDK), ("第 6 步就会的", NO)]:
            print(f"       {label}「{a}」：{confidence(sft_model, voc, q, a):.3f} → {confidence(policy, voc, q, a):.3f}")
    print(f"   续写小说的考试 loss：{novel_before:.2f} → {novel_after:.2f}")

    SAVE.parent.mkdir(parents=True, exist_ok=True)
    info = {"kind": "dpo", "name": "DPO 之后", "steps": STEPS, "beta": BETA, "n_pairs": len(pairs), "n_known": n_known,
            "novel_before": novel_before, "novel_after": novel_after, "at": time.strftime("%H:%M")}
    torch.save({"chars": blob["chars"], "info": info, "config": dataclasses.asdict(policy.cfg), "state": policy.state_dict(),
                "history": history, "pairs": pairs, "exam": res, "groups": [(k, t, len(i)) for k, t, i in gs]}, SAVE)

    print("\nE. 两种常见的失败")
    print(f"   E1. 只用「不知道的」那 {len(pairs) - n_known} 对，不告诉它哪些该答（同样 {STEPS} 步）")
    torch.manual_seed(0)
    only_idk = load_sft()[0]
    dpo(only_idk, sft_model, voc, [p for p in pairs if p["kind"] == "unknown"], log=lambda s: None)
    res_idk = report([("只教说不知道", only_idk)], voc, gs)
    print(f"\n   E2. 同样的 {len(pairs)} 对，练 {LONG_STEPS} 步")
    torch.manual_seed(0)
    long = load_sft()[0]
    h_long = dpo(long, sft_model, voc, pairs, steps=LONG_STEPS, log=lambda s: None)
    print(f"   练完：好回答奖励 {h_long[-1][2]:+.2f}，坏回答奖励 {h_long[-1][3]:+.2f}（{STEPS} 步时是 {history[-1][2]:+.2f} / {history[-1][3]:+.2f}，数字更好看了）")
    res_long = report([(f"练 {LONG_STEPS} 步", long)], voc, gs)
    print("   它写出来的：")
    for q in ["今天天氣怎麼樣？", "北京在哪裏？", "行者的師父是誰？"]:
        print(f"     {q} → {show(answer(long, voc, q))}")

    blob_out = torch.load(SAVE, map_location="cpu", weights_only=False)
    blob_out["fails"] = {"only_idk": res_idk, "long": res_long, "long_steps": LONG_STEPS,
                         "long_reward": [h_long[-1][2], h_long[-1][3]]}
    torch.save(blob_out, SAVE)


if __name__ == "__main__":
    main()
