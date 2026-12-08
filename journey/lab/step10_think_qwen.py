"""第 10 步（下）：真推理模型。Qwen3.5-4B 开思考和不开思考，在难题上差多少、多花多少。

第 8 步关掉的思考模式，这里打开：模型先在 <think> … </think> 里写一大段草稿，再写正式回答。
A. 同一组有标准答案的题，三种答法各答一遍：只写答案（不许写过程）、不思考（会在回答里写解题步骤）、思考
   看答对几题、多写多少 token、多花多少时间
B. 限制它最多想多少 token（想到一半强行让它停下作答）：想得越久，答得越对吗？
C. 看一段真实的思考过程

运行：.venv/bin/python journey/lab/step10_think_qwen.py（约 25 分钟）
结果存到 data/playground/think_qwen.json，实验台 ⑬ 会用到。
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import step08_qwen as s8  # noqa: E402

SAVE = ROOT / "data" / "playground" / "think_qwen.json"
SUFFIX = "\n请在最后一行只写「答案：」加上数字。"
BARE = "\n不要写任何过程，直接回答一个数字。"
THINK_MAX = 4096
ANSWER_MAX = 1024
BUDGETS = [0, 256, 512, 1024, 2048]
SAMPLER = dict(temp=0.6, top_p=0.95, top_k=20)  # Qwen 推荐的思考模式设置（精确任务）；两种模式用同一套，比较公平


def cups(swaps: list[tuple[int, int]], start: int = 1) -> int:
    pos = start
    for x, y in swaps:
        pos = y if pos == x else x if pos == y else pos
    return pos


CUP_SWAPS = [(1, 3), (2, 5), (1, 2), (3, 4), (4, 5), (1, 5), (2, 3), (3, 5), (1, 4), (2, 4), (1, 3), (2, 5)]
HARD_SWAPS = [(3, 2), (2, 5), (3, 4), (5, 2), (5, 3), (1, 2), (3, 5), (1, 5), (4, 3), (2, 1),
              (5, 1), (2, 3), (1, 4), (4, 1), (2, 1), (3, 2), (2, 5), (3, 4), (5, 1), (1, 5)]  # 和第 10 步上半的猜球题一样长：20 次
PROBLEMS = [
    ("算术", "计算 37×48 + 125×8 − 999。", 37 * 48 + 125 * 8 - 999),
    ("算术", "计算 (17×23 − 391)×45 + 678÷6。", (17 * 23 - 391) * 45 + 678 // 6),
    ("算术", "1 到 50 所有整数的和，减去 1 到 30 所有整数的和，是多少？", sum(range(1, 51)) - sum(range(1, 31))),
    ("算术", "2 的 20 次方除以 7，余数是多少？", 2**20 % 7),
    ("应用题", "小明有 120 元，买了 3 本书，每本 18 元，又买了 2 支笔，每支 7.5 元。他还剩多少元？", 120 - 3 * 18 - 2 * 7.5),
    ("应用题", "笼子里有鸡和兔共 35 只，一共有 94 只脚。兔有几只？", 12),
    ("应用题", "一个长方形周长 36 厘米，长比宽多 4 厘米。它的面积是多少平方厘米？", 11 * 7),
    ("应用题", "甲单独做一件工作要 6 天，乙单独做要 3 天。两人一起做要几天？", 2),
    ("数数", "英文单词 strawberry 里有几个字母 r？", "strawberry".count("r")),
    ("数数", "英文单词 Mississippi 里字母 s 出现几次？", "Mississippi".count("s")),
    ("数数", "从 1 写到 100，数字 9 一共写了几次？", "".join(map(str, range(1, 101))).count("9")),
    ("数数", "100 以内（不含 100）一共有多少个质数？", sum(all(n % d for d in range(2, int(n**0.5) + 1)) for n in range(2, 100))),
    ("陷阱", "9.11 和 9.9 哪个大？把大的那个乘以 100，结果是多少？", 990),
    ("陷阱", "一根绳子对折，再对折，然后从中间剪一刀，绳子变成几段？", 5),
    ("逻辑", "用 1、2、3、4 四个数字组成没有重复数字的四位数，其中偶数有几个？", 12),
    ("逻辑", "一个三位数，各位数字之和是 17，百位比十位大 1，个位是十位的 2 倍。这个数是多少？", 548),
    ("逻辑", "数列 1, 1, 2, 3, 5, 8, …（每一项是前两项之和），第 15 项是多少？", 610),
    ("日期", "2026 年 12 月 8 日是星期二。2027 年 1 月 1 日是星期几？用数字回答，星期一是 1，星期日是 7。", 5),
    ("日期", "某年 3 月 29 日是星期六，同一年 5 月 1 日是星期几？用数字回答，星期一是 1，星期日是 7。", 4),
    ("猜球", "5 个杯子编号 1 到 5，球在 1 号杯下面。依次交换这些杯子："
     + "，".join(f"{x} 和 {y}" for x, y in CUP_SWAPS) + "。球最后在几号杯下面？", cups(CUP_SWAPS)),
    ("猜球", "3 个杯子编号 1 到 3，球在 2 号杯下面。依次交换：1 和 2，2 和 3，1 和 3，1 和 2，2 和 3。球最后在几号杯下面？",
     cups([(1, 2), (2, 3), (1, 3), (1, 2), (2, 3)], start=2)),
    # 下面是难一些的
    ("难·算术", "计算 4729 × 8365。", 4729 * 8365),
    ("难·算术", "987654321 除以 37，余数是多少？", 987654321 % 37),
    ("难·算术", "3 的 50 次方除以 13，余数是多少？", pow(3, 50, 13)),
    ("难·数数", "有多少个三位数，它的各位数字之和等于 10？", sum(sum(map(int, str(n))) == 10 for n in range(100, 1000))),
    ("难·数数", "1 到 1000 中，既不是 3 的倍数、也不是 5 的倍数的数有多少个？", sum(1 for n in range(1, 1001) if n % 3 and n % 5)),
    ("难·数数", "把 1 到 50 依次连着写成一串数字 123456789101112…，第 60 个数字是几？", int("".join(map(str, range(1, 51)))[59])),
    ("难·数数", "句子 she sells sea shells by the sea shore 里一共有几个字母 s？", "she sells sea shells by the sea shore".count("s")),
    ("难·日期", "2026 年 12 月 8 日是星期二。2031 年 3 月 15 日是星期几？用数字回答，星期一是 1，星期日是 7。", 6),
    ("难·逻辑", "岛上有 A、B、C 三个人，每人要么永远说真话，要么永远说假话。A 说：「B 说假话。」B 说：「C 说假话。」"
     "C 说：「A 和 B 都说假话。」三人中说假话的有几个？", 2),
    ("难·逻辑", "一个两位数，把十位和个位交换后，新数比原数大 36，并且两个数字之和是 10。原数是多少？", 37),
    ("难·应用", "一个水池，单开进水管 4 小时注满，单开出水管 6 小时放空。两管同时打开，空池几小时注满？", 12),
    ("难·猜球", "5 个杯子编号 1 到 5，球在 1 号杯下面。依次交换这些杯子："
     + "，".join(f"{x} 和 {y}" for x, y in HARD_SWAPS) + "。球最后在几号杯下面？", cups(HARD_SWAPS)),
]


def parse(text: str) -> float | None:
    """取「答案：」后面的数字；没有就取全文最后一个数字。先去掉 **、$、\\boxed{} 这些格式记号和千位逗号。"""
    text = re.sub(r"\\(?:boxed|text|mathbf)\{", "", text)
    text = re.sub(r"[*$}{]", "", text)
    text = re.sub(r"(?<=\d)[,，](?=\d{3}\b)", "", text)
    m = re.findall(r"答案[:：]\s*(-?\d+(?:\.\d+)?)", text)
    if not m:
        m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(m[-1]) if m else None


def correct(text: str, gold) -> bool:
    v = parse(text)
    return v is not None and abs(v - float(gold)) < 1e-6


def think_ids(tok, q: str) -> list[int]:
    text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)
    return tok.encode(text, add_special_tokens=False)


def run_batch(model, tok, prompts: list[list[int]], max_tokens: int) -> tuple[list[list[int]], float]:
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    t0 = time.time()
    r = batch_generate(model, tok, prompts, max_tokens=max_tokens, return_token_ids=True,
                       sampler=make_sampler(**SAMPLER), completion_batch_size=32, prefill_batch_size=8)
    return r.token_ids, time.time() - t0


def split_think(tok, ids: list[int]) -> tuple[list[int], list[int], bool]:
    """思考模式的输出：草稿 </think> 正式回答。返回 (草稿 token, 回答 token, 草稿有没有自己写完)。"""
    end = tok.convert_tokens_to_ids("</think>")
    if end in ids:
        i = ids.index(end)
        return ids[:i], ids[i + 1 :], True
    return ids, [], False


EXTEND_TO = 16384


def extend() -> None:
    """D. 上面被 4096 个 token 上限打断的题，从断开的地方接着想，最多想到 EXTEND_TO 个 token。"""
    import mlx.core as mx

    out = json.loads(SAVE.read_text(encoding="utf-8"))
    rows = out["rows"]
    model, tok = s8.load_qwen()
    stop = tok.encode("\n</think>\n\n", add_special_tokens=False)
    # 先修一个上面的问题：草稿想完了，但"草稿 + 回答"一共只给了 THINK_MAX 个 token，回答写到一半被截断。
    # 这种题用想完的草稿重新作答，回答另给 ANSWER_MAX 个 token。
    # </think> 这个记号本身不算在草稿或回答里，所以被截断的那些一共是 THINK_MAX − 1 个
    cut = [i for i, r in enumerate(rows) if r["done"] and r["on_tokens"] >= THINK_MAX - 1 and "fixed" not in r]
    if cut:
        mx.random.seed(2)
        fixed, _ = run_batch(model, tok, [think_ids(tok, rows[i]["q"] + SUFFIX) + tok.encode(rows[i]["draft"], add_special_tokens=False)
                                          + stop for i in cut], ANSWER_MAX)
        print(f"D0. 草稿想完、但回答被总长度截断的 {len(cut)} 题，重新作答：")
        for i, ids in zip(cut, fixed):
            r = rows[i]
            r["fixed"] = {"before": r["on_ok"]}
            r["on"] = tok.decode(ids)
            r["on_ok"] = correct(r["on"], r["gold"])
            r["on_tokens"] = r["draft_tokens"] + len(ids)
            print(f"   {s8.show(r['q'], 24)}：{'✓' if r['fixed']['before'] else '✗'} → {'✓' if r['on_ok'] else '✗'}")
        hard = [r for r in rows if r["kind"].startswith("难")]
        on = out["summary"]["on"]
        on.update(ok=sum(r["on_ok"] for r in rows), ok_hard=sum(r["on_ok"] for r in hard),
                  tokens=sum(r["on_tokens"] for r in rows) / len(rows))
        for c in out.get("curve", []):
            if c["budget"] == "full":
                c.update(ok=on["ok"], ok_hard=on["ok_hard"], tokens=on["tokens"])
        print(f"   改正后，思考（上限 {THINK_MAX}）：全部答对 {on['ok']}/{len(rows)}，难题 {on['ok_hard']}/{len(hard)}")
        SAVE.write_text(json.dumps(out, ensure_ascii=False))
    todo = [i for i, r in enumerate(rows) if not r["done"] and "ext" not in r]
    if not todo:
        summarize_full(out)
        SAVE.write_text(json.dumps(out, ensure_ascii=False))
        return
    prompts, drafts = [], []
    for i in todo:
        d = tok.encode(rows[i]["draft"], add_special_tokens=False)
        drafts.append(d)
        prompts.append(think_ids(tok, rows[i]["q"] + SUFFIX) + d)
    mx.random.seed(1)
    more, secs = run_batch(model, tok, prompts, EXTEND_TO - THINK_MAX)
    redo = []
    for j, i in enumerate(todo):
        draft, ans, done = split_think(tok, more[j])
        rows[i]["ext"] = {"draft_tokens": len(drafts[j]) + len(draft), "done": done, "answer_ids": ans,
                          "draft_tail": tok.decode(draft[-1500:]).strip()}
        if not done or not ans or len(more[j]) >= EXTEND_TO - THINK_MAX:  # 没想完，或者回答被总长度截断
            redo.append(j)
    if redo:  # 想到 16k 还没想完的，强行作答
        fixed, _ = run_batch(model, tok, [prompts[j] + split_think(tok, more[j])[0] + stop for j in redo], ANSWER_MAX)
        for j, ids in zip(redo, fixed):
            rows[todo[j]]["ext"]["answer_ids"] = ids
    print(f"D. {len(todo)} 道被 {THINK_MAX} 个 token 上限打断的题，接着想（最多想到 {EXTEND_TO} 个），用了 {secs:.0f} 秒")
    print(f"   {'题目':<34}{'答案':>10}{'4096 时打断':>12}{'想完':>10}{'一共想了':>10}")
    for i in todo:
        r, e = rows[i], rows[i]["ext"]
        e["answer"] = tok.decode(e.pop("answer_ids"))
        e["ok"] = correct(e["answer"], r["gold"])
        v = parse(e["answer"])
        print(f"   {s8.show(r['q'], 20):<34}{r['gold']:>10g}{('✓' if r['on_ok'] else '✗'):>12}"
              f"{('✓ ' if e['ok'] else '✗ ') + (f'{v:g}' if v is not None else '—'):>10}"
              f"{e['draft_tokens']:>9}{'' if e['done'] else '+'}")
    out["summary"]["full"] = {"secs": secs, "still_unfinished": len(redo), "extend_to": EXTEND_TO}
    summarize_full(out)
    SAVE.write_text(json.dumps(out, ensure_ascii=False))


def summarize_full(out: dict) -> None:
    """想完为止 = 被打断的题用接着想完的结果，其余用原来的。"""
    rows = out["rows"]
    full = out["summary"].setdefault("full", {"secs": 0, "still_unfinished": 0, "extend_to": EXTEND_TO})
    full["ok"] = sum((r["ext"]["ok"] if "ext" in r else r["on_ok"]) for r in rows)
    full["ok_hard"] = sum((r["ext"]["ok"] if "ext" in r else r["on_ok"]) for r in rows if r["kind"].startswith("难"))
    full["tokens"] = sum((r["ext"]["draft_tokens"] if "ext" in r else r["draft_tokens"]) for r in rows) / len(rows)
    print(f"   想完为止：全部答对 {full['ok']}/{len(rows)}，难题 {full['ok_hard']}/{out['summary']['n_hard']}，"
          f"平均每题草稿 {full['tokens']:.0f} 个 token；想到 {EXTEND_TO} 还没想完的 {full['still_unfinished']} 题")


def main() -> None:
    import mlx.core as mx

    model, tok = s8.load_qwen()
    qs = [q + SUFFIX for _, q, _ in PROBLEMS]
    gold = [g for _, _, g in PROBLEMS]
    n = len(PROBLEMS)
    out: dict = {"repo": s8.REPO, "sampler": SAMPLER, "problems": [[k, q, g] for k, q, g in PROBLEMS]}

    # A. 三种答法
    mx.random.seed(0)
    bare_ids, bare_s = run_batch(model, tok, [s8.chat_ids(tok, q + BARE) for _, q, _ in PROBLEMS], 24)
    mx.random.seed(0)
    off_ids, off_s = run_batch(model, tok, [s8.chat_ids(tok, q) for q in qs], ANSWER_MAX)
    mx.random.seed(0)
    on_raw, on_s = run_batch(model, tok, [think_ids(tok, q) for q in qs], THINK_MAX)
    on = []
    for ids in on_raw:
        draft, ans, done = split_think(tok, ids)
        on.append({"draft": draft, "answer": ans, "done": done})
    unfinished = [i for i, r in enumerate(on) if not r["done"] or not r["answer"]]
    stop = tok.encode("\n</think>\n\n", add_special_tokens=False)
    if unfinished:  # 草稿写到上限还没想完的，强行让它停下作答
        fixed, _ = run_batch(model, tok, [think_ids(tok, qs[i]) + on[i]["draft"] + stop for i in unfinished], ANSWER_MAX)
        for i, ids in zip(unfinished, fixed):
            on[i]["answer"] = ids
    rows = []
    for i, (kind, q, g) in enumerate(PROBLEMS):
        a_bare, a_off, a_on = tok.decode(bare_ids[i]), tok.decode(off_ids[i]), tok.decode(on[i]["answer"])
        rows.append({"kind": kind, "q": q, "gold": g,
                     "bare": a_bare, "bare_tokens": len(bare_ids[i]), "bare_ok": correct(a_bare, g),
                     "off": a_off, "off_tokens": len(off_ids[i]), "off_ok": correct(a_off, g),
                     "draft": tok.decode(on[i]["draft"]).strip(), "draft_tokens": len(on[i]["draft"]), "done": on[i]["done"],
                     "on": a_on, "on_tokens": len(on[i]["draft"]) + len(on[i]["answer"]), "on_ok": correct(a_on, g)})
    out["rows"] = rows
    hard = [r for r in rows if r["kind"].startswith("难")]
    summ = {"n": n, "n_hard": len(hard), "unfinished": len(unfinished)}
    for key, secs in (("bare", bare_s), ("off", off_s), ("on", on_s)):
        summ[key] = {"ok": sum(r[f"{key}_ok"] for r in rows), "ok_hard": sum(r[f"{key}_ok"] for r in hard),
                     "tokens": sum(r[f"{key}_tokens"] for r in rows) / n, "secs": secs}
    out["summary"] = summ
    SAVE.parent.mkdir(parents=True, exist_ok=True)
    SAVE.write_text(json.dumps(out, ensure_ascii=False))
    print(f"A. {n} 道有标准答案的题，其中 {len(hard)} 道难题（温度 {SAMPLER['temp']}、top-p {SAMPLER['top_p']}、top-k {SAMPLER['top_k']}，每题答一次）")
    print(f"   {'':<16}{'全部答对':>8}{'难题答对':>8}{'平均写多少 token':>16}{'一共用时':>8}")
    for key, name in (("bare", "只写答案、不许写过程"), ("off", "不思考（会写解题步骤）"), ("on", "思考")):
        x = summ[key]
        print(f"   {s8.show(name):<16}{x['ok']:>5}/{n}{x['ok_hard']:>6}/{len(hard)}{x['tokens']:>14.0f}{x['secs']:>9.0f}s")
    print(f"   （思考草稿超过 {THINK_MAX} 个 token、被强行打断的：{len(unfinished)} 题）")
    mark = lambda ok, t: ("✓ " if ok else "✗ ") + (f"{parse(t):g}" if parse(t) is not None else "—")  # noqa: E731
    print(f"   {'类型':<6}{'题目':<34}{'答案':>10}{'只写答案':>12}{'不思考':>12}{'思考':>12}{'草稿':>7}")
    for r in rows:
        print(f"   {r['kind']:<5}{s8.show(r['q'], 20):<34}{r['gold']:>10g}{mark(r['bare_ok'], r['bare']):>12}"
              f"{mark(r['off_ok'], r['off']):>12}{mark(r['on_ok'], r['on']):>12}{r['draft_tokens']:>7}")

    # B. 限制想多久
    print("\nB. 限制最多想多少 token：草稿写到上限就强行插入 </think>，让它马上作答")
    curve = []
    for b in BUDGETS + ["full"]:
        if b == "full":
            ok, ok_h, used = summ["on"]["ok"], summ["on"]["ok_hard"], summ["on"]["tokens"]
        else:
            prompts = [think_ids(tok, qs[i]) + on[i]["draft"][:b] + stop for i in range(n)]
            mx.random.seed(0)
            ans, _ = run_batch(model, tok, prompts, ANSWER_MAX)
            good = [correct(tok.decode(a), gold[i]) for i, a in enumerate(ans)]
            ok, ok_h = sum(good), sum(g for g, r in zip(good, rows) if r["kind"].startswith("难"))
            used = sum(min(b, len(on[i]["draft"])) + len(ans[i]) for i in range(n)) / n
        curve.append({"budget": b, "ok": ok, "ok_hard": ok_h, "tokens": used})
        label = "不限" if b == "full" else f"{b}"
        print(f"   最多想 {label:>5} 个 token：全部答对 {ok:>2}/{n}，难题 {ok_h:>2}/{len(hard)}，平均一共写 {used:>5.0f} 个 token")
    out["curve"] = curve
    SAVE.write_text(json.dumps(out, ensure_ascii=False))

    # C. 一段真实的思考
    pick = next((r for r in rows if r["on_ok"] and not r["off_ok"]), rows[0])
    print(f"\nC. 一段真实的思考：「{pick['q']}」（不思考时答：{s8.show(pick['off'][-60:], 60)}）")
    print("   " + pick["draft"][:1200].replace("\n", "\n   ") + ("……" if len(pick["draft"]) > 1200 else ""))
    print(f"   正式回答：{pick['on'].strip()[-200:]}")
    print(f"\n   结果存到 {SAVE.relative_to(ROOT)}，实验台 ⑬ 会用到")


if __name__ == "__main__":
    if "--extend" in sys.argv:
        extend()
    else:
        main()
        extend()
