"""第 12 步：LoRA 微调，在 Mac 上教 Qwen3.5-0.8B 一个新本事。

教什么：固定的回答格式——先一句结论，再三条要点，最后一句提醒。
为什么选格式：微调擅长改「行为」（说话方式、格式、口吻），不擅长塞「知识」（第 11 步讲过，知识该给资料）。
做法：数据写成 mlx-lm 认的 messages 格式，用 `mlx_lm lora` 训练一个 rank 8 的补丁（只训练 8 层、约百万级参数），
     训练完拿没教过的题目分别问「原模型」和「原模型 + 补丁」，对比格式遵守率，顺带看原来会的常识有没有忘。

运行：
    cd journey/lab && ../../.venv/bin/python step12_lora.py
    cd journey/lab && ../../.venv/bin/python step12_lora.py --iters 200

结果存到 data/playground/lora.json。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = "mlx-community/Qwen3.5-0.8B-MLX-4bit"
DATA = ROOT / "data" / "playground" / "lora"
ADAPTER = ROOT / "data" / "playground" / "lora_adapter"
SAVE = ROOT / "data" / "playground" / "lora.json"
MAX_NEW = 320
TOTAL = 752_392_000  # 原模型参数量，mlx_lm 训练日志里报的数
THINK_RE = re.compile(r"</?think>", re.I)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# 训练集：(问题, 结论, 三条要点, 提醒)。话题故意分散，让模型学的是格式不是内容。
TRAIN: list[tuple[str, str, list[str], str]] = [
    ("怎么开始一个新项目？", "先看清问题再动手，比急着做快得多。",
     ["把要求写成一句话", "找出最不确定的一环", "先做最小的一版看反应"],
     "方向错了，做得越快浪费越多。"),
    ("怎么读一份完全陌生的文档？", "先看目录和结论，再决定哪几章值得细读。",
     ["先扫一遍小标题", "只精读和你目标相关的一段", "把没看懂的术语单独列出来查"],
     "从头读到尾是最慢的读法。"),
    ("怎么判断一条消息是真是假？", "先找它的原始出处，找不到就先当成假。",
     ["看有没有署名、时间、可追查的来源", "搜一下同样的话是不是只在几个号之间转", "情绪特别强的，多半经过加工"],
     "只看到截图和转述时，别急着转给别人。"),
    ("怎么跟同事提反对意见？", "先说清你认同的部分，再讲你担心的地方。",
     ["把分歧落到具体事实上，不评价人", "说出你担心的后果，而不是只说不行", "给一个替代做法"],
     "争论的是事，不是谁对谁错。"),
    ("怎么挑一本书读？", "先想你要解决什么问题，再按问题挑书。",
     ["看目录能不能对上你的问题", "翻一章看作者讲得清不清楚", "别人的书单只当参考"],
     "读不下去的书，放下不丢人。"),
    ("怎么安排一天的工作？", "把最难的一件事放在精力最好的时段。",
     ["早上先定今天必须完成的一件事", "把开会和回消息集中到一个时间段", "留一小时给临时插入的事"],
     "一天做成三件事，已经算有效率。"),
    ("怎么准备一次汇报？", "先定听众要做的决定，再决定讲什么。",
     ["开头一句话说清要他们同意什么", "证据只留支撑结论的那几条", "预演一遍最可能被问的三个问题"],
     "讲完没人提问，多半是没讲清。"),
    ("怎么学一个新软件？", "拿一个真实的小任务去学，比看教程快。",
     ["先把最常用的三个功能摸熟", "遇到问题再查文档，不要先通读", "用自己熟悉的素材做练习"],
     "学会的标志是能不看教程做完。"),
    ("怎么改掉熬夜？", "先把睡觉时间固定，再倒推晚上做什么。",
     ["定一个固定的上床时间", "睡前半小时不看手机", "把没做完的事写下来留到明天"],
     "靠意志力硬扛，撑不过一周。"),
    ("怎么攒下钱？", "先看钱花在哪，再定省哪一块。",
     ["记一个月的账找出大头", "把固定支出压到一个比例以下", "工资到账先转走要存的那部分"],
     "只靠省，不设目标很难坚持。"),
    ("怎么挑一部手机？", "先定预算和最重要的一个需求，再筛型号。",
     ["想清楚最常用的是拍照、续航还是性能", "在预算内挑满足这一项的", "重点看评测里的缺点能不能接受"],
     "参数多不等于适合你。"),
    ("怎么判断要不要换工作？", "先分清是环境的问题还是你的问题。",
     ["写下让你想走的三个具体原因", "看这些问题换个地方会不会一样", "算清新工作的未知成本"],
     "只是因为最近累，先休假再决定。"),
    ("怎么和上级谈涨薪？", "拿结果说话，别拿辛苦说话。",
     ["列出你今年做成的、能量化的事", "了解同岗位的市场价", "把要求说成一个具体数字"],
     "谈之前先想清楚谈不成怎么办。"),
    ("怎么提高阅读速度？", "眼睛别回头，先用较快的速度走一遍。",
     ["用手指或光标带着眼睛走", "第一遍只求知道讲了什么", "重要的部分再回头看第二遍"],
     "回读是速度最大的敌人。"),
    ("怎么做有效的笔记？", "笔记记的是你的想法，不是原文。",
     ["只记让你意外或有用的一句", "用自己的话改写", "标上以后什么场景会用"],
     "抄得再全，也不会再看第二遍。"),
    ("怎么对付拖延？", "把任务切到小得不好意思拖。",
     ["把写报告改成打开文档写三行", "先做五分钟，允许自己停", "把手机放到看不见的地方"],
     "拖的不是事，是开始那一下。"),
    ("怎么判断一个方案靠不靠谱？", "先问它最可能怎么失败。",
     ["找出方案成立依赖的几个前提", "看每个前提有没有被验证过", "想一个更便宜的办法做同样的验证"],
     "说不出失败场景的方案，通常没好想过。"),
    ("怎么问出一个好问题？", "把背景和你的猜测一起说出来。",
     ["先说你想做什么", "说清你卡在哪一步", "说出你猜的原因"],
     "只丢一句不行，别人只能猜。"),
    ("怎么面对别人的批评？", "先分开内容和对错，再决定要不要改。",
     ["先问清具体指哪一次、哪件事", "把能验证的部分记下来", "不认同的地方，等情绪过去再说"],
     "全都接受和全都不听，都是偷懒。"),
    ("怎么面对选择困难？", "先看两个选项最坏能坏到哪。",
     ["把选项减到两个", "写下最坏结果，看能不能承受", "给决定设一个截止时间"],
     "大多数选择都能改，拖着才不能。"),
    ("怎么练口语？", "每天说满十分钟，比周末猛练两小时有用。",
     ["选一个熟悉的话题反复说", "录下来听自己哪里卡", "把卡住的表达单独背下来"],
     "怕说错，就永远开不了口。"),
    ("怎么防诈骗？", "任何要你转账的，都先挂掉电话自己核实。",
     ["不点陌生链接，不装远程控制软件", "自称公检法的一律挂断回拨官方号", "所谓安全账户都是假的"],
     "越急越催的，越是骗局。"),
    ("怎么挑租房？", "先定通勤时间，再看房子本身。",
     ["算一下每天通勤多花的分钟数", "看房时留意水压、隔音、采光", "把中介口头承诺写进合同"],
     "便宜但通勤两小时的房子，住不长。"),
    ("怎么准备面试？", "把简历上每一行都准备成一个故事。",
     ["每个项目写清背景、你的动作、结果", "准备三个搞砸过的例子", "先查清这家公司在做什么"],
     "背题库不如把自己的事讲清楚。"),
    ("怎么保持专注？", "先把干扰源移走，再谈方法。",
     ["关掉所有非必要的通知", "一次只开一个窗口", "定一个二十五分钟的计时"],
     "被打断后先记下来，别马上处理。"),
    ("怎么判断一件事值不值得做？", "先看它做完能改变什么。",
     ["写下做完之后会发生什么", "看这件事有没有替代做法", "估一下要花的真实时间"],
     "只让你感觉忙的事，尽量少做。"),
    ("怎么组织一次会议？", "会前把要决定的事发出去。",
     ["提前发议程和材料", "开场说明今天要定几件事", "当场记下结论和负责人"],
     "没有结论的会，等于没开。"),
    ("怎么写周报？", "写结果和下一步，不写过程。",
     ["开头一句说这周最重要的一件事", "结果尽量带上数字", "下周计划只写三件"],
     "流水账没人看，也没人记得。"),
    ("怎么安慰一个难过的朋友？", "先陪着，别急着给建议。",
     ["先把他的感受说出来", "不要马上讲道理或比惨", "问他现在想聊天还是想安静"],
     "他需要的常常是被听见，不是被指导。"),
    ("怎么开始学一项运动？", "先练动作对不对，再谈强度。",
     ["找会的人看一遍你的动作", "前两周只练基础动作", "频率比单次时长更重要"],
     "一开始就上强度，多半受伤。"),
    ("怎么管住手机？", "把诱惑从眼前的屏幕上拿走。",
     ["删掉最常无意识打开的那两个应用", "把手机放在另一个房间充电", "想看的时候先等十分钟"],
     "只靠忍，几乎没用。"),
    ("怎么判断自己适不适合一个方向？", "先做二十小时再判断，别靠想象。",
     ["找一件这个方向的真实小活做一遍", "看你在做的时候是烦还是兴奋", "问三个已经在做的人真实的一天"],
     "只凭别人说得热闹就转，风险最大。"),
    ("怎么读英文资料？", "先读摘要和结论，再决定要不要精读。",
     ["先把标题和小标题翻一遍", "不懂的词先跳过，抓句子主干", "重要段落再逐句抠"],
     "一个词一个词查，读不完三页。"),
    ("怎么处理突然的加班？", "先问清这件事的截止时间是谁定的。",
     ["确认是真急还是习惯性拖延", "把手上其他事排个优先级", "加班后补一次休息"],
     "每次都硬扛，会变成默认你能扛。"),
    ("怎么挑基金？", "先看它跟踪什么、费用多少，再看收益。",
     ["搞清它买的是哪类资产", "比较管理费和申赎费", "看最大回撤你能不能扛"],
     "只比过去一年的收益，等于买彩票。"),
    ("怎么定一个能完成的目标？", "把目标写成一个能验收的动作。",
     ["写清什么时候做到什么程度", "拆成每周能做完的一小块", "定一个固定的检查时间"],
     "只能靠努力衡量的目标，没法验收。"),
    ("怎么做一次复盘？", "只问三件事：哪里好、哪里坏、下次改什么。",
     ["写清当时你依据什么做的决定", "分清是运气还是能力", "改一条下次就能用上的动作"],
     "复盘写成总结，就白复了。"),
    ("怎么拒绝别人？", "先说感谢或理解，再直接说不。",
     ["不要编一长串理由", "给一个替代时间或方案", "说的时候别笑场别反复道歉"],
     "含糊的拒绝，比直接拒绝更伤人。"),
    ("怎么判断一条信息过时了？", "先看它写的时间，再看它依赖的东西变没变。",
     ["找发布或更新日期", "看它依赖的工具、价格、政策有没有变", "找最新的同类资料对一下"],
     "两年前的具体数字，默认已经变了。"),
    ("怎么开始写作？", "先不管好坏写完一版，再改。",
     ["先把想到的全写下来", "第二天再删一半", "把开头改成一句结论"],
     "边写边改，通常一个字也写不完。"),
]

# 验证集：训练时看泛化用，不参与更新
VALID: list[tuple[str, str, list[str], str]] = [
    ("怎么练演讲？", "先练结构，再练表达。",
     ["只留三段：开头要他们听什么、中间三条证据、结尾要他们做什么", "每段先用一句话说完再展开", "对着手机录一遍看回放"],
     "语速慢下来，停顿比多说有用。"),
    ("怎么判断要不要读研？", "先想清楚读完要去哪，再决定读不读。",
     ["写下读完想做的那份工作", "查那份工作是不是卡学历", "算清两年半的机会成本"],
     "为了逃避找工作去读研，两年后问题还在。"),
    ("怎么安排一次旅行？", "先定时间和预算，再筛目的地。",
     ["按天数倒推能去几个地方", "一天最多安排两个重点", "把交通和住宿先定死"],
     "行程排满的旅行，回来比上班还累。"),
    ("怎么选健身房？", "先看距离，再看器械和教练。",
     ["选单程十五分钟以内的", "去一次非高峰时段看人多不多", "看有没有你要练的器械"],
     "最近的健身房，才是你会去的。"),
    ("怎么带一个新人？", "先让他独立做完一件小事，再放手。",
     ["第一周讲清团队怎么运转", "第二周让他独立做完一件小事", "每天十分钟答疑，别随时打断他"],
     "带人的目标是让他不再需要你。"),
    ("怎么在家人和工作之间分配时间？", "先定不可让的时间，再排工作。",
     ["把每周固定陪家人的时段先划出来", "工作事项排在剩下的格子", "重要日子提前一周标出来"],
     "总说忙完这段，那段永远不会来。"),
]

# 没教过的题目，测格式有没有真的学会（而不是背答案）
EVAL = [
    "怎么判断一款新工具值不值得试？",
    "预算有限的时候怎么做取舍？",
    "怎么跟不熟的人合作一件事？",
    "怎么判断一条招聘信息是不是画饼？",
    "怎么准备一个陌生领域的分享？",
    "几件事同时压过来怎么办？",
    "怎么判断自己学的东西有没有用？",
    "环境很吵的时候怎么工作？",
    "发现自己做错了一件事怎么办？",
    "怎么判断一个说法有没有数据支撑？",
]

# 训练会不会把原来会的常识弄丢（灾难性遗忘）
FORGET = [("水的沸点是多少摄氏度？", "100"), ("中国的首都是哪里？", "北京"), ("一年有多少天？", "365"), ("地球绕着谁转？", "太阳")]

# 只认行首的加粗小标题，避免答案正文里顺口提到「结论」两个字就算对
FMT_RE = {
    "结论": re.compile(r"^\*\*结论\*\*", re.M),
    "要点": re.compile(r"^\*\*要点\*\*", re.M),
    "提醒": re.compile(r"^\*\*提醒\*\*", re.M),
    "三条": re.compile(r"^\s*1[.、]\s*\S.*\n\s*2[.、]\s*\S.*\n\s*3[.、]\s*\S", re.M),
}


def to_row(q: str, head: str, items: list[str], tail: str) -> dict:
    body = "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))
    content = f"**结论**\n{head}\n\n**要点**\n{body}\n\n**提醒**\n{tail}"
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": content}]}


def write_data() -> tuple[int, int]:
    DATA.mkdir(parents=True, exist_ok=True)
    train = [to_row(*r) for r in TRAIN]
    valid = [to_row(*r) for r in VALID]
    for name, split in [("train.jsonl", train), ("valid.jsonl", valid), ("test.jsonl", valid[:2])]:
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in split) + "\n"
        (DATA / name).write_text(text, encoding="utf-8")
    return len(train), len(valid)


def ask(model, tok, q: str) -> tuple[str, float]:
    from mlx_lm import generate

    # enable_thinking=False：0.8B 想太久会跑偏成英文思考流程，关掉才能好好答（见笔记）
    prompt = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                     tokenize=False, enable_thinking=False)
    t0 = time.perf_counter()
    out = generate(model, tok, prompt=prompt, max_tokens=MAX_NEW, verbose=False)
    return THINK_RE.sub("", out).strip(), time.perf_counter() - t0


def score(ans: str) -> dict:
    hits = {k: bool(r.search(ans)) for k, r in FMT_RE.items()}
    return {**hits, "ok": all(hits.values())}


def train(iters: int, num_layers: int) -> float:
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", MODEL, "--train", "--data", str(DATA), "--adapter-path", str(ADAPTER),
        "--mask-prompt", "--num-layers", str(num_layers), "--iters", str(iters),
        "--batch-size", "2", "--grad-accumulation-steps", "2", "--max-seq-length", "512",
        "--grad-checkpoint", "--learning-rate", "1e-5", "--steps-per-report", "20",
        "--steps-per-eval", "10000", "--save-every", "10000",
    ]
    train.curve = []  # type: ignore[attr-defined]
    train.cmd = cmd  # type: ignore[attr-defined]
    print("训练命令：mlx_lm lora " + " ".join(cmd[cmd.index("--model"):]))
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="")
        m = re.match(r"\s*(\d+)\s+(val\s+)?([\d.]+)", ANSI_RE.sub("", line))
        if m:
            train.curve.append({"iter": int(m.group(1)), "loss": float(m.group(3)), "val": bool(m.group(2))})  # type: ignore[attr-defined]
    if proc.wait() != 0:
        raise SystemExit("训练失败，看上面的输出")
    return time.perf_counter() - t0


def main() -> None:
    import mlx.core as mx
    from mlx_lm import load

    iters, layers = 200, 8
    if "--iters" in sys.argv:
        iters = int(sys.argv[sys.argv.index("--iters") + 1])

    n_train, n_valid = write_data()
    print(f"数据：训练 {n_train} 条、验证 {n_valid} 条 -> {DATA.relative_to(ROOT)}")

    print(f"\n加载 {MODEL} ...")
    model, tok = load(MODEL)

    base = [{"q": q, "out": ask(model, tok, q)} for q in EVAL]
    del model, tok
    mx.clear_cache()

    print()
    secs = train(iters, layers)

    model, tok = load(MODEL, adapter_path=str(ADAPTER))
    tuned_n = sum(v.size for v in mx.load(str(ADAPTER / "adapters.safetensors")).values())
    for row in base:
        txt, dt = ask(model, tok, row["q"])
        row["tuned"], row["tuned_s"] = txt, round(dt, 1)
    forget = []
    for q, key in FORGET:
        txt, _ = ask(model, tok, q)
        forget.append({"q": q, "ok": key in txt, "a": txt[:80]})

    evals = [{"q": r["q"], "base": r["out"][0], "tuned": r["tuned"],
              "fmt": score(r["tuned"]), "base_fmt": score(r["out"][0]), "tuned_s": r["tuned_s"]} for r in base]
    samples = [{"q": q, "a": to_row(q, head, items, tail)["messages"][1]["content"]}
               for q, head, items, tail in TRAIN[:3]]
    cfg = json.loads((ADAPTER / "adapter_config.json").read_text())
    tensors = mx.load(str(ADAPTER / "adapters.safetensors"))
    shapes = {}
    for name, v in tensors.items():
        kind = "lora_a" if name.endswith("lora_a") else "lora_b"
        key = f"{kind} {v.shape}"
        shapes[key] = shapes.get(key, 0) + 1
    layers_used = sorted({int(n.split("layers.")[1].split(".")[0]) for n in tensors})
    modules = sorted({re.sub(r"^language_model\.model\.layers\.\d+\.", "", n).split(".lora")[0].split(".")[-1]
                      for n in tensors})
    adapter = {"r": cfg.get("lora_parameters", {}).get("rank"), "scale": cfg.get("lora_parameters", {}).get("scale"),
               "num_layers": cfg.get("num_layers"), "layer_ids": layers_used, "modules": modules,
               "shapes": shapes, "bytes": (ADAPTER / "adapters.safetensors").stat().st_size,
               "command": "mlx_lm lora " + " ".join(train.cmd[train.cmd.index("--model"):])}  # type: ignore[attr-defined]
    out = {"model": MODEL, "iters": iters, "layers": layers, "train_s": round(secs, 1),
           "curve": train.curve, "samples": samples, "adapter": adapter,
           "train_n": n_train, "valid_n": n_valid, "params": TOTAL, "adapter_params": tuned_n,
           "eval": evals,
           "base_ok": sum(e["base_fmt"]["ok"] for e in evals),
           "tuned_ok": sum(e["fmt"]["ok"] for e in evals),
           "forget": forget}
    SAVE.parent.mkdir(parents=True, exist_ok=True)
    SAVE.write_text(json.dumps(out, ensure_ascii=False))
    report(out)


def report(out: dict) -> None:
    n = len(out["eval"])
    print(f"\n=== 格式遵守率（{n} 道没教过的题）===")
    print(f"整条格式全对：微调前 {out['base_ok']}/{n}    微调后 {out['tuned_ok']}/{n}")
    for k in ("结论", "要点", "提醒", "三条"):
        b = sum(e["base_fmt"][k] for e in out["eval"])
        t = sum(e["fmt"][k] for e in out["eval"])
        print(f"  {k}：{b}/{n} -> {t}/{n}")
    print(f"\n训练 {out['iters']} 步用了 {out['train_s']:.0f} 秒；补丁参数 {out['adapter_params']:,}，"
          f"占原模型 {out['adapter_params'] / out['params']:.2%}")
    print(f"\n=== 忘了多少（训练后问常识题）=== {sum(f['ok'] for f in out['forget'])}/{len(out['forget'])} 还答得对")
    for f in out["forget"]:
        if not f["ok"]:
            print(f"  忘了：{f['q']} -> {f['a']}")
    for e in out["eval"][:2]:
        print(f"\n问：{e['q']}")
        print(f"  前：{e['base'][:120]}")
        print(f"  后：{e['tuned'][:200]}")
    print(f"\n结果存到 {SAVE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
