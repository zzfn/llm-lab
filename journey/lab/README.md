# 一步步做：Claude 写代码，你看效果

## 拉下来 3 步跑通

在仓库根目录执行（需 Python 3.11+，推荐 `uv`）：

```bash
# 1. 建环境并装基础依赖（torch + numpy + pytest）
uv venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[dev]"

# 2. 自动准备《西游记》公版语料和 data/tokenizer.json（均在 .gitignore 中）
.venv/bin/python journey/lab/setup_data.py

# 3. 按需装可选依赖
#    - 第 1 步分词对比 & 简繁转换
uv pip install --python .venv/bin/python transformers huggingface_hub opencc-python-reimplemented
#    - 第 7b 步 Hugging Face 框架对比（可选）
uv pip install --python .venv/bin/python transformers trl peft accelerate datasets
#    - 第 8–12 步真模型 Qwen3.5（仅 Apple Silicon Mac，首次下载约 3 GB）
uv pip install --python .venv/bin/python mlx-lm
```

**运行顺序提示**（后面的步骤会读取前面生成的权重）：

- `step02_bigram.py`、`step02_loss_demo.py`、`step03_neural.py`、`step04_attention.py`、`step05_gpt.py`：仅需基础依赖 + `setup_data.py`（其中 `step05_gpt.py` 生成 `gpt.pt`，Mac 约 20 分钟；想快速验证可先用 `--preset pico --steps 400`）
- `step06_sft.py` 依赖 `data/playground/gpt.pt`（第 5 步产出）
- `step07_dpo.py` 依赖 `data/playground/sft.pt`（第 6 步产出）
- `step07b_frameworks.py` 依赖 `gpt.pt` 和 `dpo.pt`
- `step08`–`step12` 仅限 Apple Silicon Mac（`mlx-lm`）；下载模型卡住时加 `HF_HUB_DISABLE_XET=1`
- `step10_think_small.py` 只用 PyTorch，不依赖 Mac MLX

每一步一个脚本，运行：`.venv/bin/python journey/lab/stepNN_xxx.py`。每步讲到的要点记在 `journey/notes/lab.md`。

## 实验台：每一步都能自己动手玩

```bash
.venv/bin/python journey/lab/playground.py   # 自动打开 http://127.0.0.1:8765 ，Ctrl+C 退出
```

- ① 分词：输入任意文字，对比 llm-lab 小分词器和 Qwen3.5 分词器怎么切
- ② 猜下一个字：看模型给下一个字的概率，点候选一个字一个字往下写；或调温度让它自己写
- ③ 打分（loss）：输入一句话，看每个字扣了多少分；试试书里的话、现代的话、倒着写
- ④ 现场训练：点一下从随机数开始训练，实时看训练 loss 和考试 loss 两条线
- ⑤ 词向量地图：常用字按模型学到的数字摆在平面上，点一个字看最像它的字
- ⑥ 注意力：点句子里任意一个字，看 attention 模型读到这里时往前看了哪些字；还有"看到的字越多，猜得越准"的对比
- ⑦ GPT 训练回放：拖动滑块看第 5 步的完整小 GPT 在训练不同时刻写出来的字，加上 loss 曲线和四个模型的成绩对比
- ⑧ 对话（SFT）：问第 6 步的对话模型一个问题，和第 5 步只会续写的模型左右对比；还能看到对话模板里哪些字算 loss
- ⑨ 对齐（DPO）：看偏好数据长什么样，问它问题对比 DPO 前后，看它对几句回答各有多大把握，还有训练曲线、考试结果和两种失败
- ⑩ 手写 vs 框架：第 5～7 步用 Hugging Face 框架再做一遍的成绩对比（预训练曲线、对照实验、SFT、LoRA、DPO、代码量），同一个问题问五个模型
- ⑪ 真模型：温度和 top-p：Qwen3.5-4B 在 Mac 上跑，拖温度、top-p、top-k 滑块看下一个词的概率怎么变，点候选词替它往下写，或按当前设置写 5 次；还有脚本跑出来的对比表
- ⑫ 速度：KV cache：现场比一次有 KV cache 和没有各写 30 个 token 的速度；还有上下文越长越慢、多轮对话复用 cache、KV cache 占多少内存的图表
- ⑬ 推理：先想再答：出猜球题考我们自己练的小模型（直接写 / 写过程 / 强化学习之后），两种写法和强化学习的正确率曲线；Qwen3.5 只写答案、不思考、思考三种答法的对比，能翻看每道题的思考草稿，还有思考预算曲线
- ⑭ 幻觉：拿《西游记》原文当标准答案，看 Qwen 四类题（回目、书里没有的人物、错误前提、冷门细节）在四种问法下对、说不知道、编造各多少，逐题看回答；现场问任意问题，看它答 5 遍一不一样
- ⑮ LoRA 微调：看 40 条训练数据长什么样、训练命令和 loss 曲线、补丁加在哪几层哪些矩阵、多少参数；现场问同一个问题，左右并排比原模型和加补丁后的回答（第一次要点几十秒加载）

语料是繁体《西游记》，输入简体会自动转繁体（需要 `uv pip install --python .venv/bin/python opencc-python-reimplemented`，没装就只能输入繁体）。④ 练出来的模型存在 `data/playground/`（`neural.pt` 是第 3 步那种，`attn.pt` 是第 4 步的 attention 模型，跑 `step04_attention.py` 也会生成；`gpt.pt` 是第 5 步的完整小 GPT，只能由 `step05_gpt.py` 练出来，约 25 分钟；`sft.pt` 是第 6 步的对话模型，由 `step06_sft.py` 练出来，约 1 分半；`dpo.pt` 是第 7 步 DPO 之后的模型，由 `step07_dpo.py` 练出来，约 2 分半；`hf/` 里是第 7 步加餐用框架练的模型，由 `step07b_frameworks.py` 练出来，约 15 分钟，需要先装框架：`uv pip install --python .venv/bin/python transformers trl peft accelerate datasets`；`qwen_sampling.json` 是第 8 步脚本 `step08_qwen.py` 跑出来的对比结果，`speed.json` 是第 9 步 `step09_speed.py` 的结果，`think_small.pt` 和 `think_qwen.json` 是第 10 步两个脚本的结果，`hallu.json` 是第 11 步的结果，`lora.json` 和 `lora_adapter/` 是第 12 步微调前后的对比和 7 MB 的 LoRA 补丁）。⑪ 要用 mlx-lm（`uv pip install --python .venv/bin/python mlx-lm`），第一次会下载约 3 GB 的 Qwen3.5-4B；下载卡住不动时，加 `HF_HUB_DISABLE_XET=1` 再试。

## 从零造一个会说话的模型（W1–W2）

- [x] 第 1 步 分词：模型看到的不是字，是一串整数（`step01_tokens.py`）
- [x] 第 2 步 最笨的语言模型：数一数每个字后面最常跟哪个字，让它写一段话（`step02_bigram.py`）
- [x] 第 3 步 让神经网络来学：同样的任务用训练来做，看 loss 一点点下降（`step03_neural.py`）
- [x] 第 4 步 加上 attention：让模型能看前文，对比生成效果（`step04_attention.py`）
- [x] 第 5 步 完整的小 GPT：用一本中文小说训练，看它从乱码变成像样的句子（`step05_gpt.py`）
- [x] 第 6 步 从续写到对话：用 SFT 把它变成会回答问题的助手（`step06_sft.py`）
- [x] 第 7 步 对齐：用 DPO 让它更偏向好回答（`step07_dpo.py`）
- [x] 第 7 步加餐 手写 vs 框架：用 transformers、TRL、PEFT（LoRA）把第 5～7 步再做一遍，比效果、速度和代码量（`step07b_frameworks.py`）

## 摸一摸真模型（W3–W4）

- [x] 第 8 步 在 Mac 上跑 Qwen3.5：temperature 和 top-p 怎么改变回答（`step08_qwen.py`）
- [x] 第 9 步 速度：KV cache 开和关差多少，长对话为什么越来越慢（`step09_speed.py`）
- [x] 第 10 步 推理模型：为什么想一想有用（小模型猜球）、怎么用强化学习练出来、Qwen 开和关思考差多少（`step10_think_small.py`、`step10_think_qwen.py`）
- [x] 第 11 步 幻觉：它会在哪里编造、怎么发现、怎么减少（`step11_hallucination.py`）
- [x] 第 12 步 LoRA 微调：在 Mac 上教真模型一个新本事（`step12_lora.py`，教它按「结论 / 三条要点 / 提醒」回答；实验台「⑮ LoRA 微调」能看训练全过程并现场对比）
- [ ] 第 13 步 成本：一次对话和一次 agent 任务各要多少 token
- [ ] 第 14 步 安全：提示注入是怎么回事

## 做 AI 应用（W5–W7）

- [ ] 第 15 步 提示词：同一个任务 3 版提示对比
- [ ] 第 16 步 RAG：做一个「问我自己仓库」的问答
- [ ] 第 17 步 工具调用：让模型会用计算器、读文件
- [ ] 第 18 步 Agent：让它多步完成一个真实任务
- [ ] 第 19 步 评测：怎么证明它变好了
