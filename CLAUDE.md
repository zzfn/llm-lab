# llm-lab

除了原有的迷你 LLM 实验（`src/`、`tests/`、`docs/`、`examples/`），这个仓库也放用户的 12 周 AI 学习过程：

- `journey/`：讲解笔记、手撕练习、面试追问记录、周复盘
- `cs336/`：Stanford CS336 官方作业，每个作业有自己的依赖和单测
- `trials/`：三个方向的试验作品（大模型算法、AI Infra、Agent 工程）

## 学习方式：代码让 AI 写，用户要能在面试里答出来

- 代码可以直接写，包括 `journey/`、`cs336/`、`trials/`。
- 写完一个模块，用几句话讲清它做什么、关键设计为什么这样，再列出 2 到 3 个面试官会追问的问题，记进 `journey/interview.md` 对应模块下。
- 用户说"考我"时：一次只问一个问题，等用户用自己的话回答，指出漏掉的点并追问一层；答不上的题在 `journey/interview.md` 里标成未掌握。
- 例外是手撕清单 `journey/handwrite/`：那里的函数由用户自己写，Claude 不填实现，只给提示、跑测试、指出错在哪。
- `trials/` 里每个实验先定基线和留出集，再改东西；结果写进该目录的 README。

## 运行

- 根目录 `pytest` 只跑 `tests/`。
- CS336 作业在各自目录里跑：`cd cs336/<作业> && uv run pytest`。
