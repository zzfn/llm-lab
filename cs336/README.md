# Stanford CS336 作业

课程主页：https://cs336.stanford.edu/

官方仓库自带依赖和单测。拷进来时去掉它的 `.git`，作为本仓库的普通目录：

```bash
git clone --depth 1 https://github.com/stanford-cs336/assignment1-basics cs336/a1-basics && rm -rf cs336/a1-basics/.git
cd cs336/a1-basics && uv run pytest
```

| 计划周 | 作业 | 目录 |
|---|---|---|
| W2 | 作业 1：BPE、Transformer、AdamW、训练循环 | `a1-basics/` |
| W3–W5 | 作业 5：SFT 与 GRPO（参考实验设计） | `a5-alignment/` |
| W7 | 作业 2：Triton FlashAttention（系统） | `a2-systems/` |

注意：llm-lab 是公开仓库，作业答案推上去就公开了。
