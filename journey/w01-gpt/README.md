# W1：在真实文本上训练一个最小 GPT

让 AI 写一个约 200 行的字符级 GPT（参考 Karpathy《Let's build GPT》https://www.youtube.com/watch?v=kCc8FmEb1nY ），用 tiny shakespeare 或一份中文小说训练。语料放 `data/`，已被 git 忽略。

和 llm-lab 的区别：llm-lab 的预训练语料是模板生成的，这里用真实文本，能看到训练集和验证集 loss 拉开、过拟合、生成结果从乱码变成词。

完成标准：

- [ ] 训练到验证集 loss 收敛，画出训练和验证两条曲线
- [ ] 逐段讲给 Claude 听，扛住追问；答不上的记进 `journey/interview.md`
- [ ] 手撕清单前 4 题能不看资料写出来（见 `journey/handwrite/`）
