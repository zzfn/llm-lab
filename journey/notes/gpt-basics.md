# GPT 基础：讲解笔记

和 Claude 一问一答学的内容，每题留一段能复述的总结。还没掌握的记在 `journey/interview.md`。

## 1. 一个 token 从输入到输出经过了什么

> 先把文本切成 token id，再查表变成向量，然后经过 N 层 Transformer block：attention 负责让 token 之间交换信息，MLP 负责单独加工每个 token，残差连接把两者串起来。最后投影回词表得到 logits，用 softmax 变成概率，再采样出下一个词。

形状：(B,T) → embedding (B,T,d) → N 个 block，形状不变 → 输出头 (B,T,V) → 只取最后一个位置采样。
每层：`x = x + Attn(Norm(x))`，`x = x + MLP(Norm(x))`。

## 2. 训练能并行，推理为什么只能逐词生成

> 训练时完整的目标序列已经知道，因果 mask 保证每个位置只看得到前面的词，所以一次前向等价于把每个前缀分别算一遍，所有位置可以并行算 loss，这种做法叫 teacher forcing。推理时第 t+1 个词依赖第 t 个词的采样结果，只能逐个生成，也就是自回归；KV cache 用来减少这个过程里的重复计算。

追问：teacher forcing 的问题是暴露偏差，训练只见过正确的前文，推理时见到的是自己可能出错的输出。MOPD 这类在线蒸馏让模型在自己的输出上学习，用来缓解它。

## 3. Attention 在算什么，Q、K、V 是什么

> Attention 让每个位置按相关性从其它位置取信息：用 Q 和所有 K 做点积得到相关性分数，除以 √d_k 防止分数过大导致 softmax 饱和，加因果 mask，softmax 归一化成权重，再对 V 加权求和。多头是用多组投影并行捕捉不同类型的关系，最后拼接再投影。

公式：`Attention(Q,K,V) = softmax(QKᵀ / √d_k + M) V`，M 是因果 mask（看不到的位置填 −∞）。

- Q：我在找什么；K：我能提供什么的标签；V：真正被取走的内容。三者都是同一个 x 乘不同的可学习矩阵得到的。
- 除以 √d_k：q 和 k 每一维均值 0、方差 1 时，点积的方差是 d_k。d_k = 64 时分数的标准差约 8，softmax 会接近 one-hot，梯度几乎为 0。除以 √d_k 把方差拉回 1。
- 复杂度：分数矩阵是 T×T，计算 O(T²·d)，显存 O(T²)，所以长上下文贵；FlashAttention、滑动窗口都是在解决它。
- `src/model.py:344` 的 `F.scaled_dot_product_attention` 把这几步封装成了一个函数，所以代码里看不到 softmax 和 √d_k。
