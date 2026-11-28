---
title: 矩阵低秩分解：从矩阵乘法到深度学习核心应用
date: 2026-11-27
tags: [线性代数, 低秩分解, SVD, LoRA, MLA, GaLore, 深度学习]
summary: 从矩阵乘法的四种理解视角出发，循序渐进推导列空间、矩阵的秩、特征分解、奇异值分解（SVD）与 Eckart-Young-Mirsky 最优低秩近似定理，进一步系统解析低秩分解在推荐系统、数值加速以及深度学习核心场景（模型压缩、激活感知 SVD、LoRA 微调、DeepSeek MLA 矩阵吸收、GaLore 优化器等）中的数学原理与手算推演。
---

# 矩阵低秩分解：从矩阵乘法到深度学习核心应用

在大语言模型里，一个普通的线性层权重矩阵 $W \in \mathbb{R}^{4096 \times 4096}$ 包含约 $1677$ 万个浮点数。可是在工程实践中，我们经常能看到看似违背直觉的现象：

- 微调大模型时，**LoRA** 冻结原权重，只在旁边挂两个极瘦小的矩阵 $B \in \mathbb{R}^{4096 \times 16}$ 和 $A \in \mathbb{R}^{16 \times 4096}$——参数量骤降到原来的 **$0.78\%$**，下游任务效果却几乎追平全量微调；
- 推理长上下文时，**DeepSeek MLA** 把原本巨大的多头键值缓存（KV Cache）压进一个很窄的潜在向量里，缓存显存砍掉九成以上，算力反而还能借助矩阵结合律保持高效；
- 压缩模型或省训练显存时，**SVD-LLM** 和 **GaLore** 分别对权重与梯度做低秩投影，用极少的自由度留住了模型绝大部分能力。

这些方法背后站着同一个线性代数核心思想：**高维矩阵中的数字往往高度冗余，真正独立且重要的“有效方向”远少于它的行数和列数。** 把一个大矩阵拆成两个（或多个）“又瘦又长”的小矩阵相乘，就是**矩阵低秩分解（Low-Rank Matrix Decomposition）**。

这篇文章不跳步，从最基础的矩阵乘法讲起：先重建理解矩阵的几何与代数直觉，再一步步走到秩、范数、特征分解、奇异值分解（SVD）和最优近似定理，最后把这套数学工具完整落到深度学习与大模型的核心应用上。

## 阅读路线图

```mermaid
flowchart TD
    A["重新认识矩阵乘法：列组合与外积视角"] --> B["线性无关、基与矩阵的秩：为什么大矩阵有冗余"]
    B --> C["精确分解与低秩近似：CR 分解与计算账本"]
    C --> D["核心支柱：矩阵范数、谱定理与奇异值分解 SVD"]
    D --> E["Eckart-Young-Mirsky 定理：截断 SVD 的全局最优性"]
    E --> F["辅助工具铺垫：QR 分解与 Cholesky 分解"]
    F --> G["低秩分解家族拓展：ALS、NMF、随机化 SVD 与 CUR"]
    G --> H["深度学习核心应用：压缩、LoRA、MLA、GaLore 与通信"]
```

---

## 符号约定

先把全文统一使用的记号列在这里，方便随时对照：

| 符号 | 含义 |
| --- | --- |
| $\mathbf{x}, \mathbf{u}, \mathbf{v}$ | 列向量（粗体小写），如 $\mathbf{x} \in \mathbb{R}^n$ |
| $A, B, W$ | 矩阵（大写），$A \in \mathbb{R}^{m \times n}$ 表示 $m$ 行 $n$ 列的实矩阵 |
| $A_{ij}$ | 矩阵 $A$ 第 $i$ 行第 $j$ 列的元素 |
| $\mathbf{a}_j$ 或 $A_{:,j}$ | 矩阵 $A$ 的第 $j$ 列（列向量） |
| $A^\top$ | 矩阵 $A$ 的转置，满足 $(A^\top)_{ij} = A_{ji}$ |
| $\mathbf{u}\mathbf{v}^\top$ | 列向量 $\mathbf{u} \in \mathbb{R}^m$ 与行向量 $\mathbf{v}^\top \in \mathbb{R}^{1 \times n}$ 的外积（$m \times n$ 矩阵） |
| $\mathcal{C}(A),\; \ker(A)$ | 矩阵 $A$ 的列空间（Column Space）与零空间（Null Space） |
| $\operatorname{rank}(A)$ | 矩阵 $A$ 的秩 |
| $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ | 矩阵按降序排列的非零奇异值 |
| $\lVert A \rVert_F,\; \lVert A \rVert_2$ | 矩阵的 Frobenius 范数与谱范数（算子 2-范数） |

---

## 重新认识矩阵乘法：理解低秩分解的钥匙

很多人初学线性代数时，对矩阵乘法的印象只停留在“前一个矩阵的行乘以后一个矩阵的列”。这个计算法则当然没错，但如果我们只盯着单个元素的计算，就很难一眼看穿“一个大矩阵为什么能拆成两个小矩阵”。

要真正看懂低秩分解，我们需要把矩阵乘法升级为**结构化视角**。

### 矩阵乘向量 $A\mathbf{x}$ 的两种视角

设矩阵 $A \in \mathbb{R}^{m \times n}$，列向量 $\mathbf{x} = (x_1, x_2, \dots, x_n)^\top \in \mathbb{R}^n$。把 $A$ 按列写成 $A = [\mathbf{a}_1, \mathbf{a}_2, \dots, \mathbf{a}_n]$（每列都是 $m$ 维向量），则乘积 $\mathbf{y} = A\mathbf{x} \in \mathbb{R}^m$ 可以从两个角度看：

1. **逐行内积视角（算数值用）**：输出的第 $i$ 个分量 $y_i$，等于 $A$ 的第 $i$ 行与向量 $\mathbf{x}$ 的点积：
   $$
   y_i = \sum_{j=1}^{n} A_{ij} x_j.
   $$
2. **列向量线性组合视角（做理解用，极其关键！）**：把 $\mathbf{x}$ 的每个分量当成权重，去加权叠加 $A$ 的各个列向量：
   $$
   A\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + \dots + x_n \mathbf{a}_n.
   $$

看一个具体例子：

$$
\begin{pmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{pmatrix}
\begin{pmatrix} 2 \\ -1 \end{pmatrix}
= 2 \begin{pmatrix} 1 \\ 3 \\ 5 \end{pmatrix}
+ (-1) \begin{pmatrix} 2 \\ 4 \\ 6 \end{pmatrix}
= \begin{pmatrix} 0 \\ 2 \\ 4 \end{pmatrix}.
$$

这个视角立刻带来一个深刻的几何结论：**无论输入向量 $\mathbf{x}$ 怎么变，输出 $A\mathbf{x}$ 永远逃不出 $A$ 的所有列向量能“拼出来”的范围。** 这个所有可能输出构成的集合，就是 $A$ 的**列空间（Column Space）**：

$$
\mathcal{C}(A) = \bigl\{ A\mathbf{x} \mid \mathbf{x} \in \mathbb{R}^n \bigr\} = \operatorname{span}\{\mathbf{a}_1, \mathbf{a}_2, \dots, \mathbf{a}_n\} \subseteq \mathbb{R}^m.
$$

如果把矩阵 $A$ 看成一台线性变换机器：它吃进一个 $n$ 维空间的向量 $\mathbf{x}$，吐出一个 $m$ 维空间的向量 $\mathbf{y}$，而列空间 $\mathcal{C}(A)$ 就是这台机器**全部可能输出的值域**。

### 矩阵乘矩阵 $AB$ 的四种视角

现在看两个矩阵相乘：设 $A \in \mathbb{R}^{m \times r}$，$B \in \mathbb{R}^{r \times n}$，乘积 $C = AB \in \mathbb{R}^{m \times n}$。经典教材（如 Gilbert Strang《线性代数导论》）总结了理解 $AB$ 的四种等价方式：

1. **元素（行 $\times$ 列内积）视角**：
   $$
   C_{ij} = \sum_{k=1}^{r} A_{ik} B_{kj}.
   $$
   这是最常见的逐元素计算法则，共做 $mn$ 次长度为 $r$ 的点积，总乘加次数约 $mnr$。

2. **列视角**：把 $B$ 按列拆成 $[\mathbf{b}_1, \dots, \mathbf{b}_n]$，则 $AB = [A\mathbf{b}_1, \dots, A\mathbf{b}_n]$。
   - **含义**：$C$ 的**每一列**都是 $A$ 的所有列的线性组合，组合系数来自 $B$ 对应的那一列。
   - **推论**：$C = AB$ 的列空间必然被包含在 $A$ 的列空间内，即 $\mathcal{C}(AB) \subseteq \mathcal{C}(A)$。

3. **行视角**：把 $A$ 按行拆成 $\mathbf{a}_1^\top, \dots, \mathbf{a}_m^\top$，则 $C$ 的第 $i$ 行是 $\mathbf{a}_i^\top B$。
   - **含义**：$C$ 的**每一行**都是 $B$ 的所有行的线性组合，组合系数来自 $A$ 对应的那一行。
   - **推论**：$C = AB$ 的行空间必然被包含在 $B$ 的行空间内。

4. **列 $\times$ 行（外积之和）视角——低秩分解的灵魂！**
   把 $A \in \mathbb{R}^{m \times r}$ 按**列**拆成 $r$ 个列向量 $\mathbf{u}_1, \dots, \mathbf{u}_r \in \mathbb{R}^m$，把 $B \in \mathbb{R}^{r \times n}$ 按**行**拆成 $r$ 个行向量 $\mathbf{v}_1^\top, \dots, \mathbf{v}_r^\top \in \mathbb{R}^{1 \times n}$：
   $$
   A = \begin{bmatrix} \mid & & \mid \\ \mathbf{u}_1 & \cdots & \mathbf{u}_r \\ \mid & & \mid \end{bmatrix},
   \qquad
   B = \begin{bmatrix} \text{---} & \mathbf{v}_1^\top & \text{---} \\ & \vdots & \\ \text{---} & \mathbf{v}_r^\top & \text{---} \end{bmatrix}.
   $$
   那么乘积 $AB$ 恰好等于 **$r$ 个外积矩阵之和**：
   $$
   \boxed{AB = \sum_{k=1}^{r} \mathbf{u}_k \mathbf{v}_k^\top}
   $$

让我们专门停下来欣赏一下这个**外积（Outer Product）** $\mathbf{u}\mathbf{v}^\top$。

### 什么是外积？最简单的“秩-1 积木”

对比一下两种向量乘法（设 $\mathbf{u} \in \mathbb{R}^m,\; \mathbf{v} \in \mathbb{R}^n$）：

- **内积（Inner Product，要求 $m=n$）**：$\mathbf{u}^\top \mathbf{v} = \sum_{i=1}^n u_i v_i$，行向量乘列向量，结果是**一个标量**；
- **外积（Outer Product，任意 $m, n$）**：$\mathbf{u}\mathbf{v}^\top$，列向量（$m \times 1$）乘行向量（$1 \times n$），结果是**一个 $m \times n$ 矩阵**，其 $(i, j)$ 元素就是 $u_i v_j$：

$$
\mathbf{u}\mathbf{v}^\top =
\begin{pmatrix} u_1 \\ u_2 \\ \vdots \\ u_m \end{pmatrix}
\begin{pmatrix} v_1 & v_2 & \cdots & v_n \end{pmatrix}
=
\begin{pmatrix}
u_1 v_1 & u_1 v_2 & \cdots & u_1 v_n \\
u_2 v_1 & u_2 v_2 & \cdots & u_2 v_n \\
\vdots & \vdots & \ddots & \vdots \\
u_m v_1 & u_m v_2 & \cdots & u_m v_n
\end{pmatrix}.
$$

看一个具体的 $3 \times 3$ 外积例子：取 $\mathbf{u} = (1, 2, 3)^\top$，$\mathbf{v} = (2, -1, 4)^\top$，

$$
\mathbf{u}\mathbf{v}^\top =
\begin{pmatrix} 1 \\ 2 \\ 3 \end{pmatrix}
\begin{pmatrix} 2 & -1 & 4 \end{pmatrix}
=
\begin{pmatrix}
2 & -1 & 4 \\
4 & -2 & 8 \\
6 & -3 & 12
\end{pmatrix}.
$$

仔细观察这个 $3 \times 3$ 矩阵：
- 它的三列分别是 $2\mathbf{u}$、$-1\mathbf{u}$、$4\mathbf{u}$——**所有列都在同一条直线 $\operatorname{span}\{\mathbf{u}\}$ 上**；
- 它的三行分别是 $1\mathbf{v}^\top$、$2\mathbf{v}^\top$、$3\mathbf{v}^\top$——**所有行也全成比例**；
- 表面上它占了 $3 \times 3 = 9$ 个数字，但如果换成一个 $1000 \times 1000$ 的外积矩阵，表面上有 $100$ 万个数字，背后真正的独立信息其实只有 $\mathbf{u}$ 和 $\mathbf{v}$ 这 $2000$ 个数字！

这种由单个非零列向量和单个非零行向量相乘拼出的矩阵，就叫**秩-1 矩阵（Rank-1 Matrix）**。而前面公式 $AB = \sum_{k=1}^r \mathbf{u}_k \mathbf{v}_k^\top$ 告诉我们一件极其美妙的事：

> **把一个矩阵分解成 $A \in \mathbb{R}^{m \times r}$ 和 $B \in \mathbb{R}^{r \times n}$ 的乘积，本质上就是把它拆成 $r$ 块最简单的“秩-1 积木”叠加在一起。**

---

## 线性无关、基与矩阵的秩

有了外积和列空间的铺垫，我们就可以严格定义“冗余有多少”和“信息量有多大”了。

### 线性相关、基与空间维数

给出一组向量 $\mathbf{v}_1, \mathbf{v}_2, \dots, \mathbf{v}_k \in \mathbb{R}^m$：

- 如果其中至少有一个向量可以写成其他向量的线性组合（等价地，存在不全为零的系数 $c_1, \dots, c_k$ 使得 $c_1\mathbf{v}_1 + \dots + c_k\mathbf{v}_k = \mathbf{0}$），就称它们**线性相关（Linearly Dependent）**。这意味着这组向量里存在**冗余**：删掉那个能被别人拼出来的向量，剩下向量能张成的空间一点也不会缩小。
- 如果只有全零系数 $c_1 = \dots = c_k = 0$ 才能让线性组合等于 $\mathbf{0}$，就称它们**线性无关（Linearly Independent）**，没有任何多余的向量。

对于一个子空间 $V \subseteq \mathbb{R}^m$，如果一组向量既**线性无关**，又能**张成整个 $V$**，这组向量就叫 $V$ 的一组**基（Basis）**。一个子空间可以有无穷多组不同的基，但**所有基所含向量的个数完全相同**，这个不变的个数就叫子空间的**维数（Dimension）**，记作 $\dim(V)$。

### 矩阵的秩（Rank）及其关键性质

一个矩阵 $A \in \mathbb{R}^{m \times n}$ 的**秩**，定义为它列空间的维数：

$$
\operatorname{rank}(A) = \dim\bigl(\mathcal{C}(A)\bigr).
$$

线性代数有一个非常优美的基本定理：**矩阵的列秩永远等于行秩**，即线性无关列的最大个数，恰好等于线性无关行的最大个数。

从直觉上理解，**$\operatorname{rank}(A)$ 衡量的是矩阵 $A$ 包含的“真正独立信息维度”**，也是线性变换 $\mathbf{x} \mapsto A\mathbf{x}$ 输出空间的真实维数：
- 若 $A \in \mathbb{R}^{3 \times 3}$ 且 $\operatorname{rank}(A) = 3$，它把三维空间映射回整个三维空间（没有维度坍缩）；
- 若 $\operatorname{rank}(A) = 2$，它把整个三维空间“拍扁”成了一个二维平面；
- 若 $\operatorname{rank}(A) = 1$，它把整个三维空间全部压到了一条一维直线上。

下面三条关于秩的基本性质，是推导整个低秩分解理论的基石：

1. **秩的自然范围**：
   $$
   0 \le \operatorname{rank}(A) \le \min(m, n).
   $$
   当 $\operatorname{rank}(A) = \min(m, n)$ 时称为**满秩（Full Rank）**；当 $\operatorname{rank}(A) \ll \min(m, n)$ 时，就称 $A$ 是**低秩矩阵（Low-Rank Matrix）**。

2. **矩阵乘积的秩上界（瓶颈定理）**：
   $$
   \operatorname{rank}(AB) \le \min\bigl(\operatorname{rank}(A),\; \operatorname{rank}(B)\bigr).
   $$
   - **为什么成立？** 回想前文矩阵乘法的列视角：$\mathcal{C}(AB) \subseteq \mathcal{C}(A)$，所以 $\operatorname{rank}(AB) \le \operatorname{rank}(A)$；再由行视角，$AB$ 的行空间包含在 $B$ 的行空间里，所以 $\operatorname{rank}(AB) \le \operatorname{rank}(B)$。
   - **核心启示**：只要把两个中间维度为 $r$ 的矩阵 $U \in \mathbb{R}^{m \times r}$ 与 $V^\top \in \mathbb{R}^{r \times n}$ 相乘，无论里面的数字多复杂，乘积 $UV^\top$ 的秩**绝对不可能超过 $r$**！这相当于给信息流强行加了一道宽度为 $r$ 的“瓶颈（Bottleneck）”。

3. **矩阵和的秩上界（次可加性）**：
   $$
   \operatorname{rank}(A + B) \le \operatorname{rank}(A) + \operatorname{rank}(B).
   $$
   因为 $A+B$ 的每一列都是 $A$ 的一列加上 $B$ 的一列，落在 $\mathcal{C}(A) + \mathcal{C}(B)$ 中，维数不超过两者之和。这条性质立即说明：$r$ 个秩-1 矩阵之和，秩至多为 $r$。

4. **秩-零化度定理（Rank-Nullity Theorem）**：
   对于任意 $A \in \mathbb{R}^{m \times n}$，其零空间 $\ker(A) = \{\mathbf{x} \in \mathbb{R}^n \mid A\mathbf{x} = \mathbf{0}\}$ 的维数满足：
   $$
   \operatorname{rank}(A) + \dim\bigl(\ker(A)\bigr) = n.
   $$
   通俗讲：输入空间有 $n$ 个自由度，经过矩阵 $A$ 后，有 $\operatorname{rank}(A)$ 个维度保留成了有效输出，剩下的 $n - \operatorname{rank}(A)$ 个维度被彻底“压扁成了零”。后面证明最优低秩近似定理时，这条公式会发挥一锤定音的作用。

---

## 精确低秩分解与低秩近似：CR 分解与计算账本

### 精确低秩分解（秩分解与 CR 分解）

反过来问一个问题：如果已知矩阵 $A \in \mathbb{R}^{m \times n}$ 满足 $\operatorname{rank}(A) = r$，它一定能拆成一个 $m \times r$ 矩阵和一个 $r \times n$ 矩阵的乘积吗？

**答案是肯定的，而且构造方法极其直观——这就是 CR 分解（Column-Row Decomposition）。**

具体步骤只有两步：
1. 从左到右扫描 $A$ 的列，挑出 $r$ 个线性无关的主列，把它们拼成矩阵 $C \in \mathbb{R}^{m \times r}$。这 $r$ 列构成 $\mathcal{C}(A)$ 的一组基。
2. 因为 $A$ 的**每一列**都在列空间 $\mathcal{C}(A)$ 里，所以每一列都可以唯一地写成 $C$ 的这 $r$ 列的线性组合。把第 $j$ 列的组合系数放进矩阵 $R \in \mathbb{R}^{r \times n}$ 的第 $j$ 列，于是根据前文矩阵乘法的列视角，精确成立：
   $$
   A = C R.
   $$

**手算示例（$3 \times 4$ 矩阵，秩为 $2$）**：

看下面这个矩阵 $A \in \mathbb{R}^{3 \times 4}$：

$$
A = \begin{pmatrix}
1 & 2 & 4 & 3 \\
2 & 1 & 5 & 0 \\
3 & 3 & 9 & 3
\end{pmatrix}.
$$

逐列检查线性无关性：
- 第 1 列 $\mathbf{a}_1 = (1, 2, 3)^\top \ne \mathbf{0}$，保留；
- 第 2 列 $\mathbf{a}_2 = (2, 1, 3)^\top$ 不是 $\mathbf{a}_1$ 的倍数，保留；
- 第 3 列 $\mathbf{a}_3 = (4, 5, 9)^\top = 2\mathbf{a}_1 + 1\mathbf{a}_2$，是前两列的组合！
- 第 4 列 $\mathbf{a}_4 = (3, 0, 3)^\top = (-1)\mathbf{a}_1 + 2\mathbf{a}_2$，也是前两列的组合！

因此 $\operatorname{rank}(A) = 2$。取出前两列构成 $C$，把四列各自的组合系数按列排进 $R$，立得精确低秩分解：

$$
A =
\underbrace{\begin{pmatrix} 1 & 2 \\ 2 & 1 \\ 3 & 3 \end{pmatrix}}_{C \in \mathbb{R}^{3 \times 2}}
\underbrace{\begin{pmatrix} 1 & 0 & 2 & -1 \\ 0 & 1 & 1 & 2 \end{pmatrix}}_{R \in \mathbb{R}^{2 \times 4}}.
$$

把它按外积展开，就是两块秩-1 积木之和：

$$
A =
\begin{pmatrix} 1 \\ 2 \\ 3 \end{pmatrix}
\begin{pmatrix} 1 & 0 & 2 & -1 \end{pmatrix}
+
\begin{pmatrix} 2 \\ 1 \\ 3 \end{pmatrix}
\begin{pmatrix} 0 & 1 & 1 & 2 \end{pmatrix}.
$$

> **注意：低秩分解并不唯一。** 若 $P \in \mathbb{R}^{r \times r}$ 是任意可逆矩阵，则 $A = (CP)(P^{-1}R)$ 同样是精确的秩-$r$ 分解。正是因为有这种自由度，我们后面才可以额外要求分解因子满足**正交性（SVD）** 或**非负性（NMF）** 等优良性质。

### 从精确分解到低秩近似（Low-Rank Approximation）

在真实世界中（一张自然图像、用户对电影的打分、大模型训练完的权重矩阵），由于采集噪声和海量细微特征的存在，矩阵在严格数学意义下几乎总是**满秩**的。

但当我们把它的“各个独立方向上的能量”从大到小排开，常常会看到一种极其陡峭的衰减：前几个或前几十个方向贡献了 $90\% \sim 99\%$ 的主要结构，剩下的几千个方向只是细小的扰动或噪声。

于是，工程里最常解的问题不再是精确相等 $A = UV^\top$，而是**最优低秩近似问题**：给定矩阵 $A \in \mathbb{R}^{m \times n}$ 和目标秩 $k \ll \min(m, n)$，寻找秩不超过 $k$ 的矩阵 $\hat{A} = U V^\top$（$U \in \mathbb{R}^{m \times k},\; V \in \mathbb{R}^{n \times k}$），使得近似误差最小：

$$
\min_{\operatorname{rank}(\hat{A}) \le k} \| A - \hat{A} \|.
$$

### 算一笔工程账：低秩分解为什么省显存又省算力？

假设我们把 $W \in \mathbb{R}^{m \times n}$ 近似分解为 $W \approx U V^\top$，其中 $U \in \mathbb{R}^{m \times r}$，$V^\top \in \mathbb{R}^{r \times n}$。

1. **存储 / 参数量压缩**：
   - 原矩阵需要存储 $mn$ 个数；
   - 低秩因子只需要存储 $mr + rn = r(m + n)$ 个数；
   - 压缩比（越小越省）为：
     $$
     \rho = \frac{r(m + n)}{mn} = r \left(\frac{1}{m} + \frac{1}{n}\right).
     $$
   只要满足 $r < \frac{mn}{m+n}$（对 $n \times n$ 方阵即 $r < n/2$），就能严格省下存储。

2. **计算量加速——千万别忘了矩阵乘法结合律！**
   在神经网络前向传播中，我们需要计算 $\mathbf{y} = W\mathbf{x} \approx (U V^\top)\mathbf{x}$。这里有两种算法，速度天差地别：
   - **错误做法**：先算 $U V^\top$ 拼回 $m \times n$ 大矩阵，再乘 $\mathbf{x}$ —— 计算量是 $O(mnr + mn)$，比原来还慢！
   - **正确做法（结合律）**：先做降维投影 $\mathbf{z} = V^\top \mathbf{x} \in \mathbb{R}^r$，再做升维投影 $\mathbf{y} = U\mathbf{z} \in \mathbb{R}^m$：
     $$
     U(V^\top \mathbf{x}) \implies \text{乘加次数} = rn + mr = r(m + n).
     $$

拿大模型里最典型的 $4096 \times 4096$ 线性层算一笔直观的账（以 FP16 计，每个参数占 2 字节）：

| 目标秩 $r$ | 原始参数量 | 低秩参数量 $r(m+n)$ | 参数/算力占比 | 显存占用（FP16） |
| ---: | ---: | ---: | ---: | ---: |
| 原始满秩 | $16{,}777{,}216$ | — | $100.00\%$ | $32.00\text{ MB}$ |
| $r = 256$ | $16{,}777{,}216$ | $2{,}097{,}152$ | $12.50\%$ | $4.00\text{ MB}$ |
| $r = 64$ | $16{,}777{,}216$ | $524{,}288$ | $3.13\%$ | $1.00\text{ MB}$ |
| $r = 16$ | $16{,}777{,}216$ | $131{,}072$ | $0.78\%$ | $0.25\text{ MB}$ |
| $r = 8$ | $16{,}777{,}216$ | $65{,}536$ | $0.39\%$ | $0.125\text{ MB}$ |

一眼就能看出为什么低秩结构在大模型时代如此迷人：只要把 $r$ 压到 $16$，参数量和理论 FLOPs 直接缩水到不到百分之一。

剩下的核心数学问题是：**给定一个矩阵 $A$ 和预算秩 $k$，怎样才能找到误差最小的那个 $U$ 和 $V$？** 这就引出了线性代数的皇冠——奇异值分解（SVD）。

---

## 数学核心支柱：范数、特征分解与奇异值分解（SVD）

### 如何衡量两个矩阵的差距？两种核心范数

要说清楚“误差最小”，必须先给误差矩阵 $E = A - \hat{A} \in \mathbb{R}^{m \times n}$ 定义一把尺子（矩阵范数）。最常用的尺子有两把：

1. **Frobenius 范数（逐元素整体能量）**：把矩阵所有元素拉直成一条长向量，求它的欧氏长度：
   $$
   \|E\|_F = \sqrt{\sum_{i=1}^{m}\sum_{j=1}^{n} E_{ij}^2} = \sqrt{\operatorname{tr}(E^\top E)}.
   $$
   其中 $\operatorname{tr}(\cdot)$ 是方阵的迹（主对角线元素之和）。最小化 $\|A - \hat{A}\|_F^2$ 就是最小化所有元素上的**均方误差（MSE）**。

2. **谱范数（Spectral Norm / 算子 2-范数，最坏情况放大倍数）**：
   $$
   \|E\|_2 = \max_{\|\mathbf{x}\|_2 = 1} \|E\mathbf{x}\|_2.
   $$
   它的含义非常直观：把所有长度为 $1$ 的输入向量 $\mathbf{x}$ 喂给误差矩阵 $E$，输出误差 $E\mathbf{x}$ 的**最大可能长度**。它控制的是最坏输入方向上的误差上界。

这两种范数有一个极其宝贵的共同性质——**正交不变性（Orthogonal Invariance）**：如果 $Q_1 \in \mathbb{R}^{m \times m}$ 和 $Q_2 \in \mathbb{R}^{n \times n}$ 都是**正交矩阵**（满足 $Q^\top Q = Q Q^\top = I$，几何上代表刚体旋转或镜像反射，不改变任何向量的长度和夹角），那么：

$$
\|Q_1 E Q_2\|_F = \|E\|_F, \qquad \|Q_1 E Q_2\|_2 = \|E\|_2.
$$

验证一行就能完成：对 Frobenius 范数，$\operatorname{tr}\bigl((Q_1 E Q_2)^\top (Q_1 E Q_2)\bigr) = \operatorname{tr}(Q_2^\top E^\top Q_1^\top Q_1 E Q_2) = \operatorname{tr}(Q_2^\top E^\top E Q_2) = \operatorname{tr}(E^\top E Q_2 Q_2^\top) = \operatorname{tr}(E^\top E)$；对谱范数，因为 $\|Q_1 \mathbf{y}\|_2 = \|\mathbf{y}\|_2$ 且 $Q_2$ 把单位球一一映回单位球，最大值完全不变。

### 铺垫：特征分解（EVD）与实对称矩阵的谱定理

在引入 SVD 之前，先快速回顾方阵的**特征值分解（Eigenvalue Decomposition, EVD）**。

对于方阵 $S \in \mathbb{R}^{n \times n}$，如果非零向量 $\mathbf{v}$ 经过 $S$ 变换后**方向不变（或在同一直线上反向），仅仅被伸缩了 $\lambda$ 倍**：

$$
S\mathbf{v} = \lambda \mathbf{v},
$$

就称 $\lambda$ 是特征值，$\mathbf{v}$ 是对应的特征向量。

一般方阵的特征向量可能不正交，甚至可能出现复数特征值或特征向量不够多（不可对角化）。但**实对称矩阵**（$S = S^\top$）却是线性代数世界里的完美公民——**谱定理（Spectral Theorem）** 保证了以下三条绝佳性质：
1. 所有特征值 $\lambda_1, \dots, \lambda_n$ 都是**实数**；
2. 属于不同特征值的特征向量彼此**正交**，且总能找到一组标准正交基 $\mathbf{q}_1, \dots, \mathbf{q}_n$ 作为特征向量；
3. 把它们排成正交矩阵 $Q = [\mathbf{q}_1, \dots, \mathbf{q}_n]$，有精确的谱分解：
   $$
   S = Q \Lambda Q^\top = \sum_{i=1}^{n} \lambda_i \mathbf{q}_i \mathbf{q}_i^\top, \qquad \Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_n).
   $$

此外，如果对任意 $\mathbf{x} \in \mathbb{R}^n$ 都有 $\mathbf{x}^\top S \mathbf{x} \ge 0$，称 $S$ 为**对称半正定矩阵（PSD）**，它的所有特征值必满足 $\lambda_i \ge 0$（因为 $\lambda_i = \mathbf{q}_i^\top S \mathbf{q}_i \ge 0$）。

### 奇异值分解（SVD）的严格推导

现在面对任意一个**长方形、不对称**的实矩阵 $A \in \mathbb{R}^{m \times n}$，直接套用方阵的特征分解（EVD）行不通，怎么办？

先把目标说清楚：把 $A$ 看作从输入空间 $\mathbb{R}^n$ 到输出空间 $\mathbb{R}^m$ 的线性变换，SVD 想寻找的是一组**输入空间的标准正交基** $\mathbf{v}_1, \dots, \mathbf{v}_n \in \mathbb{R}^n$ 和一组**输出空间的标准正交基** $\mathbf{u}_1, \dots, \mathbf{u}_m \in \mathbb{R}^m$，让 $A$ 的作用变得无比纯粹——输入沿着第 $i$ 个方向 $\mathbf{v}_i$ 进去，输出就精准地沿着第 $i$ 个方向 $\mathbf{u}_i$ 出来，只是长度拉伸了 $\sigma_i$ 倍（即 $A\mathbf{v}_i = \sigma_i \mathbf{u}_i$）。

要把“长方形的 $A$”变成能用谱定理的“实对称方阵”，线性代数里最经典的一步“借桥过河”恰好有**两条完全对称的路线**：
- **从输入侧出发**：构造方阵 $A^\top A \in \mathbb{R}^{n \times n}$，先求出右奇异向量 $\mathbf{v}_i$，再顺着 $A$ 推出左奇异向量 $\mathbf{u}_i$；
- **从输出侧出发**：构造方阵 $AA^\top \in \mathbb{R}^{m \times m}$，先求出左奇异向量 $\mathbf{u}_i$，再借着 $A^\top$ 拉回右奇异向量 $\mathbf{v}_i$。

这两座桥之所以都绝对可靠，是因为 **$A^\top A$ 和 $AA^\top$ 必然都是实对称半正定矩阵**——验证只需两行：
- **对称性**：$(A^\top A)^\top = A^\top (A^\top)^\top = A^\top A$，同理 $(AA^\top)^\top = AA^\top$；
- **半正定性**：对任意 $\mathbf{x} \in \mathbb{R}^n$ 和 $\mathbf{y} \in \mathbb{R}^m$，都有
  $$
  \mathbf{x}^\top (A^\top A)\mathbf{x} = (A\mathbf{x})^\top (A\mathbf{x}) = \|A\mathbf{x}\|_2^2 \ge 0,
  \qquad
  \mathbf{y}^\top (AA^\top)\mathbf{y} = (A^\top \mathbf{y})^\top (A^\top \mathbf{y}) = \|A^\top \mathbf{y}\|_2^2 \ge 0.
  $$

顺手还能从上面两个平方长度等式白捡一个很直观的推论：
- 若 $A^\top A\mathbf{x} = \mathbf{0}$，两边左乘 $\mathbf{x}^\top$ 就得到 $\|A\mathbf{x}\|_2^2 = 0$，于是必有 $A\mathbf{x} = \mathbf{0}$（反过来显然也成立），因此 $\ker(A^\top A) = \ker(A)$；
- 完全同理，$\ker(AA^\top) = \ker(A^\top)$。

套用前文的秩-零化度定理，以及“列秩等于行秩”（$\operatorname{rank}(A^\top) = \operatorname{rank}(A) = r$），立刻得到：

$$
\operatorname{rank}(A^\top A) = n - \dim\bigl(\ker(A)\bigr) = r,
\qquad
\operatorname{rank}(AA^\top) = m - \dim\bigl(\ker(A^\top)\bigr) = r.
$$

这意味着：尽管 $A^\top A$（$n \times n$）和 $AA^\top$（$m \times m$）尺寸不同，但它们**正特征值的个数（按重数计）一模一样，都恰好等于 $r = \operatorname{rank}(A)$**！下面我们把两条路线分别走一遍，再证明它们最终必然拼出同一组奇异值与配对方向。

#### 从 $A^\top A$ 出发：先求右奇异向量 $\mathbf{v}_i$

对对称半正定矩阵 $A^\top A \in \mathbb{R}^{n \times n}$ 应用谱定理，可以得到输入空间 $\mathbb{R}^n$ 的一组标准正交特征向量 $\mathbf{v}_1, \dots, \mathbf{v}_n$，并将特征值按从大到小排好：

$$
A^\top A \mathbf{v}_i = \lambda_i \mathbf{v}_i,
\qquad
\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_r > 0 = \lambda_{r+1} = \dots = \lambda_n.
$$

对于前 $r$ 个正特征值，定义**奇异值** $\sigma_i = \sqrt{\lambda_i} > 0$。现在把矩阵 $A$ 作用在这批输入方向 $\mathbf{v}_1, \dots, \mathbf{v}_r$ 上，算一算任意两个输出向量 $A\mathbf{v}_i$ 与 $A\mathbf{v}_j$ 的内积：

$$
(A\mathbf{v}_i)^\top (A\mathbf{v}_j)
= \mathbf{v}_i^\top (A^\top A \mathbf{v}_j)
= \lambda_j \mathbf{v}_i^\top \mathbf{v}_j
= \begin{cases}
\sigma_i^2, & i = j, \\
0, & i \ne j.
\end{cases}
$$

看清这里发生的奇迹了吗？**输入空间里那组两两正交的单位向量 $\mathbf{v}_1, \dots, \mathbf{v}_r$，经过 $A$ 变换后，在输出空间里竟然依然两两正交！** 只是每根轴的长度被拉伸成了 $\sigma_i$。

于是我们顺理成章地把它们除以各自的长度归一化，就得到了前 $r$ 个单位正交的**左奇异向量**：

$$
\mathbf{u}_i = \frac{1}{\sigma_i} A\mathbf{v}_i \in \mathbb{R}^m
\quad\Longleftrightarrow\quad
A\mathbf{v}_i = \sigma_i \mathbf{u}_i,
\qquad i = 1, \dots, r.
$$

至于后面的 $i = r+1, \dots, n$，由于 $\|A\mathbf{v}_i\|_2^2 = \lambda_i = 0$，它们全被 $A$ 压扁成了零向量 $A\mathbf{v}_i = \mathbf{0}$（它们恰好构成零空间 $\ker(A)$ 的标准正交基）。由此也能看出，$A$ 作用在输入基 $\mathbf{v}_1, \dots, \mathbf{v}_n$ 上的全部非零输出都落在 $\operatorname{span}\{\mathbf{u}_1, \dots, \mathbf{u}_r\}$ 中，所以 $\mathbf{u}_1, \dots, \mathbf{u}_r$ 正是列空间 $\mathcal{C}(A)$ 的一组标准正交基。

最后，如果 $r < m$，前 $r$ 个 $\mathbf{u}_i$ 还没填满整个输出空间 $\mathbb{R}^m$。我们只需从左零空间 $\ker(A^\top)$ 中任取一组标准正交基 $\mathbf{u}_{r+1}, \dots, \mathbf{u}_m$ 补进 $U$ 即可——因为对任意 $\mathbf{y} \in \ker(A^\top)$，都有

$$
\mathbf{y}^\top (A\mathbf{v}_i) = (A^\top \mathbf{y})^\top \mathbf{v}_i = \mathbf{0}^\top \mathbf{v}_i = 0,
$$

所以新补进来的基向量天然与前 $r$ 个 $\mathbf{u}_i$ 垂直。把它们排成正交矩阵 $U = [\mathbf{u}_1, \dots, \mathbf{u}_m] \in \mathbb{R}^{m \times m}$、$V = [\mathbf{v}_1, \dots, \mathbf{v}_n] \in \mathbb{R}^{n \times n}$，再令 $\Sigma \in \mathbb{R}^{m \times n}$ 的前 $r$ 个主对角元为 $\sigma_1, \dots, \sigma_r$、其余位置全填 $0$。把 $A\mathbf{v}_i = \sigma_i \mathbf{u}_i$（$i \le r$）与 $A\mathbf{v}_i = \mathbf{0}$（$i > r$）按列拼成矩阵等式，就是 $AV = U\Sigma$。由于 $V$ 正交（$V^{-1} = V^\top$），两边右乘 $V^\top$ 立即得到：

$$
AV = U\Sigma \quad\Longrightarrow\quad A = U\Sigma V^\top.
$$

#### 从 $AA^\top$ 出发：先求左奇异向量 $\mathbf{u}_i$

现在完全镜像地从**输出侧**反过来走一遍！这一条路线在矩阵“扁平”（行数 $m <$ 列数 $n$）时格外顺手，因为此时 $AA^\top$ 比 $A^\top A$ 小得多（后面的 $2 \times 3$ 手算例子正是走这条路）。

对对称半正定矩阵 $AA^\top \in \mathbb{R}^{m \times m}$ 应用谱定理，得到输出空间 $\mathbb{R}^m$ 的一组标准正交特征向量 $\mathbf{u}_1, \dots, \mathbf{u}_m$，将特征值从大到小排好：

$$
AA^\top \mathbf{u}_i = \mu_i \mathbf{u}_i,
\qquad
\mu_1 \ge \mu_2 \ge \dots \ge \mu_r > 0 = \mu_{r+1} = \dots = \mu_m.
$$

这一次，我们用转置矩阵 $A^\top$ 把输出侧的方向“拉回”输入空间！算一下 $A^\top \mathbf{u}_i$ 与 $A^\top \mathbf{u}_j$ 的内积：

$$
(A^\top \mathbf{u}_i)^\top (A^\top \mathbf{u}_j)
= \mathbf{u}_i^\top (AA^\top \mathbf{u}_j)
= \mu_j \mathbf{u}_i^\top \mathbf{u}_j
= \begin{cases}
\mu_i, & i = j, \\
0, & i \ne j.
\end{cases}
$$

完全对称的奇迹再次出现：**经过 $A^\top$ 拉回输入空间后，前 $r$ 个向量 $A^\top \mathbf{u}_1, \dots, A^\top \mathbf{u}_r$ 依然两两正交**，且长度恰好是 $\sqrt{\mu_i}$！于是令 $\sigma_i = \sqrt{\mu_i} > 0$，除以长度归一化，直接得到前 $r$ 个单位正交的**右奇异向量**：

$$
\mathbf{v}_i = \frac{1}{\sigma_i} A^\top \mathbf{u}_i \in \mathbb{R}^n
\quad\Longleftrightarrow\quad
A^\top \mathbf{u}_i = \sigma_i \mathbf{v}_i,
\qquad i = 1, \dots, r.
$$

对于 $i = r+1, \dots, m$，由于 $\|A^\top \mathbf{u}_i\|_2^2 = \mu_i = 0$，必有 $A^\top \mathbf{u}_i = \mathbf{0}$（它们恰好构成 $\ker(A^\top)$ 的标准正交基），而前 $r$ 个 $\mathbf{v}_i$ 则张成了 $A^\top$ 的列空间——也就是 $A$ 的**行空间**。

如果 $r < n$，只需从零空间 $\ker(A)$ 中任取一组标准正交基 $\mathbf{v}_{r+1}, \dots, \mathbf{v}_n$ 来补齐 $V = [\mathbf{v}_1, \dots, \mathbf{v}_n] \in \mathbb{R}^{n \times n}$。同样因为对任意 $\mathbf{x} \in \ker(A)$ 都有 $\mathbf{x}^\top (A^\top \mathbf{u}_i) = (A\mathbf{x})^\top \mathbf{u}_i = 0$，这组补基天然与前 $r$ 个 $\mathbf{v}_i$ 垂直。把 $A^\top \mathbf{u}_i = \sigma_i \mathbf{v}_i$（$i \le r$）与 $A^\top \mathbf{u}_i = \mathbf{0}$（$i > r$）按列合并，得到 $A^\top U = V \Sigma^\top$，右乘 $U^\top$ 再整体转置，竟然殊途同归地得到一模一样的分解式：

$$
A^\top U = V\Sigma^\top
\quad\Longrightarrow\quad A^\top = V\Sigma^\top U^\top
\quad\Longrightarrow\quad A = (V\Sigma^\top U^\top)^\top = U\Sigma V^\top.
$$

#### 为什么两条路线得到的是同一组奇异值与配对关系？

走完两条路线后，细心的读者自然会追问两个问题：第一条路线算出来的正特征值 $\lambda_i$，和第二条路线算出来的正特征值 $\mu_i$，**真的逐项相等吗**？两条路线找出来的 $(\mathbf{u}_i, \mathbf{v}_i)$，是同一组配对吗？

答案藏在**矩阵乘法结合律**里，两行代数变形就能把两边的桥梁彻底打通！

- **从输入侧走到输出侧**：假设 $\mathbf{v}$ 是 $A^\top A$ 对应某个正特征值 $\lambda > 0$ 的特征向量，即 $A^\top A \mathbf{v} = \lambda \mathbf{v}$。在等式两边同时**左乘 $A$**，用结合律换一下括号位置：
  $$
  A(A^\top A \mathbf{v}) = A(\lambda \mathbf{v})
  \quad\Longrightarrow\quad
  (AA^\top)(A\mathbf{v}) = \lambda (A\mathbf{v}).
  $$
  因为 $\|A\mathbf{v}\|_2^2 = \mathbf{v}^\top A^\top A \mathbf{v} = \lambda \|\mathbf{v}\|_2^2 > 0$，$A\mathbf{v}$ 绝不是零向量——这说明 **$A\mathbf{v}$ 自动就是 $AA^\top$ 对应同一个特征值 $\lambda$ 的特征向量！**

- **从输出侧走回输入侧**：完全对称，若 $\mathbf{u}$ 是 $AA^\top$ 对应 $\lambda > 0$ 的特征向量（$AA^\top \mathbf{u} = \lambda \mathbf{u}$），两边同时**左乘 $A^\top$**：
  $$
  A^\top(AA^\top \mathbf{u}) = A^\top(\lambda \mathbf{u})
  \quad\Longrightarrow\quad
  (A^\top A)(A^\top \mathbf{u}) = \lambda (A^\top \mathbf{u}).
  $$
  同理 $A^\top \mathbf{u}$ 必非零，**它自动就是 $A^\top A$ 对应同一个特征值 $\lambda$ 的特征向量！**

更美妙的是，把这两个穿梭映射各除以 $\sqrt{\lambda}$ 归一化——即 $\mathbf{v} \mapsto \frac{1}{\sqrt{\lambda}} A\mathbf{v}$ 与 $\mathbf{u} \mapsto \frac{1}{\sqrt{\lambda}} A^\top \mathbf{u}$——它们在两个特征空间 $E_V(\lambda) = \ker(A^\top A - \lambda I_n)$ 与 $E_U(\lambda) = \ker(AA^\top - \lambda I_m)$ 之间**严格互为逆映射**（来回走一趟正好回到原点）：

$$
\frac{1}{\sqrt{\lambda}} A^\top \!\left(\frac{1}{\sqrt{\lambda}} A\mathbf{v}\right) = \frac{A^\top A \mathbf{v}}{\lambda} = \mathbf{v},
\qquad
\frac{1}{\sqrt{\lambda}} A \!\left(\frac{1}{\sqrt{\lambda}} A^\top \mathbf{u}\right) = \frac{AA^\top \mathbf{u}}{\lambda} = \mathbf{u}.
$$

在两个子空间之间存在互逆线性映射，意味着它们的维数必然完全相等——而对实对称矩阵而言，特征空间维数就是该特征值的重数！因此把正特征值按降序排开，两条路线算出来的 $\lambda_i$ 与 $\mu_i$ **逐项相等**，奇异值 $\sigma_i = \sqrt{\lambda_i} = \sqrt{\mu_i}$ **全局唯一**，且每一对左右奇异向量严格满足双向耦合关系：

$$
\boxed{
A\mathbf{v}_i = \sigma_i \mathbf{u}_i,
\qquad
A^\top \mathbf{u}_i = \sigma_i \mathbf{v}_i
}
$$

**实战与手算时的两个核心提醒**：

1. **哪边矩阵小，就先算哪边**：两条路线在数学上完全等价。如果行数更少（$m < n$），先求小的 $m \times m$ 矩阵 $AA^\top$ 的特征向量 $\mathbf{u}_i$，再用 $\mathbf{v}_i = \frac{1}{\sigma_i} A^\top \mathbf{u}_i$ 一步算出右奇异向量；如果列数更少（$n < m$），就先求小的 $n \times n$ 矩阵 $A^\top A$ 的特征向量 $\mathbf{v}_i$，再用 $\mathbf{u}_i = \frac{1}{\sigma_i} A\mathbf{v}_i$ 算出左奇异向量。
2. **切忌分别独立求 $U$ 和 $V$ 再硬拼，必须“定一推一”**：一旦选定了某侧的单位特征向量，另一侧的配对向量就由上面框出的耦合公式**唯一锁死**，否则容易出现符号或基不匹配的问题：
   - **单重正特征值**：特征空间是一维直线，特征向量允许取正号或负号。若先定好 $\mathbf{v}_i$ 的符号，则 $\mathbf{u}_i = A\mathbf{v}_i / \sigma_i$ 的符号也随之确定；如果两边各自独立求解特征向量，不小心有一侧多取了负号，拼回 $U\Sigma V^\top$ 时就会算错。只有把一对 $(\mathbf{u}_i, \mathbf{v}_i)$ **同时取反**，外积 $\sigma_i (-\mathbf{u}_i)(-\mathbf{v}_i)^\top = \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$ 才保持不变。
   - **重复正特征值**：若某个 $\sigma_i$ 出现多次，可以在该特征空间内自由旋转选取标准正交基（把 $V_\lambda$ 换成 $V_\lambda Q$，其中 $Q$ 为正交阵），但另一侧必须同步换成配对的 $U_\lambda Q$；这样它们对原矩阵的贡献完全一致，因为 $\sqrt{\lambda}(U_\lambda Q)(V_\lambda Q)^\top = \sqrt{\lambda} U_\lambda Q Q^\top V_\lambda^\top = \sqrt{\lambda} U_\lambda V_\lambda^\top$。
   - **零特征值补基**：右侧用 $\ker(A)$（维数 $n-r$）的任意标准正交基补齐，左侧用 $\ker(A^\top)$（维数 $m-r$）的任意标准正交基补齐。因为它们对应的奇异值是 $0$，乘回 $U\Sigma V^\top$ 时不产生任何贡献，两边可以各自独立选基（例如后面的 $2 \times 3$ 例子里，$A^\top A$ 是 $3 \times 3$、比 $2 \times 2$ 的 $AA^\top$ 多出一个零特征值，恰好对应一个被 $A$ 映成零的输入方向 $\mathbf{v}_3$）。

把两条路线的结果统一写出来，就得到了鼎鼎大名的**奇异值分解（Singular Value Decomposition, SVD）**：

$$
\boxed{A = U \Sigma V^\top = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top}
$$

其中：
- $U \in \mathbb{R}^{m \times m}$ 是正交矩阵，列向量 $\mathbf{u}_i$ 称为**左奇异向量**（前 $r$ 列张成列空间 $\mathcal{C}(A)$，后 $m-r$ 列张成左零空间 $\ker(A^\top)$）；
- $V \in \mathbb{R}^{n \times n}$ 是正交矩阵，列向量 $\mathbf{v}_i$ 称为**右奇异向量**（前 $r$ 列张成行空间，后 $n-r$ 列张成零空间 $\ker(A)$）；
- $\Sigma \in \mathbb{R}^{m \times n}$ 是“广义对角矩阵”，主对角线上从大到小排着 $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$，其余元素全为 $0$。

**三种形态的 SVD（工程写代码时务必分清维度）**：

| 名称 | 维度形状 | 说明 |
| --- | --- | --- |
| **完整 SVD（Full SVD）** | $U_{m \times m}\; \Sigma_{m \times n}\; V^\top_{n \times n}$ | 保留全部完整正交基（包含零空间与左零空间） |
| **紧凑 SVD（Compact / Thin SVD）** | $U_{m \times r}\; \Sigma_{r \times r}\; V^\top_{r \times n}$ | 只保留 $r$ 个非零奇异值，依然**精确无损**还原 $A$ |
| **截断 SVD（Truncated SVD）** | $U_{m \times k}\; \Sigma_{k \times k}\; V^\top_{k \times n}$ | 只保留前 $k < r$ 个最大奇异值，得到秩-$k$ **低秩近似** $A_k$ |

**SVD 的几何三步曲**：任何一个线性变换 $A\mathbf{x} = U(\Sigma(V^\top \mathbf{x}))$，无论它看起来多么扭曲复杂，本质上都只是三个无比干净的动作：
1. **$V^\top \mathbf{x}$**：在输入空间做一次刚体旋转/反射，对齐到右奇异向量坐标系；
2. **$\Sigma(\cdot)$**：沿着新坐标轴分别拉伸 $\sigma_1, \dots, \sigma_r$ 倍（多余的维度压扁成 $0$，维度不够就补 $0$）；
3. **$U(\cdot)$**：在输出空间再做一次刚体旋转/反射，对齐到左奇异向量坐标系。

同时，利用正交不变性，矩阵的两大范数可以直接用奇异值读出来：

$$
\|A\|_2 = \|\Sigma\|_2 = \sigma_1, \qquad \|A\|_F = \|\Sigma\|_F = \sqrt{\sum_{i=1}^{r} \sigma_i^2}.
$$

### 完整手算一个 $2 \times 3$ 矩阵的 SVD 与截断近似

让我们亲手把下面这个 $2 \times 3$ 矩阵做一遍完整的 SVD：

$$
A = \begin{pmatrix} 3 & 2 & 2 \\ 2 & 3 & -2 \end{pmatrix}.
$$

因为 $m = 2 < n = 3$，先算较小的 $2 \times 2$ 对称矩阵 $AA^\top$ 会省很多力气（同样满足 $AA^\top \mathbf{u}_i = \sigma_i^2 \mathbf{u}_i$）：

$$
AA^\top =
\begin{pmatrix} 3 & 2 & 2 \\ 2 & 3 & -2 \end{pmatrix}
\begin{pmatrix} 3 & 2 \\ 2 & 3 \\ 2 & -2 \end{pmatrix}
= \begin{pmatrix} 17 & 8 \\ 8 & 17 \end{pmatrix}.
$$

**第 1 步：求特征值与奇异值。**
特征方程 $\det(AA^\top - \lambda I) = (17 - \lambda)^2 - 64 = 0$，解得：

$$
\lambda_1 = 25, \qquad \lambda_2 = 9 \implies \sigma_1 = \sqrt{25} = 5, \qquad \sigma_2 = \sqrt{9} = 3.
$$

**第 2 步：求左奇异向量 $\mathbf{u}_1, \mathbf{u}_2$。**
- 对 $\lambda_1 = 25$，解 $(AA^\top - 25 I)\mathbf{u} = \begin{pmatrix} -8 & 8 \\ 8 & -8 \end{pmatrix}\mathbf{u} = \mathbf{0}$，单位化得 $\mathbf{u}_1 = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 \\ 1 \end{pmatrix}$；
- 对 $\lambda_2 = 9$，解 $(AA^\top - 9 I)\mathbf{u} = \begin{pmatrix} 8 & 8 \\ 8 & 8 \end{pmatrix}\mathbf{u} = \mathbf{0}$，单位化得 $\mathbf{u}_2 = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 \\ -1 \end{pmatrix}$。

**第 3 步：由 $\mathbf{v}_i = \frac{1}{\sigma_i} A^\top \mathbf{u}_i$ 求右奇异向量。**
- $\mathbf{v}_1 = \frac{1}{5} \begin{pmatrix} 3 & 2 \\ 2 & 3 \\ 2 & -2 \end{pmatrix} \frac{1}{\sqrt{2}} \begin{pmatrix} 1 \\ 1 \end{pmatrix} = \frac{1}{5\sqrt{2}} \begin{pmatrix} 5 \\ 5 \\ 0 \end{pmatrix} = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 \\ 1 \\ 0 \end{pmatrix}$；
- $\mathbf{v}_2 = \frac{1}{3} \begin{pmatrix} 3 & 2 \\ 2 & 3 \\ 2 & -2 \end{pmatrix} \frac{1}{\sqrt{2}} \begin{pmatrix} 1 \\ -1 \end{pmatrix} = \frac{1}{3\sqrt{2}} \begin{pmatrix} 1 \\ -1 \\ 4 \end{pmatrix}$；
- 若写完整 SVD，还需补一个与 $\mathbf{v}_1, \mathbf{v}_2$ 都正交的单位向量（即零空间基）：$\mathbf{v}_3 = \frac{1}{3}\begin{pmatrix} 2 \\ -2 \\ -1 \end{pmatrix}$。

于是完整的精确分解是：

$$
A = 5\,\mathbf{u}_1\mathbf{v}_1^\top + 3\,\mathbf{u}_2\mathbf{v}_2^\top
= \underbrace{\begin{pmatrix} 2.5 & 2.5 & 0 \\ 2.5 & 2.5 & 0 \end{pmatrix}}_{A_1 = \sigma_1 \mathbf{u}_1 \mathbf{v}_1^\top}
+ \underbrace{\begin{pmatrix} 0.5 & -0.5 & 2 \\ -0.5 & 0.5 & -2 \end{pmatrix}}_{\sigma_2 \mathbf{u}_2 \mathbf{v}_2^\top}.
$$

**第 4 步：观察秩-1 截断近似 $A_1$ 的误差。**
如果我们只留最大的第一块秩-1 积木 $A_1$，丢弃 $\sigma_2 = 3$ 对应的第二块，残差恰好是 $A - A_1 = \sigma_2 \mathbf{u}_2 \mathbf{v}_2^\top$：
- 谱范数误差：$\|A - A_1\|_2 = \sigma_2 = 3$；
- Frobenius 范数误差：$\|A - A_1\|_F = \sqrt{0.5^2 + (-0.5)^2 + 2^2 + (-0.5)^2 + 0.5^2 + (-2)^2} = \sqrt{9} = 3 = \sigma_2$；
- **能量保留率**（奇异值平方和占比）：
  $$
  \frac{\sigma_1^2}{\sigma_1^2 + \sigma_2^2} = \frac{25}{25 + 9} = \frac{25}{34} \approx 73.53\%.
  $$

---

## Eckart-Young-Mirsky 定理：为什么截断 SVD 全局最优？

把 SVD 写成外积之和 $A = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$ 后，最自然的操作就是只留前 $k$ 项，得到**截断 SVD**：

$$
A_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top = U_k \Sigma_k V_k^\top.
$$

一个直击灵魂的问题来了：**有没有可能存在某个极其巧妙的秩-$k$ 矩阵 $B$，不用 SVD 构造，却比 $A_k$ 更接近 $A$？**

**Eckart-Young-Mirsky 定理（1936 / 1960）** 给出了斩钉截铁的回答：**不可能！在谱范数和 Frobenius 范数（乃至任意酉不变范数）下，截断 SVD $A_k$ 就是全局最优的秩-$k$ 近似！**

> **定理（Eckart-Young-Mirsky）**
> 设 $A \in \mathbb{R}^{m \times n}$ 的秩为 $r$，奇异值为 $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$。对任意 $1 \le k < r$ 及任意满足 $\operatorname{rank}(B) \le k$ 的矩阵 $B \in \mathbb{R}^{m \times n}$，均有：
>
> 1. **谱范数最优**：
>    $$
>    \|A - B\|_2 \ge \|A - A_k\|_2 = \sigma_{k+1}.
>    $$
> 2. **Frobenius 范数最优**：
>    $$
>    \|A - B\|_F \ge \|A - A_k\|_F = \sqrt{\sum_{i=k+1}^{r} \sigma_i^2}.
>    $$

下面给出一个既严格又直观的完整证明，正好把前面铺垫的**秩-零化度定理**和**秩的次可加性**全部串起来。

### 谱范数最优性的证明

因为 $\operatorname{rank}(B) \le k$，由秩-零化度定理可知 $B$ 的零空间维数很大：

$$
\dim\bigl(\ker(B)\bigr) = n - \operatorname{rank}(B) \ge n - k.
$$

另一方面，取 $A$ 的前 $k+1$ 个右奇异向量张成的子空间 $V_{k+1} = \operatorname{span}\{\mathbf{v}_1, \dots, \mathbf{v}_{k+1}\} \subseteq \mathbb{R}^n$，其维数为 $k + 1$。

两个子空间都在 $\mathbb{R}^n$ 里，而它们的维数之和满足：

$$
\dim\bigl(\ker(B)\bigr) + \dim(V_{k+1}) \ge (n - k) + (k + 1) = n + 1 > n.
$$

在 $n$ 维空间里，维数之和超过 $n$ 的两个子空间不可能只有零向量一个交点，因此它们的交集 $\ker(B) \cap V_{k+1}$ 中必存在至少一个**单位向量** $\mathbf{x}$（$\|\mathbf{x}\|_2 = 1$）。

这个向量 $\mathbf{x}$ 同时具备两个神力：
1. 它在 $\ker(B)$ 里，所以 $B\mathbf{x} = \mathbf{0}$；
2. 它在 $V_{k+1}$ 里，所以可以写成 $\mathbf{x} = \sum_{i=1}^{k+1} c_i \mathbf{v}_i$，且因为 $\mathbf{v}_i$ 标准正交，有 $\sum_{i=1}^{k+1} c_i^2 = \|\mathbf{x}\|_2^2 = 1$。

把 $\mathbf{x}$ 代入谱范数定义：

$$
\begin{aligned}
\|A - B\|_2^2 &\ge \|(A - B)\mathbf{x}\|_2^2 = \|A\mathbf{x}\|_2^2 \\
&= \left\| \sum_{i=1}^{k+1} c_i \sigma_i \mathbf{u}_i \right\|_2^2
= \sum_{i=1}^{k+1} c_i^2 \sigma_i^2
\ge \sigma_{k+1}^2 \sum_{i=1}^{k+1} c_i^2 = \sigma_{k+1}^2.
\end{aligned}
$$

开方得 $\|A - B\|_2 \ge \sigma_{k+1}$。而对截断 SVD，误差矩阵 $A - A_k = \sum_{i=k+1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$ 的最大奇异值恰好就是 $\sigma_{k+1}$，所以 $\|A - A_k\|_2 = \sigma_{k+1}$，等号完美达成！

### Frobenius 范数最优性的证明（三行推论！）

利用刚刚证完的谱范数最优性，我们先顺手推出一个极其有用的奇异值不等式（Weyl 不等式）：对任意两个同型矩阵 $X, Y$ 和正整数 $i, j \ge 1$，有

$$
\sigma_{i+j-1}(X + Y) \le \sigma_i(X) + \sigma_j(Y).
$$

**三行证明**：取 $X$ 的秩-$(i-1)$ 截断 SVD $X_{i-1}$ 和 $Y$ 的秩-$(j-1)$ 截断 SVD $Y_{j-1}$。由秩的次可加性，$\operatorname{rank}(X_{i-1} + Y_{j-1}) \le (i-1) + (j-1) = i + j - 2$。对矩阵 $X + Y$ 套用刚刚证好的谱范数下界，再套三角不等式：

$$
\sigma_{i+j-1}(X + Y) \le \|(X + Y) - (X_{i-1} + Y_{j-1})\|_2 \le \|X - X_{i-1}\|_2 + \|Y - Y_{j-1}\|_2 = \sigma_i(X) + \sigma_j(Y).
$$

现在令 $X = A - B$，$Y = B$，并取 $j = k + 1$。因为 $\operatorname{rank}(B) \le k$，所以 $B$ 的第 $k+1$ 个奇异值必为零（$\sigma_{k+1}(B) = 0$）！代入上式立即得到：

$$
\sigma_{i+k}(A) \le \sigma_i(A - B) + \sigma_{k+1}(B) = \sigma_i(A - B), \qquad \forall i = 1, 2, \dots, r - k.
$$

两边平方并对 $i = 1, \dots, r - k$ 求和，再用 $\|E\|_F^2 = \sum_i \sigma_i(E)^2$：

$$
\|A - B\|_F^2 = \sum_{i \ge 1} \sigma_i(A - B)^2 \ge \sum_{i=1}^{r-k} \sigma_{i+k}(A)^2 = \sum_{t=k+1}^{r} \sigma_t(A)^2 = \|A - A_k\|_F^2.
$$

证毕！这个结论也直接解释了为什么实践中我们总喜欢画一条**奇异值谱衰减曲线**（Scree Plot）：如果前 $k$ 个奇异值的平方和 $\sum_{i=1}^k \sigma_i^2$ 已经占到总能量 $\sum_{i=1}^r \sigma_i^2$ 的 $95\%$ 以上，就意味着哪怕丢掉剩下所有奇异值，相对 Frobenius 误差也只有 $\sqrt{1 - 0.95} \approx 22\%$，矩阵呈现出极强的**低秩结构**。

---

## 工程必备的两把辅助工具：QR 分解与 Cholesky 分解

到这里，低秩分解的核心理论主干（SVD 与最优近似定理）已经全部打通。但在走进后面的大规模工程算法与深度学习实战之前，有两个名字会反复出现：**QR 分解**与**Cholesky 分解**。

先把定位划清楚：**它们本身并不是用来砍维度的“低秩压缩分解”，而是线性代数工具箱里最常用的两把满秩辅助手术刀。** 它们各自解决一个极其高频的基础需求：
- **QR 分解**：把一组歪斜的列向量整理成**标准正交基**（后面做**随机化 SVD** 时用来安全投影）；
- **Cholesky 分解**：给一个对称正定矩阵 **“开平方根”** （后面做 **SVD-LLM 激活白化**以及 **ALS 岭回归求解**时的核心招式）。

趁热先把这两把工具彻底看懂，后面再遇到它们就会一目了然。

### QR 分解：把任意列空间整理成标准正交基

假设你手头有一个瘦高矩阵 $Y = [\mathbf{y}_1, \mathbf{y}_2, \dots, \mathbf{y}_s] \in \mathbb{R}^{m \times s}$（$m \ge s$，各列线性无关）。这些列向量张成了一个 $s$ 维子空间 $\mathcal{C}(Y) \subseteq \mathbb{R}^m$，但它们彼此既不垂直、长度也不是 $1$。

如果我们想把别的向量投影到 $\mathcal{C}(Y)$ 上，歪斜的基会非常难算；但如果能换一组张成**同一个子空间**的**标准正交基** $Q = [\mathbf{q}_1, \dots, \mathbf{q}_s] \in \mathbb{R}^{m \times s}$（满足 $Q^\top Q = I_s$），那么把任意向量 $\mathbf{x} \in \mathbb{R}^m$ 垂直投影到 $\mathcal{C}(Y)$ 上只需一行无比干净的公式：

$$
\operatorname{proj}_{\mathcal{C}(Y)}(\mathbf{x}) = Q (Q^\top \mathbf{x}) = (Q Q^\top) \mathbf{x}.
$$

直觉非常简单：$Q^\top \mathbf{x}$ 依次算出 $\mathbf{x}$ 在每根单位正交轴 $\mathbf{q}_i$ 上的坐标投影，再左乘 $Q$ 按这些坐标重新叠加回原空间。

**经济型（薄）QR 分解**干的正是这件事：把 $Y$ 精确拆成一个**列正交矩阵 $Q$** 与一个**上三角矩阵 $R$** 的乘积：

$$
\boxed{Y = Q R, \qquad Q \in \mathbb{R}^{m \times s}\; (Q^\top Q = I_s), \qquad R \in \mathbb{R}^{s \times s}\; (\text{上三角矩阵})}
$$

**它的本质就是 Gram-Schmidt 正交化的矩阵写法**——把 $Y$ 的列从左到右一列一列地“掰直”：
- **第 1 列**：直接除以自身长度归一化，令 $R_{11} = \|\mathbf{y}_1\|_2$、$\mathbf{q}_1 = \mathbf{y}_1 / R_{11}$，于是 $\mathbf{y}_1 = R_{11}\mathbf{q}_1$；
- **第 2 列**：先减去 $\mathbf{y}_2$ 在 $\mathbf{q}_1$ 方向上的分量 $R_{12}\mathbf{q}_1$（其中 $R_{12} = \mathbf{q}_1^\top \mathbf{y}_2$），剩下的残差 $\tilde{\mathbf{y}}_2 = \mathbf{y}_2 - R_{12}\mathbf{q}_1$ 必然垂直于 $\mathbf{q}_1$；再把残差归一化，令 $R_{22} = \|\tilde{\mathbf{y}}_2\|_2$、$\mathbf{q}_2 = \tilde{\mathbf{y}}_2 / R_{22}$，于是 $\mathbf{y}_2 = R_{12}\mathbf{q}_1 + R_{22}\mathbf{q}_2$；
- **第 $j$ 列**：依次扣掉它在前 $j-1$ 个正交方向 $\mathbf{q}_1, \dots, \mathbf{q}_{j-1}$ 上的投影分量，再把剩余部分归一化成 $\mathbf{q}_j$。

注意观察一个细节：还原第 $j$ 列 $\mathbf{y}_j$ 时，**只需要用到前 $j$ 个正交向量 $\mathbf{q}_1, \dots, \mathbf{q}_j$**，后面的 $\mathbf{q}_{j+1}, \dots, \mathbf{q}_s$ 系数全为零！把这些组合系数按列排成矩阵 $R$，主对角线下方自然全是 $0$——**这就是 $R$ 必然是上三角矩阵的原因**。

**手算一个 $3 \times 2$ 矩阵的 QR 分解**：

取 $Y = \begin{pmatrix} 2 & 2 \\ 2 & 5 \\ 1 & 4 \end{pmatrix}$，记两列为 $\mathbf{y}_1 = (2, 2, 1)^\top$ 和 $\mathbf{y}_2 = (2, 5, 4)^\top$：
1. **归一化第 1 列**：$\|\mathbf{y}_1\|_2 = \sqrt{2^2 + 2^2 + 1^2} = 3$，于是 $R_{11} = 3$，$\mathbf{q}_1 = \frac{1}{3}\begin{pmatrix} 2 \\ 2 \\ 1 \end{pmatrix}$；
2. **从第 2 列扣掉 $\mathbf{q}_1$ 方向分量**：$R_{12} = \mathbf{q}_1^\top \mathbf{y}_2 = \frac{1}{3}(2\cdot 2 + 2\cdot 5 + 1\cdot 4) = 6$，剩余垂直分量
   $$
   \tilde{\mathbf{y}}_2 = \mathbf{y}_2 - 6\mathbf{q}_1 = \begin{pmatrix} 2 \\ 5 \\ 4 \end{pmatrix} - \begin{pmatrix} 4 \\ 4 \\ 2 \end{pmatrix} = \begin{pmatrix} -2 \\ 1 \\ 2 \end{pmatrix};
   $$
3. **归一化残差**：$\|\tilde{\mathbf{y}}_2\|_2 = \sqrt{(-2)^2 + 1^2 + 2^2} = 3$，于是 $R_{22} = 3$，$\mathbf{q}_2 = \frac{1}{3}\begin{pmatrix} -2 \\ 1 \\ 2 \end{pmatrix}$。

拼成矩阵乘积，立刻验证精确成立（且 $Q^\top Q = I_2$）：

$$
\begin{pmatrix} 2 & 2 \\ 2 & 5 \\ 1 & 4 \end{pmatrix}
=
\underbrace{\frac{1}{3}\begin{pmatrix} 2 & -2 \\ 2 & 1 \\ 1 & 2 \end{pmatrix}}_{Q}
\underbrace{\begin{pmatrix} 3 & 6 \\ 0 & 3 \end{pmatrix}}_{R}.
$$

*(工程注：实际数值库如 LAPACK / NumPy 通常用 Householder 反射或 Givens 旋转来算 QR，比经典 Gram-Schmidt 数值稳定性更好，计算瘦矩阵 $m \times s$ 的复杂度为 $O(ms^2)$，比做 SVD 便宜得多。)*

### Cholesky 分解：给对称正定矩阵“开平方根”

对任意正实数 $c > 0$，我们可以轻松给它开平方根，写成 $c = s \cdot s$。在统计学和深度学习里，我们经常遇到**对称正定矩阵（Symmetric Positive Definite, SPD）** $C \in \mathbb{R}^{n \times n}$——它满足 $C = C^\top$，且对任意非零向量 $\mathbf{x} \in \mathbb{R}^n$ 都有 $\mathbf{x}^\top C \mathbf{x} > 0$（最典型的例子就是批量行样本矩阵 $X \in \mathbb{R}^{N \times n}$ 加上微小正则后的协方差矩阵 $C = X^\top X + \varepsilon I$，以及岭回归里的 $V^\top V + \lambda I$）。

很自然会问：**能不能像给正实数开平方根一样，把对称正定矩阵 $C$ 也拆成“自己乘以自己转置”的形式 $C = S S^\top$？**

**Cholesky 分解**给出了极其优雅的答案：对任意对称正定矩阵 $C \in \mathbb{R}^{n \times n}$，存在**唯一**一个**主对角元全为正数的下三角矩阵** $S \in \mathbb{R}^{n \times n}$（教材中也常记作 $L$），使得：

$$
\boxed{C = S S^\top}
$$

为什么工程上对 Cholesky 分解爱不释手？因为下三角矩阵 $S$ 同时带来三大红利：
1. **必然可逆**：三角矩阵的行列式等于主对角元之积 $\det(S) = \prod_{i=1}^n S_{ii} > 0$，所以 $S^{-1}$ 一定存在；
2. **极速求解线性方程组**：遇到 $C\mathbf{x} = \mathbf{b}$ 时，先拆成 $S(S^\top \mathbf{x}) = \mathbf{b}$，只需用简单的代入法依次解下三角方程 $S\mathbf{z} = \mathbf{b}$ 和上三角方程 $S^\top \mathbf{x} = \mathbf{z}$ 即可；
3. **把加权二次型瞬间“开方化简”**：只要看到形如 $\operatorname{tr}(E C E^\top)$ 的加权误差，把 $C = SS^\top$ 塞进去，立刻变成 $\operatorname{tr}\bigl((ES)(ES)^\top\bigr) = \|ES\|_F^2$——这正是后面 **SVD-LLM** 实现激活感知压缩的关键魔法！

而且，求 $S$ 根本不需要先做昂贵的特征分解，直接展开 $C = S S^\top$ 就能按行逐个算出来（计算量约 $\frac{1}{3}n^3$，只有普通 LU 分解的一半）。

**手算一个 $3 \times 3$ 对称正定矩阵的 Cholesky 分解**：

给定对称正定矩阵 $C$，设下三角因子为 $S$：

$$
\begin{pmatrix}
4 & 2 & -4 \\
2 & 10 & 1 \\
-4 & 1 & 9
\end{pmatrix}
=
\begin{pmatrix}
S_{11} & 0 & 0 \\
S_{21} & S_{22} & 0 \\
S_{31} & S_{32} & S_{33}
\end{pmatrix}
\begin{pmatrix}
S_{11} & S_{21} & S_{31} \\
0 & S_{22} & S_{32} \\
0 & 0 & S_{33}
\end{pmatrix}.
$$

从左上角开始，逐行把等式两边对应的位置对齐，未知数一个接一个自动解开：
- **第 1 行**：$S_{11}^2 = 4 \implies S_{11} = 2$；
- **第 2 行**：
  - 由 $(2,1)$ 位置：$S_{21} S_{11} = 2 \implies S_{21} = 2 / 2 = 1$；
  - 由 $(2,2)$ 位置：$S_{21}^2 + S_{22}^2 = 10 \implies S_{22} = \sqrt{10 - 1^2} = 3$；
- **第 3 行**：
  - 由 $(3,1)$ 位置：$S_{31} S_{11} = -4 \implies S_{31} = -4 / 2 = -2$；
  - 由 $(3,2)$ 位置：$S_{31} S_{21} + S_{32} S_{22} = 1 \implies (-2)(1) + 3 S_{32} = 1 \implies S_{32} = 1$；
  - 由 $(3,3)$ 位置：$S_{31}^2 + S_{32}^2 + S_{33}^2 = 9 \implies S_{33} = \sqrt{9 - (-2)^2 - 1^2} = 2$。

最终得到干净的“矩阵平方根”：

$$
S = \begin{pmatrix}
2 & 0 & 0 \\
1 & 3 & 0 \\
-2 & 1 & 2
\end{pmatrix}.
$$

这里也顺便看出了**为什么 Cholesky 分解要求矩阵严格正定**：每算到主对角线元素 $S_{ii}$ 都要开一次平方根，正定性正好保证了根号里面的数永远严格大于 $0$（如果在真实数据上遇到半正定协方差矩阵 $X^\top X$，给对角线加上极小的正则项 $\varepsilon I$ 就能确保严格正定，顺利完成分解）。

| 辅助分解 | 适用矩阵 | 分解形式 | 核心直觉 | 本文后续用法 |
| --- | --- | --- | --- | --- |
| **QR 分解** | 任意列满秩矩阵 $Y_{m \times s}$ | $Y = Q R$（$Q$ 列正交，$R$ 上三角） | 把歪斜的列整理成标准正交基，方便做 $QQ^\top$ 投影 | 随机化 SVD 对随机采样矩阵 $Y = A\Omega$ 做正交化 |
| **Cholesky 分解** | 对称正定方阵 $C_{n \times n}$ | $C = S S^\top$（$S$ 下三角且对角元全正） | 给对称正定矩阵“开平方根”，快速解方程或化简二次型 | ALS 岭回归求解；SVD-LLM 将协方差 $X^\top X$ 白化为 $SS^\top$ |

---

## 走出 SVD：其他重要低秩分解家族全景

SVD 在全局 $L_2$/Frobenius 意义下无可挑剔，但在真实的大规模数据与机器学习工程里，SVD 常常会撞上四堵墙：
1. **太慢**：精确 SVD 的时间复杂度高达 $O\bigl(mn \min(m, n)\bigr)$，面对几万维乃至百万维的大矩阵算不动；
2. **怕缺失值**：SVD 要求矩阵的每一个格子都已知，但推荐系统里用户只给极少数商品打过分，矩阵 $99\%$ 都是空白；
3. **正负抵消难解释**：SVD 的因子矩阵 $U, V$ 包含正数和负数，重构结果是“加一点这个方向，再减掉一点那个方向”，在图像部位拆解或文本主题建模中缺乏直观的物理含义；
4. **破坏稀疏性**：即便原矩阵极其稀疏，SVD 算出来的正交基 $U, V$ 通常是稠密的。

为了翻过这四堵墙，人们发展出了各具特色的低秩分解家族：

### 交替最小二乘法（ALS）与矩阵补全

在协同过滤推荐系统中，我们有一个极其稀疏的“用户-物品评分矩阵” $R \in \mathbb{R}^{m \times n}$，只有集合 $\Omega = \{(i, j)\}$ 中的位置有真实观测评分。我们希望找到低维用户隐向量 $U \in \mathbb{R}^{m \times r}$ 和物品隐向量 $V \in \mathbb{R}^{n \times r}$，只在**已观测位置**上最小化误差（并加 $L_2$ 正则防过拟合）：

$$
\min_{U, V} \sum_{(i, j) \in \Omega} \bigl(R_{ij} - \mathbf{u}_i^\top \mathbf{v}_j\bigr)^2 + \lambda \bigl(\|U\|_F^2 + \|V\|_F^2\bigr).
$$

这是一个关于 $(U, V)$ 联合**非凸**的优化问题（因为有双线性乘积 $\mathbf{u}_i^\top \mathbf{v}_j$）。**交替最小二乘法（Alternating Least Squares, ALS）** 的思路极其干净：
- **固定 $V$，优化 $U$**：此时目标函数关于每个用户的向量 $\mathbf{u}_i$ 拆解成了互相独立的**凸岭回归（Ridge Regression）**，有闭式解：
  $$
  \mathbf{u}_i = \left(\sum_{j:(i,j)\in\Omega} \mathbf{v}_j \mathbf{v}_j^\top + \lambda I_r\right)^{-1} \sum_{j:(i,j)\in\Omega} R_{ij}\mathbf{v}_j.
  $$
- **固定 $U$，优化 $V$**：同理并行求每个物品向量 $\mathbf{v}_j$ 的闭式解；
- 反复交替，直到收敛。用训练好的 $\hat{R}_{ij} = \mathbf{u}_i^\top \mathbf{v}_j$ 就能填补所有空白评分（矩阵补全）。

### 非负矩阵分解（NMF）

在图像、音频频谱或文档词袋矩阵（TF-IDF）中，原始数据本身全是非负数。**非负矩阵分解（Non-negative Matrix Factorization, NMF）** 强行约束两个因子矩阵的所有元素非负：

$$
A \approx W H, \qquad W \in \mathbb{R}_{\ge 0}^{m \times r},\; H \in \mathbb{R}_{\ge 0}^{r \times n}.
$$

因为不允许相减抵消，NMF 被迫把每个样本表示成若干局部基原型的**纯加法叠加**（Parts-based Representation）。经典实验（Lee & Seung, 1999）表明：对人脸图像集做 SVD/PCA，得到的“特征脸”是整张脸的正负鬼影叠加；而做 NMF，得到的基向量竟然自动分化成了清晰的**眼睛、鼻子、嘴巴、眉毛**等局部器官！

工程上常用 Lee & Seung 提出的**乘法更新规则（Multiplicative Updates）** 迭代求解（天然保持非负性）：

$$
H \leftarrow H \odot \frac{W^\top A}{W^\top W H + \varepsilon}, \qquad
W \leftarrow W \odot \frac{A H^\top}{W H H^\top + \varepsilon},
$$

其中 $\odot$ 与分数线均表示逐元素乘除。

### 随机化 SVD（Randomized SVD）

当你只需要一个 $10^5 \times 10^5$ 巨大矩阵的前 $k = 50$ 个奇异值时，做完整 SVD 纯属杀鸡用牛刀。Halko、Martinsson 与 Tropp（2011）提出的 **Randomized SVD** 用随机线性代数把复杂度从 $O(mn\min(m, n))$ 一举压到 $O(mnk)$：

1. **随机素描（Random Sketching）**：生成一个极瘦的高斯随机矩阵 $\Omega \in \mathbb{R}^{n \times (k+p)}$（$p$ 是很小的过采样余量，如 $p=10$），计算 $Y = A\Omega \in \mathbb{R}^{m \times (k+p)}$。因为随机组合会放大主奇异方向、抑制微弱方向，$Y$ 的列空间以极高概率覆盖了 $A$ 的主要列空间（如果奇异值衰减较慢，可做 $q=1\sim 2$ 次幂迭代 $Y = (AA^\top)^q A\Omega$ 来拉大奇异值差距）。
2. **正交化**：借助前文铺垫的 **QR 分解**，对瘦矩阵 $Y$ 做 $Y = QR$，立刻拿到列正交基 $Q \in \mathbb{R}^{m \times (k+p)}$。因为 $Q$ 的列张成了 $A$ 的主要列空间，把 $A$ 垂直投影到这组正交基上几乎没有信息损失，即 $A \approx Q Q^\top A$。
3. **小矩阵精确 SVD**：计算极小的投影矩阵 $B = Q^\top A \in \mathbb{R}^{(k+p) \times n}$，只对这个只有 $k+p$ 行的矮矩阵做精确 SVD：$B = \tilde{U} \Sigma V^\top$。
4. **还原**：令 $U = Q\tilde{U}$，截取前 $k$ 列即得高精度近似 $A_k \approx U_k \Sigma_k V_k^\top$。

这套算法在现代科学计算库（`scikit-learn`、`PyTorch` 的 `torch.svd_lowrank`）中已经成为超大规模低秩分解的标配。

### CUR 分解与张量低秩分解（简介）

- **CUR 分解（骨架分解）**：不构造抽象的正交基，而是直接按杠杆得分（Leverage Scores）从原矩阵 $A$ 里挑出若干真实的**列**构成 $C$、若干真实的**行**构成 $R$，中间配一个很小的连接矩阵 $U \in \mathbb{R}^{c \times r}$，写为 $A \approx C U R$。最大优势是**保留了原矩阵的稀疏性与真实业务含义**（比如选出最具代表性的真实基因或真实商品）。
- **向高阶张量推广**：矩阵是二维数组（二阶张量），而深度学习里的卷积核是四维张量（输出通道 $\times$ 输入通道 $\times$ 核高 $\times$ 核宽）。把外积之和推广到高维，就得到了 **CP 分解**（拆成若干秩-1 张量之和）和 **Tucker 分解**（核心张量沿每个维度乘一个低秩因子矩阵，是 SVD 的高维推广）。

### 低秩分解方法对比总表

| 方法 | 分解形式 | 核心约束 / 特点 | 典型时间复杂度 | 核心适用场景 |
| --- | --- | --- | --- | --- |
| **截断 SVD** | $U_k \Sigma_k V_k^\top$ | 因子正交；谱范数与 F-范数**全局最优** | $O\bigl(mn\min(m,n)\bigr)$ | 中小规模矩阵压缩、PCA、去噪、理论基准 |
| **Randomized SVD** | $Q \tilde{U}_k \Sigma_k V_k^\top$ | 随机投影 + QR + 小矩阵 SVD，极速逼近 SVD | $O(mnk)$ | 超大规模矩阵（如大模型权重/梯度低秩提取） |
| **ALS** | $UV^\top$（仅拟合观测项） | 允许大量缺失值，交替转化为凸岭回归 | $O\bigl((\lvert\Omega\rvert + (m+n)r)r^2\bigr)$/轮 | 推荐系统、协同过滤、矩阵补全 |
| **NMF** | $WH$ | 强约束 $W \ge 0,\; H \ge 0$，纯加法可解释 | $O(mnr)$/轮 | 主题模型、图像部件分解、音频源分离 |
| **CUR 分解** | $C U R$ | $C, R$ 取自原矩阵真实列与行，保持稀疏 | 依赖采样策略 | 生物信息、稀疏图/文档可解释降维 |

---

## 低秩分解在深度学习中的核心应用

铺完数学地基，现在进入重头戏。在现代深度学习——尤其是大语言模型（LLM）训练与推理系统——中，低秩分解几乎无处不在。它不再只是离线做数据降维的小工具，而是直接长进了网络架构、微调范式、缓存机制和优化器内部。

```mermaid
flowchart LR
    LR["矩阵低秩分解"] --> M1["模型压缩与加速：权重 SVD / SVD-LLM / 因子化 Embedding / 卷积分解"]
    LR --> M2["参数高效微调 PEFT：LoRA / QLoRA / DoRA"]
    LR --> M3["注意力与缓存革新：DeepSeek MLA 矩阵吸收 / Linformer"]
    LR --> M4["训练系统瘦身：GaLore 低秩优化器 / PowerSGD 梯度通信压缩"]
```

> **维度约定（对齐 PyTorch `nn.Linear` 与本站训练笔记）**：为避免手推公式与写代码时在转置上来回切换，本节所有线性层均统一采用 PyTorch `nn.Linear(d_in, d_out)` 的实际存储形状——权重存为 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$（每一行对应一个输出神经元）；批量输入按行排样 $X \in \mathbb{R}^{N \times d_{\text{in}}}$（每行是一个样本或 token）。因此批量前向统一写作 **$Y = X W^\top \in \mathbb{R}^{N \times d_{\text{out}}}$**（略去偏置）；若单独考察一个列向量样本 $\mathbf{x} \in \mathbb{R}^{d_{\text{in}}}$，则等价于 $\mathbf{y} = W\mathbf{x} \in \mathbb{R}^{d_{\text{out}}}$。

下面逐一拆解每一项核心应用的**工程痛点、数学推导与落地细节**。

---

### 模型权重压缩与加速：从朴素 SVD 到激活感知 SVD（SVD-LLM）

#### 线性层的直接 SVD 拆解

给定一个训练好的线性层 `nn.Linear(d_in, d_out)`，其权重为 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，批量前向为 $Y = X W^\top$（$X \in \mathbb{R}^{N \times d_{\text{in}}}$）。对其做截断 SVD 得 $W \approx U_k \Sigma_k V_k^\top$，可以把它无痛拆成**串联的两个小线性层** `nn.Linear(d_in, k)` 与 `nn.Linear(k, d_out)`（中间不加非线性激活函数）：

$$
W_1 = \Sigma_k^{1/2} V_k^\top \in \mathbb{R}^{k \times d_{\text{in}}}, \qquad
W_2 = U_k \Sigma_k^{1/2} \in \mathbb{R}^{d_{\text{out}} \times k},
$$

此时 $W \approx W_2 W_1$，批量前向（以及单样本列向量前向）分别写作：

$$
Y = X W^\top \approx X (W_2 W_1)^\top = (X W_1^\top) W_2^\top \in \mathbb{R}^{N \times d_{\text{out}}},
\qquad
\mathbf{y} = W\mathbf{x} \approx W_2 (W_1 \mathbf{x}).
$$

只要 $k < \frac{d_{\text{out}} d_{\text{in}}}{d_{\text{out}} + d_{\text{in}}}$，参数量和单次矩阵乘法的理论 FLOPs 就会同步下降。

#### 为什么对 LLM 权重直接做截断 SVD 往往精度雪崩？

许多工程师第一次试着把大模型的 FFN 或注意力权重直接截断 SVD 时，会惊讶地发现：哪怕只压缩 $20\%$ 的参数，模型困惑度（Perplexity）就可能暴涨崩溃！

问题出在目标函数**错位**了：
- Eckart-Young-Mirsky 定理最小化的是**权重本身的误差** $\|W - \hat{W}\|_F$；
- 但在神经网络推理时，权重从来不是孤立存在的，真正决定下一层激活分布的是**输出误差** $\|X W^\top - X \hat{W}^\top\|_F$，其中 $X \in \mathbb{R}^{N \times d_{\text{in}}}$ 是一批校准数据（Calibration Data）上的批量输入激活矩阵（每行对应一个校准 token）！

大语言模型的激活值有一个著名现象——**离群通道（Outlier Channels）**：极少数隐藏维度的激活数值比其他维度大出几十甚至上百倍。直接对 $W$ 做截断 SVD 时，某个在 $W$ 里看起来很微弱的方向，一旦撞上激活值巨大的离群通道，误差就会被瞬间放大上百倍！

#### 优雅的数学解法：激活感知 / 白化 SVD（ASVD 与 SVD-LLM）

为了直接最小化输出误差 $\|X W^\top - X \hat{W}^\top\|_F^2$，我们可以把线性代数的**白化（Whitening）** 技巧请上场（这也是 **SVD-LLM** 等前沿压缩方法的核心推导）：

设批量校准输入 $X \in \mathbb{R}^{N \times d_{\text{in}}}$ 的未归一化协方差矩阵为 $C = X^\top X \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$（实工程中加微小正则 $\varepsilon I$ 确保严格正定），借助前文铺垫的 **Cholesky 分解**给 $C$“开平方根”，写成 $C = S S^\top$，其中 $S \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$ 是可逆的下三角矩阵。

利用 Frobenius 范数的迹定义 $\|E\|_F^2 = \operatorname{tr}(E^\top E)$，令 $E = X(W - \hat{W})^\top \in \mathbb{R}^{N \times d_{\text{out}}}$，输出误差竟然可以精确改写成**一个加权权重矩阵的 Frobenius 误差**：

$$
\begin{aligned}
\|X W^\top - X \hat{W}^\top\|_F^2
&= \bigl\|X (W - \hat{W})^\top\bigr\|_F^2 \\
&= \operatorname{tr}\!\Bigl((W - \hat{W}) X^\top X (W - \hat{W})^\top\Bigr) \\
&= \operatorname{tr}\!\Bigl((W - \hat{W}) S S^\top (W - \hat{W})^\top\Bigr) \\
&= \|(W - \hat{W}) S\|_F^2 = \|W S - \hat{W} S\|_F^2.
\end{aligned}
$$

关键一步来了：因为 $S$ 是可逆矩阵，右乘 $S$ **不改变矩阵的秩**，即 $\operatorname{rank}(\hat{W}S) = \operatorname{rank}(\hat{W}) \le k$！

因此，直接套用 Eckart-Young-Mirsky 定理：令 $M_k = \operatorname{TruncSVD}_k(WS) = U_k \Sigma_k V_k^\top$ 为 $WS$ 的最优秩-$k$ 近似，再右乘 $S^{-1}$ 还原，就能得到**输出误差意义下严格全局最优的低秩权重 $\hat{W}^*$**：

$$
\boxed{\hat{W}^* = U_k \Sigma_k V_k^\top S^{-1} = \underbrace{\bigl(U_k \Sigma_k^{1/2}\bigr)}_{W_2 \in \mathbb{R}^{d_{\text{out}} \times k}} \underbrace{\bigl(\Sigma_k^{1/2} V_k^\top S^{-1}\bigr)}_{W_1 \in \mathbb{R}^{k \times d_{\text{in}}}}}
$$

其中 $W_1$ 和 $W_2$ 的形状恰好直接对应 PyTorch 的两层 `nn.Linear(d_in, k)` 与 `nn.Linear(k, d_out)`，前向依然是 $(X W_1^\top) W_2^\top$！而且截断后损失的输出误差有精确解析表达式：$\|X W^\top - X (\hat{W}^*)^\top\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i(WS)^2}$。这相当于在截断之前，先用 $S$ 把“重要的、数值大的输入通道”对应的权重列拉大保护起来，截断完再把缩放系数 $S^{-1}$ 吸收回 $W_1$——推理时零额外开销，输出误差却能比朴素 SVD 骤降数倍甚至一个数量级（文末代码会亲自实测对比）。

#### 因子化词嵌入（ALBERT）与卷积核低秩分解

- **因子化词嵌入（Factorized Embedding）**：词表大小 $V$ 往往高达 $30{,}000 \sim 150{,}000$，模型隐藏维 $H$ 高达 $4096$，传统词嵌入表 $E \in \mathbb{R}^{V \times H}$ 非常臃肿。**ALBERT** 指出词嵌入只是上下文无关的查表表示，不需要直接占满 $H$ 维，于是将其低秩拆成 $V \times E_{\text{low}}$ 和 $E_{\text{low}} \times H$（$E_{\text{low}} \ll H$），参数量从 $O(VH)$ 降为 $O(VE_{\text{low}} + E_{\text{low}} H)$。
- **CNN 卷积核低秩分解**：一个 $k \times k$ 的二维卷积核如果近似秩-1（$K \approx \mathbf{u}\mathbf{v}^\top$），就能拆成先后两次一维卷积（$k \times 1$ 与 $1 \times k$），计算量从 $O(k^2)$ 降到 $O(2k)$（Inception-v3 大量使用了 $1 \times 7$ 与 $7 \times 1$ 的串联）。推广到包含输入输出通道的 4D 卷积张量，用 CP / Tucker 分解就能把大卷积拆成“$1 \times 1$ 降通道 $\to$ 空间卷积 $\to$ $1 \times 1$ 升通道”的瓶颈结构（与 ResNet Bottleneck 和 MobileNet 深度可分离卷积殊途同归）。

---

### LoRA（Low-Rank Adaptation）：大模型微调的范式革命

全量微调一个 70B 参数的大模型，光权重、梯度和 AdamW 优化器状态就要吃掉上 TB 显存。2021 年微软提出的 **LoRA**（Hu 等，2021）彻底改写了大模型微调的工程生态。

#### 数学动机：微调增量 $\Delta W$ 的低内在秩

预训练好的大模型已经把海量通用知识编码进了底座权重 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$（对应 `nn.Linear(d_in, d_out).weight`）里。当我们想把它适配到某个垂直领域（写代码、法律问答、角色扮演）时，模型真正需要改变的并不是全部知识，而是一个增量 $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$：

$$
W = W_0 + \Delta W.
$$

Aghajanyan 等（2020）和 Hu 等（2021）发现了一个极其关键的实证规律：**虽然预训练权重 $W_0$ 本身通常是高秩甚至满秩的，但下游微调学到的权重变化量 $\Delta W$ 却具有极低的内在秩（Intrinsic Rank）**（通常 $r = 4, 8, 16, 32$ 就已足够）。

于是 LoRA 做出一个极其简洁的设计：**彻底冻结 $W_0$（不计算梯度，不存优化器状态），直接用两个小线性层 `lora_A = nn.Linear(d_in, r)` 与 `lora_B = nn.Linear(r, d_out)` 把增量参数化为低秩分解 $\Delta W = \frac{\alpha}{r} BA$**。批量前向（$X \in \mathbb{R}^{N \times d_{\text{in}}}$）与单样本列向量前向（$\mathbf{x} \in \mathbb{R}^{d_{\text{in}}}$）分别为：

$$
\boxed{H = X W_0^\top + \frac{\alpha}{r} (X A^\top) B^\top \in \mathbb{R}^{N \times d_{\text{out}}},
\qquad
\mathbf{h} = W_0 \mathbf{x} + \frac{\alpha}{r} B (A \mathbf{x}) \in \mathbb{R}^{d_{\text{out}}}}
$$

其中 $A \in \mathbb{R}^{r \times d_{\text{in}}}$，$B \in \mathbb{R}^{d_{\text{out}} \times r}$，$r \ll \min(d_{\text{in}}, d_{\text{out}})$，只有 $A$ 和 $B$ 是可训练参数。

```mermaid
flowchart LR
    X["批量输入 X (N × d_in)"] --> W0["冻结底座 W0 (d_out × d_in)：算 X W0^T"]
    X --> A["降维层 A (r × d_in)：算 X A^T，高斯初始化"]
    A --> B["升维层 B (d_out × r)：算 (X A^T) B^T，全零初始化"]
    B --> S["缩放 α / r"]
    W0 --> ADD["逐元素相加"]
    S --> ADD
    ADD --> H["批量输出 H (N × d_out)"]
```

#### 三个必须吃透的数学与工程细节

1. **为什么初始化必须是“$A$ 高斯随机、$B$ 全零”？**
   这是一个高频面试题，也是反向传播链式法则的绝佳案例。记损失对批量输出的梯度为 $G_H = \frac{\partial \mathcal{L}}{\partial H} \in \mathbb{R}^{N \times d_{\text{out}}}$（单样本列向量时退化为 $\mathbf{g} \in \mathbb{R}^{d_{\text{out}}}$），由批量线性层的求导法则容易算出两个低秩因子的梯度（略去常数 $\alpha/r$）：
   $$
   \frac{\partial \mathcal{L}}{\partial B} = G_H^\top (X A^\top) \in \mathbb{R}^{d_{\text{out}} \times r}, \qquad
   \frac{\partial \mathcal{L}}{\partial A} = (B^\top G_H^\top) X \in \mathbb{R}^{r \times d_{\text{in}}}.
   $$
   （取单样本 $N=1$ 时即 $\frac{\partial \mathcal{L}}{\partial B} = \mathbf{g}(A\mathbf{x})^\top$ 与 $\frac{\partial \mathcal{L}}{\partial A} = (B^\top \mathbf{g})\mathbf{x}^\top$。）现在对比三种初始化方案：
   - **若 $A = 0$ 且 $B = 0$**：初始增量 $\Delta W = 0$，但代入上式发现 $\frac{\partial \mathcal{L}}{\partial B} = 0$ 且 $\frac{\partial \mathcal{L}}{\partial A} = 0$——**梯度永久锁死为零，根本训不动！**
   - **若 $A$ 和 $B$ 全随机初始化**：训练第 0 步时 $\Delta W = BA \ne 0$，一上来就给预训练好的 $W_0$ 叠加一团随机噪声，破坏原有表征、导致初期 loss 飙升。
   - **LoRA 的做法（$A \sim \mathcal{N}(0, \sigma^2),\; B = 0$）**：
     - 第 0 步前向：$\Delta W = BA = 0$，模型行为与原预训练模型**完全一致**，平稳起步；
     - 第 1 步反向：虽然此时 $\frac{\partial \mathcal{L}}{\partial A} = 0$，但因为 $A \ne 0$，**$\frac{\partial \mathcal{L}}{\partial B} = G_H^\top (X A^\top) \ne 0$**！第一步更新后 $B$ 立刻变为非零，从第二步起 $A$ 和 $B$ 的梯度全部打通！
   *(注：把 $A=0, B$ 随机对调在数学上同样能打破对称，只是习惯上采用 $A$ 随机、$B$ 全零。)*

2. **缩放因子 $\frac{\alpha}{r}$ 的意义**：
   当我们调整秩 $r$ 做实验时，直觉上 $(X A^\top) B^\top = X (BA)^\top$ 对应的 $BA$ 是 $r$ 项外积之和，尺度会随 $r$ 变化。把 $\alpha$ 固定为一个常数（例如 $\alpha = 16$ 或 $\alpha = 2r$）并除以 $r$，可以让不同秩下的更新幅度和超参数（尤其是学习率）保持近似稳定，不必每换一个 $r$ 就重新大调学习率。（后续的 **rsLoRA** 进一步从随机矩阵方差分析出发，指出当 $r$ 较大时应使用 $\frac{\alpha}{\sqrt{r}}$ 来保证前向与反向方差严格不随 $r$ 衰减。）

3. **推理期零额外延迟（重参数化合并）**：
   因为线性变换满足分配律，训练结束后只需离线做一次小矩阵乘法：
   $$
   W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}},
   $$
   把结果直接覆写进原 `nn.Linear.weight` 里，上线推理时**完全没有旁路，零额外延迟**！甚至在多租户服务场景下，一台 GPU 只需常驻一份 $W_0$，随时按请求热切换不同用户的轻量级 $(A_i, B_i)$ 适配器。

#### LoRA 的前沿演进脉络

- **QLoRA（Dettmers 等，2023）**：把冻结底座 $W_0$ 压缩成 4-bit NormalFloat（NF4）量化存储，只在计算时反量化为 BF16，配合高精度低秩旁路 $(A, B)$，让单张消费级显卡也能微调 65B 模型。
- **DoRA（Weight-Decomposed Low-Rank Adaptation，2024）**：按每个输出神经元把权重 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 逐行分解为**标量幅值向量** $\mathbf{m} \in \mathbb{R}^{d_{\text{out}} \times 1}$ 和**方向矩阵** $V \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$：$W = \mathbf{m} \odot \frac{V}{\|V\|_r}$（其中 $\|V\|_r$ 是 $V$ 的逐行 $L_2$ 范数）。研究发现全量微调往往呈现“幅值与方向负相关微调”，而普通 LoRA 把两者绑在一起呈正相关；DoRA 单独放开极小的 $\mathbf{m}$ 并只对方向 $V$ 加 LoRA，更逼近全量微调的优化动力学。
- **LoRA+（Hayou 等，2024）**：从宽网络极限（$\mu$P）分析证明，若 $A$ 和 $B$ 共用同一个学习率，随着宽度增大，特征学习会陷入次优；给 $B$ 设置比 $A$ 更大的学习率（$\eta_B = \lambda \eta_A,\; \lambda \approx 16$）可以显著提速并提点。

---

### DeepSeek MLA（Multi-Head Latent Attention）：低秩缓存与矩阵吸收的艺术

在 LLM 自回归解码（Decoding）阶段，核心瓶颈不是算力，而是**显存容量与显存带宽**——每个历史 token 都要把所有注意力头的 Key 和 Value 缓存在 KV Cache 里。

在传统多头注意力（MHA）中，若有 $n_h$ 个头、每头维度 $d_h$，单个 token 在单层就要缓存 $2 n_h d_h$ 个数。以前的主流方案是 **GQA / MQA**（多个 Query 头共享同一组 KV 头），但这相当于粗暴削减了 KV 的多头表达能力。

**DeepSeek-V2 / V3 提出的 MLA（Multi-Head Latent Attention）** 用低秩分解给出了一个堪称惊艳的破局方案：把“**低秩联合压缩**”和“**矩阵乘法结合律（矩阵吸收）**”发挥到了极致。

#### 低秩键值联合压缩（压榨 KV Cache）

对于单个 token 的隐藏状态列向量 $\mathbf{h}_t \in \mathbb{R}^d$（按整条序列排成行样本矩阵 $H \in \mathbb{R}^{T \times d}$ 时，对应 PyTorch 批量计算 $C^{KV} = H (W^{DKV})^\top \in \mathbb{R}^{T \times d_c}$），MLA 不再直接分别算出庞大的 $K$ 和 $V$，而是先通过下投影层 `nn.Linear(d, d_c)` 的权重 $W^{DKV} \in \mathbb{R}^{d_c \times d}$，把 $K$ 和 $V$ 联合压进一个极窄的**共享潜在向量（Latent Vector）**：

$$
\mathbf{c}_t^{KV} = W^{DKV} \mathbf{h}_t \in \mathbb{R}^{d_c}, \qquad d_c \ll n_h d_h.
$$

推理时，**KV Cache 里只需要存这一个低维向量 $\mathbf{c}_t^{KV}$！**（以 DeepSeek-V2 为例，$n_h = 128, d_h = 128$，标准 MHA 单 token 需存 $2 \times 128 \times 128 = 32{,}768$ 个数，而 MLA 仅需存 $d_c = 512$ 维潜在向量外加 $64$ 维解耦位置编码，缓存直接压缩超过 **$93\%$**！）

在概念上，第 $i$ 个注意力头（$i = 1, \dots, n_h$）的内容 Key 和 Value 是从 $\mathbf{c}_t^{KV}$ 升维还原出来的：

$$
\mathbf{k}_{t,i}^C = W_i^{UK} \mathbf{c}_t^{KV} \in \mathbb{R}^{d_h}, \qquad
\mathbf{v}_{t,i}^C = W_i^{UV} \mathbf{c}_t^{KV} \in \mathbb{R}^{d_h},
$$

其中 $W_i^{UK}, W_i^{UV} \in \mathbb{R}^{d_h \times d_c}$。也就是说，原来的大映射 $W_i^K = W_i^{UK} W^{DKV}$ 和 $W_i^V = W_i^{UV} W^{DKV}$ 被显式做成了**共享降维因子 $W^{DKV}$ 的低秩分解**！

#### 矩阵吸收（Matrix Absorption）：不解压就能算注意力！

读到这里你可能会立刻反问：*“如果每生成一个新 token，都要把历史一万个 token 的 $\mathbf{c}_j^{KV}$ 乘上 $W_i^{UK}, W_i^{UV}$ 还原回庞大的 $K, V$，那显存读写和计算量岂不是全炸了？”*

MLA 最拍案叫绝的地方就在这里——**利用矩阵乘法结合律，把两个上投影矩阵彻底“吸收”进相邻权重里，推理全程根本不需要还原高维的 $K$ 和 $V$！**

**第一处吸收：$W_i^{UK}$ 被吸收到 Query 侧。**
看当前 token $t$ 与历史 token $j$ 在第 $i$ 个头的注意力打分（内容部分）：

$$
(\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{j,i}^C
= (\mathbf{q}_{t,i}^C)^\top \bigl(W_i^{UK} \mathbf{c}_j^{KV}\bigr)
= \underbrace{\Bigl((W_i^{UK})^\top \mathbf{q}_{t,i}^C\Bigr)^\top}_{\text{只对当前 1 个新 token 算一次！}} \mathbf{c}_j^{KV}.
$$

如果 Query 侧也做了低秩压缩 $\mathbf{q}_{t,i}^C = W_i^{UQ} \mathbf{c}_t^Q$，则两个权重矩阵甚至可以在推理前直接离线乘好合并成一块 $W_i^{\text{abs}, QK} = (W_i^{UQ})^\top W_i^{UK}$！在解码一步时，只需把当前**单个** Query 投影到 $d_c$ 维空间，就能直接和缓存里所有历史 $\mathbf{c}_j^{KV}$ 做点积！

**第二处吸收：$W_i^{UV}$ 被吸收到输出投影 $W^O$ 侧。**
算出注意力权重 $\alpha_{t,j}^{(i)}$ 后，第 $i$ 个头的加权求和是：

$$
\mathbf{o}_{t,i}
= \sum_{j=1}^{t} \alpha_{t,j}^{(i)} \mathbf{v}_{j,i}^C
= \sum_{j=1}^{t} \alpha_{t,j}^{(i)} \bigl(W_i^{UV} \mathbf{c}_j^{KV}\bigr)
= W_i^{UV} \underbrace{\left(\sum_{j=1}^{t} \alpha_{t,j}^{(i)} \mathbf{c}_j^{KV}\right)}_{\mathbf{u}_{t,i} \in \mathbb{R}^{d_c}}.
$$

再乘上该头对应的输出投影块 $W_i^O \in \mathbb{R}^{d \times d_h}$：

$$
\mathbf{o}_t = \sum_{i=1}^{n_h} W_i^O \mathbf{o}_{t,i} = \sum_{i=1}^{n_h} \underbrace{\bigl(W_i^O W_i^{UV}\bigr)}_{W_i^{\text{abs}, VO} \in \mathbb{R}^{d \times d_c}} \mathbf{u}_{t,i}.
$$

同样不需要对历史 token 逐个还原 $\mathbf{v}_{j,i}^C$！直接用注意力权重对缓存的 $\mathbf{c}_j^{KV}$ 加权平均得到单个向量 $\mathbf{u}_{t,i}$，最后乘一次预合并的矩阵 $W_i^O W_i^{UV}$ 就大功告成。

#### 一个精巧的边界细节：为什么需要“解耦 RoPE”？

如果直接把旋转位置编码（RoPE）加在 $\mathbf{q}_{t,i}^C$ 和 $\mathbf{k}_{j,i}^C$ 上，注意力打分会变成：

$$
(\mathbf{q}_{t,i}^C)^\top R_{t-j} \bigl(W_i^{UK} \mathbf{c}_j^{KV}\bigr).
$$

因为依赖相对位置的旋转矩阵 $R_{t-j}$ 夹在了 $\mathbf{q}_{t,i}^C$ 和 $W_i^{UK}$ 中间，矩阵乘法不满足交换律，$W_i^{UK}$ 跨不过 $R_{t-j}$，**矩阵吸收瞬间失效**！

DeepSeek-V2 的解法极其干净——**解耦 RoPE（Decoupled RoPE）**：把每个头的 Query 和 Key 拆成拼接的两段：
- **内容段（NoPE）**：完全不加位置编码，走低秩压缩 $\mathbf{c}_t^{KV}$ 和矩阵吸收；
- **位置段（RoPE）**：额外分出很小的维度 $d_h^R$（如 $64$ 维），所有头共享一个加过 RoPE 的小向量 $\mathbf{k}_t^R \in \mathbb{R}^{d_h^R}$ 存入缓存。

最终打分就是两段点积之和：

$$
s_{t,j}^{(i)} = \frac{\bigl((W_i^{UK})^\top \mathbf{q}_{t,i}^C\bigr)^\top \mathbf{c}_j^{KV} + (\mathbf{q}_{t,i}^R)^\top \mathbf{k}_j^R}{\sqrt{d_h + d_h^R}}.
$$

一行线性代数技巧，同时保住了位置编码能力、多头表达力、极小 KV Cache 与免解压高速计算。

---

### GaLore（Gradient Low-Rank Projection）：低秩优化器显存瘦身

LoRA 虽然极大降低了微调显存，但它把权重更新量死死锁在了一个固定的低秩子空间里。在**从头预训练（Pre-training）** 阶段，权重需要经历大幅度、满秩的演化，直接用 LoRA 往往学不到全量预训练的精度。

2024 年提出的 **GaLore**（Zhao 等，2024）换了一个绝妙的切入点：**不对权重做低秩限制，而是利用“梯度本身逐渐呈现低秩”的性质，对优化器状态做低秩压缩！**

#### 痛点：优化器状态才是训练显存的最大吃货

以 AdamW 混合精度训练为例（详见本站[深度学习训练的数学原理](/blog/training-system/training-mathematical-theory)），对于一个 $m \times n$ 的权重矩阵 $W$，AdamW 必须为每一个参数维护 FP32 的一阶动量 $M \in \mathbb{R}^{m \times n}$ 和二阶动量 $V \in \mathbb{R}^{m \times n}$——仅优化器状态就占了模型 BF16 权重的 **4 倍显存**！

#### GaLore 的数学机制：周期性刷新投影子空间

理论分析与实证表明，对于矩阵层权重 $W \in \mathbb{R}^{m \times n}$（不妨设 $m \le n$），反向传播算出的梯度矩阵 $G_t = \nabla_W \mathcal{L}_t \in \mathbb{R}^{m \times n}$ 在训练过程中会快速呈现出显著的低秩特征。

GaLore 的做法分为三步：
1. **每隔 $T$ 步（例如 $T = 200$）刷新一次投影基**：对当前梯度 $G_t$ 做 SVD，取前 $r$ 个左奇异向量拼成列正交投影矩阵 $P_t \in \mathbb{R}^{m \times r}$（$P_t^\top P_t = I_r$）。
2. **在低秩空间里跑 Adam**：在接下来的 $T$ 步里，把每步算出的梯度 $G_t$ 压进极小的 $r \times n$ 空间：
   $$
   R_t = P_t^\top G_t \in \mathbb{R}^{r \times n}.
   $$
   AdamW 的动量状态 $M_t, V_t$ **全部只在 $r \times n$ 大小的空间里维护和更新**，显存直接缩小 $m / r$ 倍！
3. **投影回原空间更新满秩权重**：算出低秩空间里的 Adam 更新步长 $N_t = \operatorname{AdamUpdate}(R_t) \in \mathbb{R}^{r \times n}$ 后，再左乘 $P_t$ 投回原尺寸更新权重：
   $$
   W_{t+1} = W_t - \eta \cdot \alpha \cdot P_t N_t.
   $$

**为什么 GaLore 能做到全参数预训练，而不像 LoRA 那样被卡死在低秩子空间？**
看累计权重变化就豁然开朗了：

$$
W_K = W_0 + \sum_{s} \Delta W^{(s)}, \qquad \Delta W^{(s)} = P^{(s)} \bigl(\text{第 } s \text{ 阶段的累计低秩更新}\bigr).
$$

每一段 $T$ 步内，更新确实位于秩-$r$ 子空间；但随着每隔 $T$ 步切换一次新的投影基 $P^{(s)}$，由秩的次可加性可知，**多段不同低秩子空间上的更新叠加起来，可以完整覆盖整个满秩参数空间**！这使得消费级单卡（24GB 显存）从头预训练 7B 模型成为了现实。

---

### 低秩线性注意力与分布式低秩梯度通信

除了上述四大主战线，低秩思想还在深度学习的另外两个关键瓶颈中大放异彩：

1. **低秩注意力（Linformer 等）**：
   标准自注意力矩阵 $P = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) \in \mathbb{R}^{N \times N}$ 计算和显存复杂度都是序列长度的平方 $O(N^2)$。Wang 等（2020）在 **Linformer** 中从 Johnson-Lindenstrauss 引理出发证明：自注意力矩阵 $P$ 可以高概率被一个低秩矩阵近似。于是直接用两个学习到的投影矩阵 $E_i, F_i \in \mathbb{R}^{k \times N}$（$k \ll N$）把 Key 和 Value 沿**序列长度维**压到固定长度 $k$：
   $$
   \operatorname{Attention}_{\text{Linformer}} = \operatorname{softmax}\!\left(\frac{Q (E_i K)^\top}{\sqrt{d}}\right) (F_i V),
   $$
   将注意力复杂度从 $O(N^2)$ 降为线性 $O(Nk)$。

2. **分布式训练的低秩梯度通信（PowerSGD）**：
   多机多卡数据并行训练时，每步都要通过 All-Reduce 同步所有卡上的梯度矩阵 $G \in \mathbb{R}^{m \times n}$，网络带宽往往成为系统瓶颈。**PowerSGD**（Vogels 等，2019）不直接传庞大的 $G$，而是用极其轻量的**单步幂迭代（Power Iteration）** 把本地梯度实时压成两个极瘦的低秩因子 $P \in \mathbb{R}^{m \times r}$ 和 $Q \in \mathbb{R}^{n \times r}$（并用上一轮的 $Q$ 做热启动，且带误差反馈 Error Feedback 补偿丢弃的残差）：
   - 只对瘦小的 $P$ 和 $Q$ 做 All-Reduce，通信量从 $O(mn)$ 暴降到 $O\bigl(r(m+n)\bigr)$；
   - 因为幂迭代只涉及普通的矩阵乘法，在 GPU Tensor Core 上极快，避免了昂贵的 SVD 分解。

### 深度学习低秩应用总对照表

| 应用方案 | 对谁做低秩？ | 核心数学技巧 | 主要节省的资源 | 核心代价 / 权衡 |
| --- | --- | --- | --- | --- |
| **朴素权重 SVD** | 线性层权重 $W$ | 截断 SVD 拆两层 | 参数量、推理 FLOPs | 忽略激活离群通道，LLM 掉点快 |
| **SVD-LLM / ASVD** | 白化后权重 $WS$ | Cholesky 白化 + 截断 SVD + $S^{-1}$ 吸收 | 参数量、推理 FLOPs | 需要少量校准数据估计 $X^\top X$ |
| **LoRA / DoRA** | 微调权重增量 $\Delta W$ | 冻结 $W_0$ + $A$ 随机 $B$ 零初始化 + 推理合并 | 微调显存、存储多份适配器 | 固定低秩子空间，预训练表达受限 |
| **DeepSeek MLA** | 多头键值映射 $W^K, W^V$ | 共享潜在向量 $\mathbf{c}^{KV}$ + 矩阵吸收 + 解耦 RoPE | 推理 KV Cache 显存与访存带宽 | 架构需预训练期原生设计，实现较复杂 |
| **GaLore** | 训练梯度 $G_t$ | 周期性 SVD 基 $P_t$ + 低秩空间跑 Adam | 优化器状态显存（$M, V$） | 周期 SVD 有少量开销，需调刷新周期 $T$ |
| **PowerSGD** | 跨卡同步梯度 $G$ | 热启动幂迭代 + 误差反馈 | 多机分布式 All-Reduce 通信量 | 极小秩下可能略微影响收敛速度 |
| **Linformer** | 注意力矩阵 $P \in \mathbb{R}^{N \times N}$ | 序列维度低秩投影 $E K, F V$ | 长序列自注意力时间与显存 | 难以直接做因果掩码自回归解码 |

---

## Python（NumPy）实战验算

下面给出一段自包含的 Python 代码（仅依赖 `numpy`），一次验算本文的四个核心结论：
1. 核对前文手算的 $2 \times 3$ 矩阵 SVD、秩-1 截断误差与能量保留率；
2. 验证 Eckart-Young-Mirsky 定理（截断 SVD 的谱范数与 F-范数误差严格优于随机低秩近似）；
3. 对比**朴素权重 SVD** 与 **激活感知白化 SVD（SVD-LLM 原理）** 在存在离群激活通道时的输出误差；
4. 验证 **MLA 矩阵吸收** 与显式解压计算的数值严格等价性。

```python
import numpy as np


def verify_hand_svd() -> None:
    """1. 核对前文 2x3 矩阵的手算 SVD 与截断误差。"""
    A = np.array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    assert np.allclose(s, [5.0, 3.0]), f"奇异值不符: {s}"

    # 秩-1 截断近似 A_1 = sigma_1 * u_1 * v_1^T
    A1 = s[0] * np.outer(U[:, 0], Vt[0, :])
    spec_err = np.linalg.norm(A - A1, ord=2)
    frob_err = np.linalg.norm(A - A1, ord="fro")
    energy_ratio = (s[0] ** 2) / np.sum(s ** 2)

    assert np.isclose(spec_err, 3.0)
    assert np.isclose(frob_err, 3.0)
    print(f"[1. 手算 SVD] s = {np.round(s, 4)}, ||A-A1||_2 = {spec_err:.4f}, "
          f"||A-A1||_F = {frob_err:.4f}, 能量保留 = {energy_ratio:.2%}")


def verify_activation_aware_svd() -> None:
    """2. 对比朴素截断 SVD 与激活感知白化 SVD（对齐 PyTorch nn.Linear 形状）。"""
    rng = np.random.default_rng(42)
    d_out, d_in, n_samples, rank = 64, 64, 256, 8

    # PyTorch nn.Linear(d_in, d_out).weight 形状为 (d_out, d_in)
    W = rng.standard_normal((d_out, d_in)) * 0.1
    # 批量行样本 X 形状为 (n_samples, d_in)，模拟前 4 个离群激活通道（放大 20 倍）
    scales = np.ones(d_in)
    scales[:4] = 20.0
    X = rng.standard_normal((n_samples, d_in)) * scales[None, :]
    Y_ref = X @ W.T  # 批量前向 Y = X W^T，形状 (n_samples, d_out)

    # 方案 A：朴素截断 SVD，最小化 ||W - W_hat||_F
    U_w, s_w, Vt_w = np.linalg.svd(W, full_matrices=False)
    W_naive = (U_w[:, :rank] * s_w[:rank]) @ Vt_w[:rank, :]
    Y_naive = X @ W_naive.T

    # 方案 B：白化截断 SVD，严格最小化批量输出误差 ||X W^T - X W_hat^T||_F
    cov = X.T @ X + 1e-8 * np.eye(d_in)  # (d_in, d_in)
    S = np.linalg.cholesky(cov)          # cov = S @ S.T
    WS = W @ S
    U_ws, s_ws, Vt_ws = np.linalg.svd(WS, full_matrices=False)
    # 拆成两个 PyTorch nn.Linear 权重：W1 (rank, d_in) 与 W2 (d_out, rank)
    sqrt_s = np.sqrt(s_ws[:rank])
    W2 = U_ws[:, :rank] * sqrt_s[None, :]
    W1 = (sqrt_s[:, None] * Vt_ws[:rank, :]) @ np.linalg.inv(S)
    W_aware = W2 @ W1
    Y_aware = (X @ W1.T) @ W2.T          # 等价于 X @ W_aware.T

    naive_w_err = np.linalg.norm(W - W_naive, "fro")
    aware_w_err = np.linalg.norm(W - W_aware, "fro")
    naive_y_err = np.linalg.norm(Y_ref - Y_naive, "fro")
    aware_y_err = np.linalg.norm(Y_ref - Y_aware, "fro")

    # 朴素 SVD 的权重误差必然更小（EYM 定理），但激活感知 SVD 的输出误差远更小！
    assert naive_w_err <= aware_w_err + 1e-9
    assert aware_y_err < naive_y_err
    print(f"[2. 朴素 SVD]     权重误差 = {naive_w_err:.4f}, 输出误差 ||X(W-W_hat)^T||_F = {naive_y_err:.4f}")
    print(f"[2. 激活感知 SVD] 权重误差 = {aware_w_err:.4f}, 输出误差 ||X(W-W_hat)^T||_F = {aware_y_err:.4f}")


def verify_mla_absorption() -> None:
    """3. 验证 DeepSeek MLA 显式解压与矩阵吸收路径的数值严格等价性。"""
    rng = np.random.default_rng(7)
    seq_len, d, d_q, d_c, d_h = 12, 32, 8, 6, 16

    H = rng.standard_normal((seq_len, d))
    W_dq = rng.standard_normal((d_q, d))
    W_uq = rng.standard_normal((d_h, d_q))
    W_dkv = rng.standard_normal((d_c, d))
    W_uk = rng.standard_normal((d_h, d_c))
    W_uv = rng.standard_normal((d_h, d_c))
    W_o = rng.standard_normal((d, d_h))

    def row_softmax(x: np.ndarray) -> np.ndarray:
        shifted = x - x.max(axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / exps.sum(axis=-1, keepdims=True)

    # 低秩潜在表示（KV Cache 仅保存 C_kv）
    C_q = H @ W_dq.T    # (T, d_q)
    C_kv = H @ W_dkv.T  # (T, d_c)

    # 路径 A：显式解压出高维 K 和 V
    Q = C_q @ W_uq.T    # (T, d_h)
    K = C_kv @ W_uk.T   # (T, d_h)
    V = C_kv @ W_uv.T   # (T, d_h)
    attn_std = row_softmax((Q @ K.T) / np.sqrt(d_h))
    out_std = (attn_std @ V) @ W_o.T

    # 路径 B：矩阵吸收——离线合并 W_uk 与 W_uv，全程不构造高维 K, V！
    W_abs_qk = W_uq.T @ W_uk  # (d_q, d_c)
    W_abs_vo = W_o @ W_uv     # (d, d_c)
    attn_abs = row_softmax(((C_q @ W_abs_qk) @ C_kv.T) / np.sqrt(d_h))
    out_abs = (attn_abs @ C_kv) @ W_abs_vo.T

    max_diff = float(np.max(np.abs(out_std - out_abs)))
    assert max_diff < 1e-11, f"矩阵吸收结果偏差过大: {max_diff}"
    print(f"[3. MLA 矩阵吸收] 与显式解压的最大绝对误差 = {max_diff:.2e}（机器精度内等价）")


if __name__ == "__main__":
    verify_hand_svd()
    verify_activation_aware_svd()
    verify_mla_absorption()
```

保存为 `low_rank_demo.py` 后运行：

```shell
python3 low_rank_demo.py
```

你会观察到三个非常直观的现象：
1. 手算的 $2 \times 3$ 矩阵奇异值精确为 $5$ 与 $3$，秩-1 截断的谱范数和 Frobenius 误差均精确等于 $3$；
2. 在存在离群通道的激活数据上，虽然朴素 SVD 确实如 Eckart-Young-Mirsky 定理所言取得了更低的权重误差 $\|W - \hat{W}\|_F$，但白化 SVD 的**真实输出误差 $\|X(W-\hat{W})^\top\|_F$ 会大幅低于朴素 SVD**；
3. MLA 的矩阵吸收路径在完全不构造高维 $K, V$ 的情况下，输出结果与显式解压路径在 $10^{-12}$ 精度下严格一致。

---

## 常见误区与工程实践提醒

最后汇总四条在学习与工程落地低秩分解时最容易踩的坑：

1. **误区一：“低秩”等同于“稀疏”**
   完全是两回事！单位矩阵 $I_n$ 有 $n^2 - n$ 个零，极度稀疏，但它是**满秩**（$\operatorname{rank}(I_n) = n$），根本无法低秩压缩；反之，全 $1$ 矩阵 $\mathbf{1}\mathbf{1}^\top$ 一个零都没有，极度稠密，但它的秩只有 **$1$**！两者分别利用了不同维度的冗余，工业界甚至常把它们结合起来做 **低秩 + 稀疏分解（Robust PCA：$A = L + S$）**。

2. **误区二：“理论 FLOPs 少了，GPU 实际运行就一定更快”**
   把一个 $4096 \times 4096$ 矩阵拆成 $(4096 \times r)$ 和 $(r \times 4096)$ 两个极瘦的小矩阵乘法后，如果 $r$ 特别小（比如 $r=8$）且 Batch Size 很小，GPU 的计算强度（Arithmetic Intensity）会急剧下降，导致 Tensor Core 吃不饱，算子变成**显存带宽受限（Memory-Bound）**，加上多了一次内核启动（Kernel Launch）和中间激活读写，端到端延迟反而可能变慢。这就是为什么 LoRA 推理前强调**重参数化合并**，而线上压缩通常会结合硬件 Roofline 模型选择合理的秩 $r$ 或做算子融合。

3. **误区三：“忘了矩阵乘法结合律，白分解一场”**
   低秩加速的全部红利都来自把 $(UV^\top)\mathbf{x}$ 改写成 $U(V^\top \mathbf{x})$。无论是线性层前向传播，还是 MLA 的矩阵吸收，一旦不小心把低秩因子提前乘回大矩阵再和输入交互，计算复杂度就会立刻退化回 $O(mn)$。

4. **误区四：“一刀切地给模型所有层分配相同的秩 $r$”**
   神经网络不同层的奇异值衰减速度差异巨大：通常靠近输入/输出的层、以及注意力里的 Value/Output 投影层对截断更敏感，而中间某些 FFN 层冗余极高。工程实践中（如 AdaLoRA、SVD-LLM 的混合秩分配），往往会按各层的奇异值谱或重要性得分动态分配不同的秩 $r_l$，在同样的总参数预算下拿到明显更高的精度。

---

## 延伸阅读

- **线性代数基础与四视角**：Gilbert Strang，《Introduction to Linear Algebra》（第 5/6 版）——理解列空间、外积、CR 分解与 SVD 几何直觉的最佳读物。
- **最优低秩近似原论文**：C. Eckart and G. Young, *The approximation of one matrix by another of lower rank*, Psychometrika (1936).
- **随机化 SVD 综述**：N. Halko, P. G. Martinsson, and J. A. Tropp, *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions*, SIAM Review (2011).
- **LoRA 原论文**：E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR (2022), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- **DeepSeek-V2 与 MLA 架构**：DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (2024), [arXiv:2405.04434](https://arxiv.org/abs/2405.04434).
- **GaLore 低秩梯度优化**：J. Zhao et al., *GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection*, ICML (2024), [arXiv:2403.03507](https://arxiv.org/abs/2403.03507).
- **SVD-LLM 激活感知白化压缩**：X. Wang et al., *SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression*, ICLR (2025), [arXiv:2403.07378](https://arxiv.org/abs/2403.07378).
