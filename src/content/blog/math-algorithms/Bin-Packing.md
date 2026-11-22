---
title: 装箱问题
date: 2026-11-22
tags: [装箱问题, 近似算法, 贪心, 动态规划, 线性规划, C++]
summary: 以一维装箱问题为主线，理清它与负载均衡的对偶关系及不可近似下界，演示在线贪心与 FFD、BFD 的装箱过程，介绍近似界、状态压缩 DP、分支定界、构型线性规划与列生成，并给出可运行的 C++17 实现。
---

# 装箱问题

工厂要从标准长度的钢材上切出若干段订单尺寸，云平台要把一群占用不同内存的容器塞进统一规格的物理机，大模型推理服务要把长度不一的请求打包进固定容量的批处理槽位。这些场景剥去外壳，都在问同一个问题：**给定固定容量的箱子和一批大小已知的物品，最少需要多少个箱子才能全部装下？**

这就是组合优化中最基础的问题之一——**一维装箱问题（1D Bin Packing Problem，简称 BPP）**。

如果把视角倒过来：箱子数量固定为 $m$，要求尽量压低每个箱子的最大负载，那就是[负载均衡](/blog/math-algorithms/Load-Balancing)中的 $P \parallel C_{\max}$。两者共享同一核心判定问题，但在近似性质、经典算法与线性规划松弛上却展现出截然不同的结构。

## 阅读路线与问题地图

本文沿着**模型与下界 $\to$ 在线贪心 $\to$ 离线排序 $\to$ 精确求解 $\to$ 线性规划与理论前沿 $\to$ C++17 实现**的顺序展开：

```mermaid
flowchart TD
    A["一维装箱问题 BPP<br>固定容量 C，最小化箱子数 m"] --> B["对偶关系与下界<br>对比负载均衡、3/2 不可近似性、L1/L2 下界"]
    A --> C["在线算法<br>NF、FF、BF、WF 的执行流程和近似界"]
    A --> D["离线启发式<br>FFD、BFD 的执行流程和近似界"]
    C --> E["精确算法<br>O(n·2^n) 状态压缩 DP 与分支定界"]
    D --> E
    E --> F["大规模与近似方案<br>构型 LP、列生成、APTAS 与高维变体"]
    F --> G["工程与代码<br>C++17 完整实现与反例验证"]
```

---

## 模型定义、对偶视角与基本下界

### 形式化定义

在一维装箱问题中，输入包含 $n$ 个物品，第 $i$ 个物品的归一化大小为 $s_i \in (0, 1]$，所有箱子的容量均为 $1$（等价地，若箱子容量为正整数 $C$，物品大小为整数 $w_i \in [1, C]$，只需令 $s_i = w_i / C$）。我们需要将物品集合 $\{1, 2, \dots, n\}$ 划分为若干个互不相交的子集 $B_1 \sqcup B_2 \sqcup \cdots \sqcup B_m$，满足：

$$
\sum_{i \in B_k} s_i \le 1, \qquad \forall k \in \{1, \dots, m\},
$$

并最小化使用的箱子数量 $m$。该输入的最优箱子数记作 $\operatorname{OPT}(I)$，简记为 $\operatorname{OPT}$。

### 与负载均衡的对偶关系

装箱问题与同构并行机调度 $P \parallel C_{\max}$ 互为**对偶优化问题**：

| 维度 | 负载均衡（$P \parallel C_{\max}$） | 装箱问题（1D BPP） |
| --- | --- | --- |
| 固定量 | 箱子（机器）数量 $m$ | 单个箱子容量 $C$（通常归一化为 $1$） |
| 优化目标 | 最小化最大负载 $C_{\max}$ | 最小化箱子数量 $m$ |
| 共同判定问题 | 能否用 $m$ 个容量为 $C$ 的箱子装下所有物品？ | 同左 |
| 经典近似算法 | LPT（最长任务优先） | FFD / BFD（降序首次 / 最佳适应） |
| 绝对近似难度 | 存在 **PTAS**（任意 $(1+\varepsilon)$ 近似） | 不存在近似比 $< 3/2$ 的多项式算法（除非 $\text{P}=\text{NP}$） |

为什么同样共享一个判定问题，负载均衡存在 **PTAS**，而装箱问题却连 $1.49$-绝对近似都做不到？关键在于**目标函数的尺度和容许误差的方式不同**。下面直接给出这个经典证明。

### 计算复杂度与 $3/2$ 不可近似性

一维装箱问题是**强 NP-hard** 的（可由 3-Partition 规约）。即便只考虑**绝对近似比（Absolute Approximation Ratio）**——即要求对所有输入都满足 $A(I) \le r \cdot \operatorname{OPT}(I)$——只要 $\text{P} \neq \text{NP}$，任何多项式时间算法都不可能突破 $3/2$ 的屏障。

**定理（绝对近似下界）**：除非 $\text{P}=\text{NP}$，否则不存在多项式时间算法对所有一维装箱实例保证 $A(I) < \frac{3}{2}\operatorname{OPT}(I)$。

**证明**：考虑 NP-完全问题**划分问题（Partition）**：给定正整数 $a_1, \dots, a_n$，总和 $\sum_{i=1}^n a_i = 2B$，判断是否存在子集 $S$ 使得 $\sum_{i \in S} a_i = B$。

构造对应的装箱实例 $I$：取箱子容量为 $B$（即归一化尺寸 $s_i = a_i / B$，若存在 $a_i > B$ 则 Partition 直接无解）。

- 若 Partition 为 **Yes**，则物品恰好可以装进 $2$ 个箱子，于是 $\operatorname{OPT}(I) = 2$。
- 若 Partition 为 **No**，任何把物品装进 $2$ 个箱子的尝试都要求两箱总重均为 $B$，从而诱导出等分集合，矛盾；因此 $\operatorname{OPT}(I) \ge 3$。

如果存在多项式算法 $A$ 满足绝对近似比 $r < 3/2$，那么当 $\operatorname{OPT}(I) = 2$ 时，必有 $A(I) < \frac{3}{2} \times 2 = 3$，由于 $A(I)$ 是整数，只能输出 $A(I) = 2$；当 $\operatorname{OPT}(I) \ge 3$ 时，必然输出 $A(I) \ge 3$。于是我们仅通过检查 $A(I)$ 是否等于 $2$ 就能在多项式时间内判定 Partition，推导出 $\text{P}=\text{NP}$。$\blacksquare$

正因为这个在 $\operatorname{OPT}=2$ 处卡住的障碍，装箱理论更关注**渐近近似比（Asymptotic Approximation Ratio）**：

$$
R_\infty(A) = \limsup_{k \to \infty} \sup_{\operatorname{OPT}(I) = k} \frac{A(I)}{k},
$$

或者写成加性常数形式 $A(I) \le \alpha \cdot \operatorname{OPT}(I) + \beta$。当把“小规模特例的加性常数”剥离后，装箱问题才重新恢复出丰富的近似结构，甚至存在渐近 PTAS（APTAS）。

### 两个实用的组合下界：$L_1$ 与 $L_2$

在写分支定界或评估启发式方案质量时，我们首先需要快速算出 $\operatorname{OPT}$ 的下界。

1. **体积下界 $L_1$**：每个箱子最多装 $1$ 单位体积，因此

   $$
   \operatorname{OPT}(I) \ge L_1(I) = \left\lceil \sum_{i=1}^n s_i \right\rceil.
   $$

   $L_1$ 可在 $O(n)$ 时间内求出，但它忽略了物品不可拆分导致的“大件独占与碎空间浪费”。例如三个 $0.51$ 的物品总重 $1.53$，$L_1 = 2$，但显然需要 $3$ 个箱子。

2. **Martello–Toth 下界 $L_2$**：固定阈值 $\alpha \in (0, 1/2]$，把大中物品分为三类：
   - $N_1 = \{i : s_i > 1 - \alpha\}$，
   - $N_2 = \{i : 1/2 < s_i \le 1 - \alpha\}$，
   - $N_3 = \{i : \alpha \le s_i \le 1/2\}$。

   在**任意**合法装箱方案中：
   - $N_1 \cup N_2$ 中的物品全都严格大于 $1/2$，互不相容，因此它们各自独占一个箱子，分别占据不相交的箱子集合 $B^{(1)}$ 和 $B^{(2)}$，总数 $|N_1| + |N_2|$。
   - $N_3$ 中的物品大小均不小于 $\alpha$，因此**绝对塞不进**任何 $B^{(1)}$ 箱子（因为 $B^{(1)}$ 剩余容量 $< \alpha$）。
   - 于是 $N_3$ 中的物品只能塞入 $B^{(2)}$ 的剩余空间，或者新开箱子 $B^{(3)}$。而 $B^{(2)}$ 中可供利用的总剩余容量至多为 $\sum_{i \in N_2}(1 - s_i)$。

   由此立刻得到对任意 $\alpha \in (0, 1/2]$ 都成立的下界：

   $$
   \boxed{
   L_2(\alpha) = |N_1| + |N_2| + \max\!\left(0,\; \left\lceil \sum_{i \in N_3} s_i - \sum_{i \in N_2}(1 - s_i) \right\rceil\right).
   }
   $$

   取遍所有可能的断点 $\alpha = s_i \le 1/2$（先排序再用双指针维护即可在 $O(n \log n)$ 内扫完），就得到 $L_2 = \max_{\alpha} L_2(\alpha)$。例如对 $\{0.65, 0.4, 0.4, 0.4\}$，$L_1 = 2$；取 $\alpha = 0.4$，有 $|N_1|=1, |N_2|=0, \sum_{N_3} s_i = 1.2$，直接算出 $L_2(0.4) = 1 + \lceil 1.2 \rceil = 3$，一步追平真实最优解。

---

## 在线算法与贪心策略

在**在线装箱（Online Bin Packing）**模型中，物品按输入顺序逐个到达；算法在看到当前物品 $s_i$ 时，必须立刻决定把它放进哪个已开启的箱子（或新开一个箱子），且**不可反悔、不可提前知道后续物品**。

### 四种经典在线贪心策略

每件物品到达时，都要决定是利用已有箱子的空位，还是开一个新箱子。下面让四种策略各自从零个箱子开始，依次处理同一组物品 $(7, 6, 8, 9, 2, 4, 3)$。每个箱子的容量都是 $10$，按开启顺序记为 $B_1, B_2, \dots$。表中的余量是放完当前物品后的值，$0$ 表示装满。

#### Next Fit（下一适应，NF）

**核心思想是一次只用一只箱子。** 把装箱看成一箱接一箱的过程。能继续装当前箱就继续装，换到下一箱后，上一箱就封起来。这样，每次只需知道手边这只箱子还有多少空位。

1. 第一件物品到达时，开第一个箱子并放进去。
2. 以后每来一件，先看当前箱子的空位。放得下就放进去，扣掉相应的容量。
3. 放不下就封掉当前箱，开一只新箱放这件物品。接下来的物品从这只新箱继续装。

| 到达的物品 | 放进哪个箱子 | 当前箱子的余量 |
| --- | --- | --- |
| $7$ | 开 $B_1$ | $3$ |
| $6$ | $B_1$ 只剩 $3$，封箱并开 $B_2$ | $4$ |
| $8$ | $B_2$ 只剩 $4$，封箱并开 $B_3$ | $2$ |
| $9$ | $B_3$ 只剩 $2$，封箱并开 $B_4$ | $1$ |
| $2$ | $B_4$ 只剩 $1$，封箱并开 $B_5$ | $8$ |
| $4$ | 继续放进 $B_5$ | $4$ |
| $3$ | 继续放进 $B_5$ | $1$ |

第 $5$ 件物品大小为 $2$，其实恰好能填满 $B_3$ 当时留下的空位。NF 已经封掉了 $B_3$，手边的 $B_4$ 又放不下，所以最终用了 $5$ 个箱子。

**需要维护的状态。** 如果只求箱数，记住当前箱子的余量和累计开箱数即可。开新箱时用新箱的余量覆盖旧值，并把箱数加一，所以额外空间为 $O(1)$。

#### First Fit（首次适应，FF）

**核心思想是让先开的箱子先接收新物品。** 所有还有空位的箱子都可以继续用。把它们想成按开箱顺序排成一排，每来一件物品，就从队首找第一个能接住它的箱子。

1. 从 $B_1$ 开始，依次查看每只箱子的余量。碰到第一只放得下的箱子就把物品放进去，并结束本轮查找。
2. 整排箱子都放不下时，在队尾开一只新箱。
3. 下一件物品到达时重新从 $B_1$ 开始。刚才因空位不足被跳过的箱子，可能正好放得下下一件较小的物品。

| 到达的物品 | 放进哪个箱子 | 各箱余量，按开箱顺序 |
| --- | --- | --- |
| $7$ | 还没有箱子，开 $B_1$ | $(3)$ |
| $6$ | $B_1$ 放不下，开 $B_2$ | $(3,4)$ |
| $8$ | 前两箱都放不下，开 $B_3$ | $(3,4,2)$ |
| $9$ | 前三箱都放不下，开 $B_4$ | $(3,4,2,1)$ |
| $2$ | $B_1$ 余 $3$，第一个放得下 | $(1,4,2,1)$ |
| $4$ | 跳过余 $1$ 的 $B_1$，放进 $B_2$ | $(1,0,2,1)$ |
| $3$ | 四只箱子都放不下，开 $B_5$ | $(1,0,2,1,7)$ |

第 $5$ 件物品到达时，$B_3$ 的余量正好是 $2$。FF 看到更早的 $B_1$ 放得下就停了。等最后的 $3$ 到达时，$B_1$ 已经只剩 $1$，于是总共用了 $5$ 个箱子。

**用线段树跳过放不下的箱子。** 线段树按开箱顺序组织箱子。每个叶子代表一个箱子，存它的余量。内部节点覆盖一段连续的箱子，存该段的**最大余量**。这个值回答的是“这一段里有没有一个箱子放得下”，所以只要最大余量小于物品大小，就可以跳过整段。

下图对应放入第 $5$ 件物品之前的四个已开箱子。

```mermaid
flowchart TD
    all["第 1 至 4 箱<br>最大余量 4"] --> firstPair["第 1 至 2 箱<br>最大余量 4"]
    all --> secondPair["第 3 至 4 箱<br>最大余量 2"]
    firstPair --> first["第 1 箱<br>余量 3"]
    firstPair --> second["第 2 箱<br>余量 4"]
    secondPair --> third["第 3 箱<br>余量 2"]
    secondPair --> fourth["第 4 箱<br>余量 1"]
```

1. **从根判断要不要开箱。** 如果连整排箱子的最大余量都不够，就在末尾开一箱并记下它的余量。
2. **优先往左找。** 当前这一段有箱子放得下时，先检查前半段。前半段的最大余量够用就继续往左找，否则转向后半段。这样每次都保留可能包含最早可用箱子的那一半，直到找到对应的叶子。本例放入 $2$ 时，先选第 $1$ 至 $2$ 箱，再选 $B_1$。
3. **沿原路更新。** $B_1$ 放入 $2$ 后余量从 $3$ 变成 $1$，把叶子的值改为 $1$，再从下往上重算相关区间的最大值。下一件 $4$ 到达时，仍先进入第 $1$ 至 $2$ 箱的区间，这次会跳过 $B_1$，找到 $B_2$。

查找和更新各走一条树上的路径，每件物品的处理时间为 $O(\log n)$，其中 $n$ 是物品数。

#### Best Fit（最佳适应，BF）

**核心思想是用刚刚够用的空位。** 如果好几个箱子都放得下，就挑装完后余量最小的一只。这样能先利用一处较紧的空位，把其他较大的空位留给后续物品。

1. 先筛出余量足够的箱子。余量和物品一样大时，放进去刚好填满。
2. 从这些箱子里挑余量最小的一只。例如物品大小为 $2$，有两处空位分别剩 $3$ 和 $4$，就用余 $3$ 的箱子，放完还剩 $1$。
3. 如果没有任何空位放得下，就开一只新箱。

| 到达的物品 | 放进哪个箱子 | 各箱余量，按开箱顺序 |
| --- | --- | --- |
| $7$ | 还没有箱子，开 $B_1$ | $(3)$ |
| $6$ | 最大空位只有 $3$，开 $B_2$ | $(3,4)$ |
| $8$ | 最大空位只有 $4$，开 $B_3$ | $(3,4,2)$ |
| $9$ | 最大空位只有 $4$，开 $B_4$ | $(3,4,2,1)$ |
| $2$ | 可用空位有 $3$、$4$、$2$，选 $B_3$ | $(3,4,0,1)$ |
| $4$ | 只有 $B_2$ 放得下，恰好填满 | $(3,0,0,1)$ |
| $3$ | 只有 $B_1$ 放得下，恰好填满 | $(0,0,0,1)$ |

把 $2$ 放进恰好能装下它的 $B_3$，让 $B_2$ 和 $B_1$ 分别保有 $4$ 和 $3$ 的空位，正好接住最后两件物品。这组输入共用了 $4$ 个箱子。

**用有序多重集合找最小的可用余量。** 把未满的箱子按余量从小到大组织，相同的余量可以对应多个箱子。这样就能按物品大小查找第一个大于或等于它的余量。前四件物品装完后，四个余量按大小排列为 $1,2,3,4$。当 $2$ 到达时，查找到的第一条可用记录就是余量为 $2$ 的 $B_3$。

放入物品后，移除所选箱子的旧余量，剩余空间大于 $0$ 时把新余量插回集合。找不到可用余量时，在开箱放入物品后插入新箱的余量，装满的箱子可以从集合中省去。用平衡搜索树维护这个集合，查找、删除和插入都可以在 $O(\log n)$ 内完成。

#### Worst Fit（最差适应，WF）

**核心思想是先用最空的箱子。** 把当前物品放进去之后，这只箱子留下的余量在所有可行选择中最大。每次放完物品，最空的箱子都可能换成另一只。

1. 在已开的箱子里找余量最大的那只。
2. 如果它能装下当前物品，就放进去并扣掉相应的容量。下一轮按更新后的余量比较。
3. 如果连最空的箱子也放不下，其余箱子同样放不下，这时就开新箱。第一件物品到达时也直接开箱。

| 到达的物品 | 放进哪个箱子 | 各箱余量，按开箱顺序 |
| --- | --- | --- |
| $7$ | 还没有箱子，开 $B_1$ | $(3)$ |
| $6$ | 最大空位只有 $3$，开 $B_2$ | $(3,4)$ |
| $8$ | 最大空位只有 $4$，开 $B_3$ | $(3,4,2)$ |
| $9$ | 最大空位只有 $4$，开 $B_4$ | $(3,4,2,1)$ |
| $2$ | $B_2$ 余 $4$，空位最大 | $(3,2,2,1)$ |
| $4$ | 现在 $B_1$ 最空，也只剩 $3$，开 $B_5$ | $(3,2,2,1,6)$ |
| $3$ | $B_5$ 余 $6$，空位最大 | $(3,2,2,1,3)$ |

放进 $2$ 的那一箱，恰好是上一轮唯一能容下后续物品 $4$ 的箱子。用过这处空位后，$4$ 就只能另开一箱，最终用了 $5$ 个箱子。

**用最大堆实现优先队列。** 每个未满的箱子按余量排优先级，余量最大的箱子在堆顶。物品到达时查看堆顶即可决定是否有箱子放得下。堆顶装得下时，取出这条记录，减掉物品大小，还有余量就放回堆中。开新箱放入物品后，如果还有空位，就将新箱的余量加入堆中。

示例里，$2$ 到达时堆顶是余量为 $4$ 的 $B_2$。把它的余量改成 $2$ 后放回，堆顶就换成余量为 $3$ 的 $B_1$。当 $4$ 到达时，只看新的堆顶就知道要开箱。查看堆顶的时间是 $O(1)$，取出和插入各为 $O(\log n)$。

### 复杂度与近似结论

| 算法 | 时间复杂度 | 额外空间复杂度 | 非空实例的箱数上界 | 渐近近似比 |
| --- | --- | --- | --- | --- |
| NF | $O(n)$ | $O(1)$ | $2\operatorname{OPT}-1$ | $2$ |
| FF（线段树） | $O(n\log n)$ | $O(n)$ | $\lfloor 1.7\operatorname{OPT}\rfloor$ | $1.7$ |
| BF（有序多重集合） | $O(n\log n)$ | $O(n)$ | $\lfloor 1.7\operatorname{OPT}\rfloor$ | $1.7$ |
| WF（最大堆） | $O(n\log n)$ | $O(n)$ | $2\operatorname{OPT}-1$ | $2$ |

FF 若改用线性扫描，最坏时间是 $O(n^2)$。FF 和 BF 的最坏情况界相同，两者在具体输入上各有胜负。 [First Fit 紧界](https://doi.org/10.4230/LIPIcs.STACS.2013.538) · [Best Fit 紧界](https://iti.mff.cuni.cz/series/2013/599.pdf)

确定性在线装箱的最优渐近竞争比至少为 $1.54278$。Advanced Harmonic 的分析给出了约 $1.57829$ 的上界。 [在线装箱下界](https://arxiv.org/abs/1807.05554) · [Advanced Harmonic](https://arxiv.org/abs/1707.01728)

---

## 离线启发式：先排序再装箱（FFD 与 BFD）

### 为什么先放大件

离线装箱在开始前就知道所有物品的大小，可以先决定摆放顺序。**大件需要单个箱子留出足够多的容量，小件通常有更多箱子可选。** 先为大件找位置，再让小件利用留下的空位，可以减少小件过早占用大件所需空间的情况。

例如，箱子容量为 $10$，按 $(4,4,6,6)$ 的顺序使用 FF 或 BF，两个 $4$ 会先放进同一个箱子，后面的两个 $6$ 还要各开一箱。改成降序 $(6,6,4,4)$ 后，两个 $6$ 先各占一箱，各留出 $4$ 的余量。两个 $4$ 再分别填进去，总共用两箱。

### First Fit Decreasing（FFD）

**核心思想是先处理大件，再优先使用较早开启的箱子。** 把物品从大到小排好后，逐件执行 First Fit。每次从第一个箱子开始，遇到第一只余量足够的箱子就放进去。已有箱子都放不下时，才在末尾开新箱。下一件物品仍从第一个箱子开始找。

实现时，可沿用 FF 的**线段树**。每个区间记录其中箱子的最大余量，查找时优先进入还有可用箱子的前半段，找到最早能放下的箱子后更新它的余量。

### Best Fit Decreasing（BFD）

**核心思想是先处理大件，再把每件物品放进刚刚够用的空位。** 按同样的降序逐件执行 Best Fit。每次在放得下的箱子里选余量最小的一只，让较大的空位留给后续物品。已有箱子都放不下时，再开新箱。

实现时，可沿用 BF 的**有序多重集合**。按余量存放各箱的记录，查找第一个至少与当前物品一样大的余量。放入后移除旧记录，有余量就把新记录放回集合。

### 同一组物品逐件装箱

设箱子容量为 $15$，原始输入为 $(2,7,5,2,11,3)$。两种算法都先排成 $(11,7,5,3,2,2)$。前 $3$ 件的放法相同，处理第 $4$ 件时，两只箱子都放得下，选箱规则开始产生不同结果。

| 当前物品 | FFD 的选箱动作 | FFD 各箱余量 | BFD 的选箱动作 | BFD 各箱余量 |
| --- | --- | --- | --- | --- |
| $11$ | 开 $B_1$ | $(4)$ | 开 $B_1$ | $(4)$ |
| $7$ | $B_1$ 放不下，开 $B_2$ | $(4,8)$ | $B_1$ 放不下，开 $B_2$ | $(4,8)$ |
| $5$ | 跳过 $B_1$，放进 $B_2$ | $(4,3)$ | 只有 $B_2$ 放得下 | $(4,3)$ |
| $3$ | $B_1$ 最早开启，放进 $B_1$ | $(1,3)$ | $B_2$ 刚好剩 $3$，填满 $B_2$ | $(4,0)$ |
| $2$ | 放进 $B_2$ | $(1,1)$ | 放进 $B_1$ | $(2,0)$ |
| $2$ | 现有箱子都放不下，开 $B_3$ | $(1,1,13)$ | 填满 $B_1$ | $(0,0)$ |

在这组输入里，FFD 把 $3$ 放进 $B_1$ 后，两个 $2$ 只能有一个装进已有箱子，最终用了三箱。BFD 把 $3$ 放进 $B_2$，给两个 $2$ 留出同一只箱子里的 $4$ 单位空位，最终用了两箱。

### 复杂度与近似结论

用线段树实现 FFD，用平衡搜索树维护 BFD 的有序多重集合时，降序排序需 $O(n\log n)$ 时间，之后每件物品的选箱和余量更新需 $O(\log n)$ 时间。两种算法的总时间都是 $O(n\log n)$，额外空间都是 $O(n)$。

- **绝对近似比均为 $3/2$。** 对任意非空实例，两种算法的箱数都不超过 $\lfloor 3\operatorname{OPT}/2\rfloor$。 [Simchi-Levi（1994），New Worst-Case Results for the Bin-Packing Problem](https://doi.org/10.1002/1520-6750%28199406%2941%3A4%3C579%3A%3AAID-NAV3220410409%3E3.0.CO%3B2-G)
- **渐近近似比均为 $11/9$。** 两种算法都满足箱数上界 $\frac{11}{9}\operatorname{OPT}+4$，且渐近系数 $11/9$ 是紧的。 [Johnson 等（1974），Worst-Case Performance Bounds for Simple One-Dimensional Packing Algorithms，第 3 节](https://mathweb.ucsd.edu/~ronspubs/74_04_one_dimensional_packing.pdf)
- **FFD 的箱数还有更紧的上界。** 对任意实例 $I$，有 $\operatorname{FFD}(I)\le \frac{11}{9}\operatorname{OPT}(I)+\frac{6}{9}$，其中加性常数 $6/9$ 在这个形式下无法再减小。 [Dósa 等（2013），Tight Absolute Bound for First Fit Decreasing Bin-Packing](https://www.sciencedirect.com/science/article/pii/S0304397513006774)

---

## 精确求解：状态压缩 DP 与分支定界

当业务规模不大，或者不允许 $10\%\sim 20\%$ 的额外箱子浪费时，就需要精确求解。

### 状态压缩动态规划（$O(n \cdot 2^n)$）

#### 算法思想

**按 Next Fit 的规则放置物品，用动态规划选择装入顺序。** 每次只往当前箱子里放物品，放不下就封掉它并开新箱。由于整批物品都已知，每一步可以从还没装的物品里任选一件。这样，选箱规则很简单，搜索集中在“下一件拿哪个物品”。

如果逐个尝试所有装入顺序，要走过 $n!$ 种排列。动态规划把**已经装入同一批物品**的路径合并起来，只留下最有利于继续装箱的状态。

#### 状态变量

用位掩码 `mask` 标记已经装入的物品。每件物品对应一位，$1$ 表示已装，$0$ 表示还没装。若从最低位开始依次对应 `A`、`B`、`C`、`D`，那么 `0111` 表示已经装入 `A`、`B`、`C`，接下来还可以选 `D`。

每个 `mask` 对应表中的一格，记录装完这批物品后能得到的最优状态。

$$
\mathrm{dp}[\mathrm{mask}] = (\mathrm{bins},\; \mathrm{used}).
$$

- `bins` 是已开启的箱子总数，包含当前箱。
- `used` 是**当前箱子已经用掉的容量**。箱子容量为 $C$ 时，当前箱子的剩余容量是 $C-\mathrm{used}$。

同一个 `mask` 有多个候选状态时，先选 `bins` 更小的。箱数相同再选 `used` 更小的，因为末箱余量越大，下一件就越容易装进去。这就是按**字典序**比较二元组。

#### 转移与填表示例

1. 对非空输入，先预留一个空箱，将 `dp[0]` 设为 $(1,0)$。此时还没装任何物品。若输入为空，最少箱数为 $0$。
2. 按 `mask` 从小到大处理。对当前状态，依次尝试每个还没装入的物品 $i$。若大小为 $w_i$ 的物品能放进当前箱，就保留箱数、增加末箱用量。否则开新箱，末箱用量从 $w_i$ 开始。

   $$
   \mathrm{candidate} =
   \begin{cases}
   (\mathrm{bins},\; \mathrm{used}+w_i), & \mathrm{used}+w_i \le C, \\
   (\mathrm{bins}+1,\; w_i), & \mathrm{used}+w_i > C.
   \end{cases}
   $$

3. 把第 $i$ 件物品对应的位设成 $1$，得到目标状态的 `mask`。若候选比目标格已有的值更好，或目标格还没填过，就写入候选。目标掩码一定比当前掩码大，可以按这个顺序填完表。所有位都为 $1$ 时，取该状态的 `bins` 作为答案。

设容量为 $10$，物品 `A`、`B`、`C`、`D` 的大小依次为 $6,4,3,5$。要填 `dp[0111]`，可以从已经装好其中两件的三种状态转移过来。

| 之前装好的物品 | 之前的状态 | 下一件 | 放完后的候选状态 |
| --- | --- | --- | --- |
| `0011`，`A` 和 `B` | $(1,10)$ | `C`，大小 $3$ | 第一箱已满，开第二箱，得到 $(2,3)$ |
| `0101`，`A` 和 `C` | $(1,9)$ | `B`，大小 $4$ | 第一箱余 $1$，开第二箱，得到 $(2,4)$ |
| `0110`，`B` 和 `C` | $(1,7)$ | `A`，大小 $6$ | 第一箱余 $3$，开第二箱，得到 $(2,6)$ |

三个候选都是两箱，所以 `dp[0111]` 留下末箱最空的 $(2,3)$。这时还能在第二箱放入大小为 $5$ 的 `D`，用 $(2,8)$ 更新 `dp[1111]`。如果沿着 $(2,6)$ 继续，末箱只余 $4$，就得开第三箱。现在得到的两箱分别装 $6+4$ 和 $3+5$。四件物品总大小为 $18$，一箱装不下，因此最少用两箱。

#### 为什么每个掩码只需保留一个状态

同一个 `mask` 下，后面待装的物品完全相同。取同一件物品继续装，原本较优的状态仍然至少一样好。

- **箱数相同时，末箱更空的状态更有利。** 另一种装法能直接放进去的物品，它也能放进去。两种装法都需要新开箱时，新箱装的都是同一件物品，状态就相同了。
- **箱数较少的状态至多在下一步被追平。** 如果恰好追平，原来箱数较少的那条路径开了新箱，末箱里只有刚放入的物品。另一条路径把同一件物品加进已有的末箱，余量至多与它相同。

这个比较每放一件都成立，所以保留较优状态，就足以继续处理余下的物品。

只使用最后一个箱子也能达到最优箱数。想象把某个最优装箱方案里的物品按箱分组，然后先装完第一组，再装第二组，依次处理。第一组能放进预留的空箱。后续每组如果中途需要开新箱，这一组剩下的物品一定能全部放进新箱，因为**整组本来就装得进一个箱子**。因此每组最多增加一箱。填表时，动态规划会保留与这个顺序同样好或更好的状态，最后就能求出最少箱数。

#### 时间和空间复杂度

每件物品有“已装”和“未装”两种标记，所以共有 $2^n$ 个掩码。每个掩码最多检查 $n$ 件物品，每次转移只做容量判断和状态比较，总时间为 $O(n\cdot 2^n)$。每个掩码只存一个二元组，空间为 $O(2^n)$。例如 $n=20$ 时，已经有 $2^{20}=1\,048\,576$ 个表项。

### 分支定界（Branch and Bound）

当 $n$ 来到 $30 \sim 100$ 以上时，$2^n$ 失效，此时工业界与算法竞赛常用**分支定界法**（如经典的 Martello–Toth MTP 算法思路），其核心依靠四道剪枝：

1. **降序预处理 + 初始上界**：先把物品按大小降序排列（大件尽早触发容量冲突），直接跑一次 FFD 或 BFD 拿到初始上界 $\text{best}$。如果 $\text{best}$ 已经等于 $L_1$ 或 $L_2$ 下界，直接返回最优解，连搜索都不必启动。
2. **对称性破缺（Symmetry Breaking）**：
   - 放一个物品时，如果当前已有多个**剩余容量完全相同**的箱子，只尝试放入其中第一个，跳过其余相同箱子（它们在搜索树上完全同构）。
   - 如果需要新开箱子，只考虑新开**唯一一个**空箱子，不枚举“开在哪个编号的空箱子”。
3. **体积下界剪枝**：记 $\text{suffix}[idx]$ 为尚未放置物品的总体积，$\text{free}$ 为当前已开启各箱子的剩余总容量。即使这些剩余空间能像液体一样被完美填满，未放置物品至少还需 $\max\left(0, \lceil (\text{suffix}[idx] - \text{free}) / C \rceil\right)$ 个新箱子。一旦当前已用箱数加上该额外下界 $\ge \text{best}$，立即回溯。
4. **不可用碎片扣除（进阶）**：如果物品已降序排列，当前最小剩余物品是 $w_{n-1}$，那么任何剩余容量 $< w_{n-1}$ 的箱子已经“彻底死亡”，它的剩余容量应从 $\text{free}$ 中扣除，能把下界推得更紧。

---

## 线性规划松弛、列生成与渐近 PTAS

面对上千种尺寸、上万个件的大规模工业下料（Cutting Stock）与调度问题，分支定界也会超时。这时需要把装箱写进**线性规划（LP）** 的框架。

### 为什么朴素的分配整数规划不好用？

直觉上，我们很容易写出如下整数规划（假设至多开 $n$ 个箱子，$x_{ij} \in \{0,1\}$ 表示物品 $i$ 是否放入箱子 $j$，$y_j \in \{0,1\}$ 表示箱子 $j$ 是否被使用）：

$$
\begin{aligned}
\min \quad & \sum_{j=1}^n y_j \\
\text{s.t.} \quad & \sum_{j=1}^n x_{ij} = 1, && \forall i = 1,\dots,n, \\
& \sum_{i=1}^n s_i x_{ij} \le y_j, && \forall j = 1,\dots,n, \\
& x_{ij}, y_j \in \{0, 1\}.
\end{aligned}
$$

如果把 $0$-$1$ 约束松弛成 $x_{ij}, y_j \in [0, 1]$，这个 LP 松弛有两个致命毛病：
- **极度对称**：箱子 $1 \dots n$ 可以任意置换。
- **整性间隙（Integrality Gap）高达 $2$**：考虑 $n$ 个大小为 $\frac{1}{2} + \varepsilon$ 的物品，显然 $\operatorname{OPT} = n$；但在朴素 LP 中，只需取 $x_{ij} = \frac{1}{n}$、$y_j = \frac{1}{2} + \varepsilon$（对 $n \ge 2$ 有 $y_j \ge x_{ij}$ 且 $\sum_i s_i x_{ij} = \frac{1}{2} + \varepsilon = y_j$），目标值竟然掉到了 $\frac{n}{2} + n\varepsilon \approx \frac{1}{2}\operatorname{OPT}$！LP 松弛退化成了最弱的体积下界 $L_1$。

### 构型线性规划（Configuration LP）与列生成

Gilmore 与 Gomory（1961）彻底重构了建模方式：**不再问“第 $i$ 个物品放进第 $j$ 个箱子”，而是问“每种合法装法（构型 / Pattern）要用多少个箱子”**。

假设输入共有 $k$ 种不同规格的物品，尺寸分别为 $s_1, \dots, s_k$，需求数量分别为 $d_1, \dots, d_k$。定义一个**合法装箱构型** $p$ 为整数向量 $a_p = (a_{1p}, \dots, a_{kp})^\top \in \mathbb{Z}_{\ge 0}^k$，满足：

$$
\sum_{i=1}^k s_i a_{ip} \le 1.
$$

设所有合法构型的集合为 $\mathcal{P}$，决策变量 $x_p \ge 0$ 表示采用构型 $p$ 的箱子数量。于是得到**构型线性规划（Gilmore–Gomory LP）**：

$$
\boxed{
\begin{aligned}
z_{\text{LP}} = \min \quad & \sum_{p \in \mathcal{P}} x_p \\
\text{s.t.} \quad & \sum_{p \in \mathcal{P}} a_{ip} x_p \ge d_i, && \forall i = 1,\dots,k, \\
& x_p \ge 0, && \forall p \in \mathcal{P}.
\end{aligned}
}
$$

这一步重构带来两个惊人的变化：

1. **极紧的松弛下界**：回到刚才 $n$ 个 $\frac{1}{2}+\varepsilon$ 物品的例子，没有任何合法构型能装下两个物品，因此每个构型中 $\sum_i a_{ip} \le 1$，约束求和直接强制 $\sum_p x_p \ge n$，**LP 松弛值瞬间从 $n/2$ 拉回到精确值 $n$**！事实上，装箱问题的构型 LP 长期存在著名的 **MIRUP 猜想（Modified Integer Round-Up Property）**：任意实例是否都满足 $\operatorname{OPT} \le \lceil z_{\text{LP}} \rceil + 1$？（目前仅在少数高维/特殊结构上有极微小的反例构想或对多维推广的否定，一维标准装箱的 MIRUP 仍未发现反例；Hoberg 与 Rothvoss 在 2017 年已从理论上证明 $\operatorname{OPT} \le z_{\text{LP}} + O(\log \operatorname{OPT})$。）

2. **列生成（Column Generation）求解指数级变量**：$\mathcal{P}$ 的大小通常是规格数 $k$ 的指数级，无法全部枚举。列生成的思路是只保留一小部分构型构成**受限主问题（Restricted Master Problem, RMP）**：

```mermaid
flowchart LR
    A["初始构型子集 P'（如每个规格单装）"] --> B["求解 RMP（LP）<br>得到当前对偶价格 π_i ≥ 0"]
    B --> C["定价子问题（Pricing）：求解背包<br>max ∑ π_i a_i  s.t. ∑ s_i a_i ≤ 1"]
    C -->|"最大利润 > 1<br>(检验数 1 - ∑ π_i a_i < 0)"| D["将新构型列 a* 加入 P'"]
    D --> B
    C -->|"最大利润 ≤ 1"| E["无改进列，当前解即为完整构型 LP 的全局最优"]
```

每轮求完 RMP 的线性规划，都会得到每类物品对应的对偶变量（影子价格）$\pi_i \ge 0$。某个未被加入 RMP 的新构型 $p$ 的检验数（Reduced Cost）为：

$$
\bar{c}_p = 1 - \sum_{i=1}^k \pi_i a_{ip}.
$$

寻找能让目标继续下降的新列（$\bar{c}_p < 0$），等价于求解一个**完全背包问题（Unbounded Knapsack）**：

$$
\max_{a \in \mathbb{Z}_{\ge 0}^k} \sum_{i=1}^k \pi_i a_i \qquad \text{s.t.} \qquad \sum_{i=1}^k s_i a_i \le 1.
$$

只要背包最优价值严格大于 $1$，就把这组最优装法作为新的一列塞回主问题；若背包最优价值 $\le 1$，则证明**所有未枚举的指数级构型都已满足最优性条件**，算法终止！拿到分数解 $x_p^*$ 后，用 $\lfloor x_p^* \rfloor$ 先开出整箱，剩余少量零头需求再用 FFD 收尾，工程上往往直接命中或仅差 $1$ 个箱子达到全局最优。

### 渐近 PTAS（APTAS）的核心思想

在理论上，为什么装箱问题能允许对任意固定 $\varepsilon > 0$ 做到 $(1 + \varepsilon)\operatorname{OPT} + O(1)$ 的多项式近似（Fernandez de la Vega & Lueker，1981）？背后是经典的**三步线性分组（Linear Grouping）**：

1. **剥离小物品**：把所有 $s_i \le \varepsilon / 2$ 的小物品先搁置一旁，只对大物品 $I_{\text{large}} = \{s_i > \varepsilon/2\}$ 装箱。等大物品装完，再把小物品用 First Fit 塞进剩余空位；如果塞不下而开了新箱，说明前面所有箱子的负载都已超过 $1 - \varepsilon/2$，总箱数天然被 $\frac{1}{1-\varepsilon/2}\sum s_i \le (1 + \varepsilon)\operatorname{OPT}$ 兜底。
2. **线性分组简化规格**：大物品大小均超过 $\varepsilon/2$，因此全部大物品数量 $n_{\text{large}} < \frac{2}{\varepsilon}\operatorname{OPT}$。把大物品降序排列后，每 $g = \lfloor \varepsilon^2 n_{\text{large}} \rfloor$ 个分成一组（若不足一组说明本来就只有常数个物品），**把每组内所有物品的大小都向上取整到该组的最大元素**（第一组单独装，至多浪费 $g \le \varepsilon \cdot \operatorname{OPT}$ 个箱子）。这样一来，不同规格的大物品种类被压缩到至多 $\lceil 1/\varepsilon^2 \rceil$ 个常数！
3. **常数规格可解**：由于每个大物品 $> \varepsilon/2$，每个箱子至多装 $\lfloor 2/\varepsilon \rfloor$ 个；当物品种类只有 $K = O(1/\varepsilon^2)$ 时，合法构型数也是一个仅依赖 $\varepsilon$ 的常数（多项式时间甚至可直接枚举所有分箱方案或取整构型 LP），从而在多项式时间内得到 $(1 + \varepsilon)\operatorname{OPT} + O(1)$ 的解。

---

## 常见变体与工程应用

真实系统里遇到的装箱问题很少停留在标准的一维标量版，常见拓展包括：

- **多维向量装箱（Vector Bin Packing）**：在云计算与容器编排（如 Kubernetes Pod 调度、Borg/Azure 虚拟机放置）中，机器同时受限于 CPU、内存、网卡带宽和磁盘 IOPS 多个互不替代的维度。此时把多维向量简单相加再做 FFD 会严重失真——一台 CPU 快满但内存空着的机器，不能用剩余内存去抵扣 CPU。工程上常采用 **Dot-Product / L2-Norm 启发式**：在放置或排序时，优先选择**使剩余资源向量与物品需求向量的夹角余弦最大（或剩余各维归一化差值的平方和最小）** 的机器，尽量让各维资源保持均衡消耗，避免“木桶短板”锁死整台宿主机。
- **二维与三维几何装箱（2D / 3D Packing）**：板材切割与物流装柜还需考虑长宽高形状、是否允许 $90^\circ$ 旋转，以及玻璃/木板加工特有的**一刀切约束（Guillotine Cut）**（每次切割必须贯穿整块矩形）。二维离线常用 **NFDH / FFDH（货架算法）** 或 **Skyline / MaxRects（天际线 / 最大空闲矩形）**。
- **LLM 推理中的变长请求打包（Sequence Packing）**：训练与推理阶段把多个短 prompt 拼接（pack）进固定 `max_seq_len` 的微批次中，或将不同长度请求的 KV-Cache 块安排进有限的显存容量池，本质上也是带动态到达或离线批处理的装箱问题——减少填充（padding）带来的空洞浪费，直接对应减小装箱后的箱子总数。

---

## 完整 C++17 实现与验证

下面给出完整、无第三方依赖的 C++17 代码，包含：
- **Next Fit**（$O(n)$）、**First Fit**（基于迭代线段树的 $O(n \log n)$ 实现）、**Best Fit**（`std::multiset` $O(n \log n)$）、**Worst Fit**（最大堆 $O(n \log n)$）；
- 离线 **FFD** 与 **BFD**；
- 精确求解器：**$O(n \cdot 2^n)$ 状态压缩 DP** 与 **带对称性剪枝和体积下界的分支定界法**；
- `main()` 用交替序列、FF 与 BF 各有胜负的输入、FFD 次优实例和一般混合实例来验证实现。

```cpp
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

using Weight = std::int64_t;

/** @brief 校验装箱输入合法性，并检查总重量是否超过 int64_t 范围。 */
void validate_input(const std::vector<Weight>& items, Weight capacity) {
    if (capacity <= 0) {
        throw std::invalid_argument("箱子容量必须为正整数");
    }
    Weight sum = 0;
    for (Weight w : items) {
        if (w <= 0 || w > capacity) {
            throw std::invalid_argument("物品大小必须满足 0 < w <= capacity");
        }
        if (sum > std::numeric_limits<Weight>::max() - w) {
            throw std::overflow_error("物品总重量超过 int64_t 表示范围");
        }
        sum += w;
    }
}

/** @brief 下一适应（Next Fit）：O(n) 时间，O(1) 额外空间。 */
std::size_t next_fit(const std::vector<Weight>& items, Weight capacity) {
    validate_input(items, capacity);
    if (items.empty()) return 0;

    std::size_t bins = 1;
    Weight rem = capacity;
    for (Weight w : items) {
        if (rem >= w) {
            rem -= w;
        } else {
            ++bins;
            rem = capacity - w;
        }
    }
    return bins;
}

/**
 * @brief 首次适应（First Fit）：利用维护区间最大剩余容量的线段树实现 O(n log n)。
 * 未开启的箱子叶子值保持为 0，因为 w > 0，树上查找自然跳过未开启箱子。
 */
std::size_t first_fit(const std::vector<Weight>& items, Weight capacity) {
    validate_input(items, capacity);
    const std::size_t n = items.size();
    if (n == 0) return 0;

    std::size_t pow2 = 1;
    while (pow2 < n) pow2 <<= 1;
    std::vector<Weight> seg(2 * pow2, 0);

    auto update_leaf = [&](std::size_t idx, Weight val) {
        std::size_t pos = pow2 + idx;
        seg[pos] = val;
        for (pos >>= 1; pos >= 1; pos >>= 1) {
            seg[pos] = std::max(seg[2 * pos], seg[2 * pos + 1]);
        }
    };

    std::size_t bins = 0;
    for (Weight w : items) {
        if (seg[1] < w) {
            update_leaf(bins, capacity - w);
            ++bins;
        } else {
            std::size_t node = 1;
            while (node < pow2) {
                if (seg[2 * node] >= w) {
                    node = 2 * node;
                } else {
                    node = 2 * node + 1;
                }
            }
            const std::size_t idx = node - pow2;
            update_leaf(idx, seg[node] - w);
        }
    }
    return bins;
}

/** @brief 最佳适应（Best Fit）：使用 std::multiset 在 O(n log n) 内找最小可行剩余容量。 */
std::size_t best_fit(const std::vector<Weight>& items, Weight capacity) {
    validate_input(items, capacity);
    if (items.empty()) return 0;

    std::multiset<Weight> rems;
    std::size_t bins = 0;
    for (Weight w : items) {
        auto it = rems.lower_bound(w);
        if (it == rems.end()) {
            ++bins;
            if (capacity - w > 0) {
                rems.insert(capacity - w);
            }
        } else {
            const Weight left = *it - w;
            rems.erase(it);
            if (left > 0) {
                rems.insert(left);
            }
        }
    }
    return bins;
}

/** @brief 最差适应（Worst Fit）：使用最大堆在 O(n log n) 内找最大剩余容量。 */
std::size_t worst_fit(const std::vector<Weight>& items, Weight capacity) {
    validate_input(items, capacity);
    if (items.empty()) return 0;

    std::priority_queue<Weight> pq;
    std::size_t bins = 0;
    for (Weight w : items) {
        if (pq.empty() || pq.top() < w) {
            ++bins;
            if (capacity - w > 0) {
                pq.push(capacity - w);
            }
        } else {
            const Weight left = pq.top() - w;
            pq.pop();
            if (left > 0) {
                pq.push(left);
            }
        }
    }
    return bins;
}

/** @brief 首次适应递减（FFD）：降序排序后执行 First Fit，时间复杂度 O(n log n)。 */
std::size_t first_fit_decreasing(std::vector<Weight> items, Weight capacity) {
    validate_input(items, capacity);
    std::sort(items.begin(), items.end(), std::greater<Weight>{});
    return first_fit(items, capacity);
}

/** @brief 最佳适应递减（BFD）：降序排序后执行 Best Fit，时间复杂度 O(n log n)。 */
std::size_t best_fit_decreasing(std::vector<Weight> items, Weight capacity) {
    validate_input(items, capacity);
    std::sort(items.begin(), items.end(), std::greater<Weight>{});
    return best_fit(items, capacity);
}

/**
 * @brief 状态压缩 DP 精确求解：状态 (bins, used) 按字典序最小化，复杂度 O(n * 2^n)。
 * @throws std::invalid_argument 当物品数超过 20 时拒绝指数级分配。
 */
std::size_t exact_bitmask_dp(const std::vector<Weight>& items, Weight capacity) {
    validate_input(items, capacity);
    const std::size_t n = items.size();
    if (n == 0) return 0;
    if (n > 20) {
        throw std::invalid_argument("状态压缩 DP 仅建议用于 n <= 20 的输入");
    }

    const std::size_t total_masks = std::size_t{1} << n;
    const std::pair<std::size_t, Weight> inf{n + 1, capacity + 1};
    std::vector<std::pair<std::size_t, Weight>> dp(total_masks, inf);
    dp[0] = {1, 0};

    for (std::size_t mask = 0; mask < total_masks; ++mask) {
        auto [bins, used] = dp[mask];
        if (bins > n) continue;
        for (std::size_t i = 0; i < n; ++i) {
            if (mask & (std::size_t{1} << i)) continue;
            const std::size_t next_mask = mask | (std::size_t{1} << i);
            const auto cand = (used + items[i] <= capacity)
                                  ? std::pair<std::size_t, Weight>{bins, used + items[i]}
                                  : std::pair<std::size_t, Weight>{bins + 1, items[i]};
            if (cand < dp[next_mask]) {
                dp[next_mask] = cand;
            }
        }
    }
    return dp[total_masks - 1].first;
}

/**
 * @brief 分支定界精确求解：以 FFD 为初始上界，结合体积下界剪枝与同构箱子跳过策略。
 */
std::size_t exact_branch_and_bound(std::vector<Weight> items, Weight capacity) {
    validate_input(items, capacity);
    const std::size_t n = items.size();
    if (n == 0) return 0;

    std::sort(items.begin(), items.end(), std::greater<Weight>{});
    std::size_t best = first_fit(items, capacity);

    std::vector<Weight> suffix_sum(n + 1, 0);
    for (std::size_t i = n; i-- > 0;) {
        suffix_sum[i] = suffix_sum[i + 1] + items[i];
    }

    const std::size_t volume_lb = static_cast<std::size_t>(
        (suffix_sum[0] + capacity - 1) / capacity);
    if (best == volume_lb) {
        return best;
    }

    std::vector<Weight> bin_rems;
    bin_rems.reserve(best);

    auto dfs = [&](auto& self, std::size_t idx, Weight free_in_opened) -> void {
        if (idx == n) {
            best = std::min(best, bin_rems.size());
            return;
        }
        const std::size_t used_bins = bin_rems.size();
        const Weight rem_need = suffix_sum[idx] - free_in_opened;
        if (rem_need > 0) {
            const std::size_t extra = static_cast<std::size_t>(
                (rem_need + capacity - 1) / capacity);
            if (used_bins + extra >= best) return;
        } else if (used_bins >= best) {
            return;
        }

        const Weight w = items[idx];
        for (std::size_t b = 0; b < used_bins; ++b) {
            if (bin_rems[b] < w) continue;
            bool duplicate = false;
            for (std::size_t prev = 0; prev < b; ++prev) {
                if (bin_rems[prev] == bin_rems[b]) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;

            bin_rems[b] -= w;
            self(self, idx + 1, free_in_opened - w);
            bin_rems[b] += w;
        }

        if (used_bins + 1 < best) {
            bin_rems.push_back(capacity - w);
            self(self, idx + 1, free_in_opened + (capacity - w));
            bin_rems.pop_back();
        }
    };

    dfs(dfs, 0, 0);
    return best;
}

int main() {
    // 1. 验证 NF 与 WF 在交替序列上的 2 倍渐近劣势
    {
        const Weight cap = 100;
        std::vector<Weight> seq;
        for (int i = 0; i < 10; ++i) {
            seq.push_back(50);
            seq.push_back(2);
        }
        assert(next_fit(seq, cap) == 10);
        assert(worst_fit(seq, cap) == 10);
        assert(first_fit(seq, cap) == 6);
        assert(best_fit(seq, cap) == 6);
        assert(exact_branch_and_bound(seq, cap) == 6);
    }

    // 2. 验证 FF 与 BF 互有胜负的最小反例
    {
        const Weight cap = 10;
        const std::vector<Weight> ff_wins{5, 6, 3, 2, 4, 7};
        assert(first_fit(ff_wins, cap) == 3);
        assert(best_fit(ff_wins, cap) == 4);

        const std::vector<Weight> bf_wins{5, 6, 4, 5};
        assert(best_fit(bf_wins, cap) == 2);
        assert(first_fit(bf_wins, cap) == 3);
    }

    // 3. 验证 FFD / BFD 非最优的 6 物品经典反例 (OPT = 2, FFD = 3)
    {
        const Weight cap = 10;
        const std::vector<Weight> ffd_subopt{5, 4, 4, 3, 2, 2};
        assert(first_fit_decreasing(ffd_subopt, cap) == 3);
        assert(best_fit_decreasing(ffd_subopt, cap) == 3);
        assert(exact_bitmask_dp(ffd_subopt, cap) == 2);
        assert(exact_branch_and_bound(ffd_subopt, cap) == 2);
    }

    // 4. 一般混合实例对比
    {
        const Weight cap = 15;
        const std::vector<Weight> sample{9, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1};
        const auto dp_ans = exact_bitmask_dp(sample, cap);
        const auto bb_ans = exact_branch_and_bound(sample, cap);
        const auto ffd_ans = first_fit_decreasing(sample, cap);
        assert(dp_ans == bb_ans);
        assert(dp_ans == 4);
        assert(ffd_ans >= dp_ans);
        std::cout << "sample: OPT = " << dp_ans
                  << ", FFD = " << ffd_ans
                  << ", NF = " << next_fit(sample, cap) << '\n';
    }

    std::cout << "All assertions passed.\n";
    return 0;
}
```

将代码保存为 `bin_packing.cpp`，使用 C++17 编译运行：

```shell
g++ -std=c++17 -O2 -Wall -Wextra bin_packing.cpp -o bin_packing
./bin_packing
```

预期输出：

```text
sample: OPT = 4, FFD = 4, NF = 5
All assertions passed.
```
