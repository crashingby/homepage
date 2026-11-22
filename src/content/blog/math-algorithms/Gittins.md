---
title: Gittins 策略：从直觉入门到探索决策与任务调度
date: 2026-11-13
tags: [Gittins, 概率基础, 多臂老虎机, 贝叶斯决策, 调度算法, 排队论, C++]
summary: 从生活直觉与零基础概率出发，逐步揭示“边试边看、及时止损”的决策智慧，解释 Gittins 指数的定价逻辑与计算方法，并将其迁移到未知耗时任务调度与 LLM 推理等工程场景，附完整可运行的 C++ 实现。
---

# Gittins 策略：从直觉入门到探索决策与任务调度

从经典算法开始学习，可以先阅读[FCFS、SJF、SRTF 的数学分析](/blog/math-algorithms/Classical-Scheduling)；其开头介绍任务模型、周转、等待和首次响应。本篇进一步讨论任务长度未知时，怎样利用分布和试运行的信息。

## 引言：为什么“平均数”会骗人？

想象你正在一家陌生的餐厅点菜，或者正面对两个待处理的任务。我们先看一个更具体的电脑任务难题：

假设处理器面前有两项任务，一次只能运行一个，且随时可以暂停切换：

- **任务 A（稳妥型）**：确定需要运行 **4 秒** 才能完成。
- **任务 B（抽奖型）**：有 **90%** 的概率只需 **1 秒** 就能搞定，但有 **10%** 的概率是个大工程，需要整整 **100 秒**。

如果你是调度员，你会先运行谁？

如果只看“平均耗时”，大多数人会算出：

- 任务 A 平均耗时：**4 秒**。
- 任务 B 平均耗时：$0.9 \times 1 + 0.1 \times 100 = \mathbf{10.9\text{ 秒}}$。

按“短任务优先”的常识，似乎应该先做 A。但只要稍微转个念头，你就会发现一个更聪明的玩法：**先给任务 B 试跑 1 秒！**

- 如果 1 秒后 B 完成了（90% 的概率会发生），我们只花了 1 秒就送走了一个任务，再安心做 A；
- 如果 1 秒后 B **还没完成**（10% 的概率），我们瞬间就看穿了它的底牌——它一定是那个 100 秒的大工程！此时立刻暂停 B，转头先把 4 秒的 A 做完，最后再回来慢慢磨 B。

这个小例子藏着 **Gittins 策略（Gittins Index Policy）** 最核心的灵魂：

> **一次行动不仅能推进工作，还能帮我们“探明情报”；拿到新情报后，我们随时可以“及时止损”并重新选择。**

传统的决策往往把每个选项看成“一锤子买卖”（一旦选了就必须硬着头皮做完），因此只能盯着死板的平均值；而 Gittins 策略把“**中途反悔与调整的权利**”也算进了价值里。

哪怕你之前没有接触过概率论或排队论，也不用担心。本文将从最基础的加权平均和生活直觉出发，带你一步步搭起整座大厦。阅读路线如下：

```mermaid
flowchart TD
    A["建立直觉<br>探索、利用与“及时止损”的价值"] --> B["最小数学工具<br>把不确定性写成可计算的表格"]
    B --> C["经典决策问题<br>多臂老虎机与“试用期”定价"]
    C --> D["算清分数<br>手算下界与动态规划求指数"]
    D --> E["迁移到任务调度<br>未知耗时任务，先运行谁？"]
    E --> F["工程落地与对比<br>C++ 实现、算法对比与 LLM 推理"]
```

---

## 建立直觉——行动的两种价值

在进入任何公式之前，我们先用生活中随处可见的场景，把决策里的核心矛盾看清楚。

### 拿确定收益，还是花时间探路？

假设你运营着一个网站，手头有两个按钮样式：

- **老样式 A**：已经展示过一万次，大家都很熟悉，平均每 100 个人里有 52 个人会点击（点击率 $52\%$）。
- **新样式 B**：刚设计出来，还没人见过。它可能是个爆款（点击率 $80\%$），也可能很糟糕（点击率 $20\%$）。

每当一位新访客打开网页，你只能展示其中一个样式。点击记作收益 1，未点击记作收益 0。这时你面临两种选择：

- **利用（Exploitation）**：直接展示当前看起来最好的老样式 A，稳稳赚取眼前的点击。
- **探索（Exploration）**：展示新样式 B，哪怕它眼下可能不如 A，但通过观察访客反应，你能摸清它的真实水平。

**探索的价值来自未来**：如果试了几次发现 B 确实是爆款，后面成千上万次展示都能跟着沾光；如果发现 B 很差，赶紧停掉换回 A，损失也有限。反过来，如果网站明天就要关停了（未来没多少机会了），那现在花精力探索就毫无意义。

### 什么是“指数”，什么是“策略”？

面对一堆摸不透的选项（比如几十个新按钮，或者队列里几百个不知道跑多久的程序），如果每次都要把所有组合放在一起算一遍，大脑和计算机都会死机。

Gittins 策略用了一个极其优雅的拆解方法——**独立打分**：

- **指数（Index）**：单独看某一个选项，综合它“眼前的甜头”和“试探之后再调整的潜力”，算出的一个**公平优先级分数**。
- **策略（Policy）**：拿到所有选项的分数后，每一步该怎么行动的规则。

Gittins 策略的运行流程只有短短四步：

1. 根据每个选项当前掌握的信息，各自算出它的 Gittins 指数。
2. 挑出**指数最高**的那个选项，执行一步。
3. 观察刚才这一步的结果，更新这个选项的信息（其他没被选中的选项信息不变）。
4. 回到第一步，重新比较。

接下来我们要解决的唯一核心问题就是：**第一步里的那个“综合分数”，到底该怎么算才公平？**

---

## 最小数学工具——把不确定性写成可计算的表

为了给“试探”定价，我们只需要掌握四个最基础的概率概念。我们完全用“切蛋糕”和“数人数”的方式来理解它们。

### 概率分布与期望：按比例加权的平均值

用 $S$ 表示一个任务从开始到结束需要的总时间。在任务跑完之前，我们不知道它的具体时间，只知道历史统计规律。这种“结果还不确定、但知道每种可能性的大小”的数值，叫作**随机变量**。

假设我们统计了 100 个同类历史任务，发现它们的耗时分布如下：

| 总服务时间 $S$ | 概率（占总数的比例） | 用 100 个任务来直观想象 |
| --- | --- | --- |
| 1 秒 | $0.5$ ($50\%$) | 约 50 个是这种短任务 |
| 4 秒 | $0.3$ ($30\%$) | 约 30 个是这种中等任务 |
| 10 秒 | $0.2$ ($20\%$) | 约 20 个是这种长任务 |

- **事件与概率**：比如“任务刚好需要 4 秒”就是一个**事件**，记作 $\Pr(S=4)=0.3$（$\Pr$ 就是 Probability 概率的缩写）。所有可能性的概率加起来必须等于 $1$（$100\%$）。如果要算“4 秒内完成”，就把 1 秒和 4 秒的比例相加：$\Pr(S \le 4) = 0.5 + 0.3 = 0.8$。
- **期望（Expectation）**：就是按概率加权的平均值，用符号 $\mathbb{E}$ 表示。这 100 个任务的总耗时大约是 $50\times 1 + 30\times 4 + 20\times 10 = 370$ 秒，平均每个任务耗时：

$$
\mathbb{E}[S] = 0.5 \times 1 + 0.3 \times 4 + 0.2 \times 10 = 3.7\ \text{秒}.
$$

> **一个小技巧**：如果一件事的结果只有“成功（记 1 分）”和“失败（记 0 分）”，且成功概率为 $p$，那么它的期望得分就是 $p \times 1 + (1-p) \times 0 = p$。也就是说，**0/1 事件的期望收益，就等于它成功的概率**。

### 条件概率：拿到新情报后，划掉不可能的选项

现在，把上面那个任务放进处理器跑了 **2 秒**，结果它**还没结束**。我们获得了一条新情报：$S > 2$。

这意味着什么？原来占 $50\%$ 的“1 秒短任务”已经被彻底排除了！剩下的候选人只剩两类：

- 4 秒任务（原本占总体的 $0.3$）
- 10 秒任务（原本占总体的 $0.2$）

这两类加起来只占原本总体的 $0.3 + 0.2 = 0.5$。既然已知任务一定落在它们中间，我们就把这 $0.5$ 重新当作“新的 $100\%$”，按比例放大：

$$
\Pr(S=4 \mid S>2) = \frac{0.3}{0.5} = 0.6,
\qquad
\Pr(S=10 \mid S>2) = \frac{0.2}{0.5} = 0.4.
$$

公式里的竖线 $\mid$ 读作“**在……已经成立的条件下**”。这就是**条件概率**：**先剔除与事实不符的情况，再把剩下的比例重新归一化。**

此时，4 秒任务还剩 $4-2=2$ 秒，10 秒任务还剩 $10-2=8$ 秒。所以它**剩余时间**的期望是：

$$
\mathbb{E}[S-2 \mid S>2] = 0.6 \times 2 + 0.4 \times 8 = 4.4\ \text{秒}.
$$

你看，本来平均只需要 $3.7$ 秒的任务，跑了 $2$ 秒没结束，剩余平均时间反而涨到了 $4.4$ 秒！**永远要先根据新情报更新概率，再去算新的平均值。**

### 用“状态”记住情报，用“贝叶斯”更新猜测

如果一个系统只要看一眼当前的几个关键数字，就足以预测未来，而不需要翻看冗长的历史流水账，我们就把这几个关键数字叫作**状态（State）**（拥有这种性质的模型称为**马尔可夫模型**）。

- 在任务调度中，状态就是“任务类型”加上“已经实际跑了多久”（记作**已获服务量** $a$）。注意：在队列里干等 20 秒不算 $a$，真正占着 CPU 跑了 2 秒才算 $a=2$。
- 在按钮点击实验中，状态就是“目前为止累计观察到了多少次点击、多少次未点击”。

那么，在按钮实验里，看到一次点击后，我们怎么更新对按钮好坏的判断呢？这就是著名的**贝叶斯更新（Bayesian Update）**。我们用“1000 次假想实验”来手算一遍，彻底告别死记硬背：

假设仓库里有一批新按钮，一半是“一般款”（点击率 $20\%$），一半是“爆款”（点击率 $80\%$）。你盲抽了一个出来测试。我们想象把“盲抽一个按钮并展示 1 次”重复 1000 遍：

| 抽中的按钮类型 | 1000 次中大约抽中几次 | 该类型的点击率 | 最终产生“点击”的次数 |
| --- | --- | --- | --- |
| 一般款 | 500 次 | $20\%$ | $500 \times 20\% = 100$ 次 |
| 爆款 | 500 次 | $80\%$ | $500 \times 80\% = 400$ 次 |

现在，你在真实测试中展示了一次，**果然发生了点击！**
这意味着你的结果一定落在最后一列的 $100 + 400 = 500$ 次点击当中。在这 500 次点击里，有 400 次都来自“爆款”！所以，它是爆款的概率瞬间从最初的 $50\%$ 飙升到了：

$$
\Pr(\text{爆款} \mid \text{发生点击}) = \frac{400}{100 + 400} = \frac{0.5 \times 0.8}{0.5 \times 0.2 + 0.5 \times 0.8} = 80\%.
$$

观察前的猜测（$50\%$）叫**先验（Prior）**，看到结果后的新判断（$80\%$）叫**后验（Posterior）**。如果你想进一步预测下一位访客点击的概率，只需把更新后的类型概率加权：$20\% \times 20\% + 80\% \times 80\% = 68\%$。

### Beta 分布：用两个计数器管理连续概率

现实中按钮的真实点击率 $p$ 可能是 $0$ 到 $1$ 之间的任意小数（比如 $0.37$ 或 $0.61$），不止“一般”和“爆款”两档。数学家为我们准备了一个极其顺手的记账工具——**Beta 分布**，记作 $p \sim \operatorname{Beta}(\alpha, \beta)$（$\sim$ 读作“服从”）。

你不需要推导它的微积分公式，只需把 $\alpha$ 和 $\beta$ 当成**两个计数器**：

- $\alpha$：支持“会点击”的累计票数（初始通常设为 $1$）。
- $\beta$：支持“不点击”的累计票数（初始通常设为 $1$）。

它的三条操作规则简单到令人愉悦：

| 场景 | 操作规则 |
| --- | --- |
| 预测下一次点击的概率 | $\dfrac{\alpha}{\alpha + \beta}$ |
| 观察到一次**点击** | $(\alpha, \beta) \to (\alpha + 1, \beta)$ |
| 观察到一次**未点击** | $(\alpha, \beta) \to (\alpha, \beta + 1)$ |

比如，新按钮刚上线时一无所知，记为 $\operatorname{Beta}(1,1)$，预测点击率是 $1/(1+1)=0.5$。测了 4 个人，有 3 个人点了、1 个人没点，状态就更新为 $\operatorname{Beta}(4,2)$，预测点击率变成 $4/6 \approx 0.67$。

更重要的是，**这两个数字还记住了“把握有多大”**：$\operatorname{Beta}(2,2)$ 和 $\operatorname{Beta}(20,20)$ 的预测点击率都是 $0.5$，但后者已经测了近 40 个人，结果非常稳；前者才测了 2 个人，未来变数还很大——而变数，正是探索价值的来源。

---

## 经典决策问题——多臂老虎机与“试用期”定价

有了上面的记账工具，我们正式走进 Gittins 解决的第一个经典问题：**多臂老虎机（Multi-Armed Bandit）**。

名字源于赌场里一排拉杆老虎机。每台机器（称为一个**臂，arm**）吐钱的概率不同且未知。每一轮你只能选一台拉一下，拿到收益 $R_t$（比如 1 元或 0 元），并更新对这台机器的认知。

### 用“折扣因子”衡量你有多在乎未来

今天的 1 块钱和十年后的 1 块钱，分量不同。我们引入一个 **折扣因子 $\delta$**（$0 < \delta < 1$，比如 $\delta = 0.9$）：

- 当前这一轮拿到的收益，价值打 **1** 折（全额算入）；
- 下一轮拿到的收益，价值乘以 $\delta$（比如 $0.9$）；
- 第 $t$ 轮之后拿到的收益，价值乘以 $\delta^t$（比如 $0.9^t$）。

> **直观理解**：你可以把 $\delta$ 想象成“实验明天还会继续下去的概率”。每拉完一次，有 $90\%$ 的概率网站还在运营，有 $10\%$ 的概率项目突然叫停。

如果每一轮都拿 1 分，无限玩下去的总折扣价值是几何级数求和：

$$
1 + \delta + \delta^2 + \cdots = \frac{1}{1-\delta}.
$$

当 $\delta = 0.9$ 时，整个未来的总权重相当于 $10$ 轮；当 $\delta = 0.99$ 时，相当于 $100$ 轮。$\delta$ 越接近 $1$，说明你越有耐心，越愿意为了长远利益去探索。

### Gittins 的核心脑洞：给单个选项设计“试用期计划”

现在，假设摆在你面前有几十个按钮（臂），满足：各按钮相互独立、切换没有成本、没被选中的按钮状态保持冻结（学术上称为 *rested bandit*）。

Gittins 问了一个天才般的问题：**能不能把其中某一个按钮单独拎出来，只看它自己，算出一个公平的“身价分”？**

怎么算呢？假设你打算试用这个按钮一段时间，但你拥有**随时叫停（止损）的权利**。我们把你的“试用 + 止损”方案称为一个**停止规则（Stopping Rule）**，用 $\tau$（读作 tau）表示你最终实际试用了多少轮（要求 $\tau \ge 1$，至少试一次）。

比如，你可以制定这样的试用计划：

- **计划一（一锤子买卖）**：试 1 次就停（$\tau = 1$）。
- **计划二（见好就收/及时止损）**：先试 1 次；如果失败了，立刻停止（$\tau = 1$）；如果成功了，奖励它再试 1 次，然后停止（$\tau = 2$）。

对于任何一个试用计划 $\tau$，从当前状态 $s$ 出发，我们可以算两笔账：

1. **期望折扣总收益** $Q_s(\tau) = \mathbb{E}_s\left[\sum_{t=0}^{\tau-1} \delta^t R_t\right]$（这段试用期里平均能赚多少折扣分）；
2. **期望折扣总耗时** $D_s(\tau) = \mathbb{E}_s\left[\sum_{t=0}^{\tau-1} \delta^t\right]$（这段试用期平均占用了多少折扣轮数）。

两者的比值 $Q_s(\tau) / D_s(\tau)$，就是这个试用计划的 **“单位时间平均收益率”**（性价比）。

**Gittins 指数的定义，就是在所有合法的“试用+止损”计划中，你能找到的最高性价比：**

$$
\boxed{
G_\delta(s)
= \sup_{\tau \ge 1}
\frac{
\mathbb{E}_s\left[\sum_{t=0}^{\tau-1}\delta^t R_t\right]
}{
\mathbb{E}_s\left[\sum_{t=0}^{\tau-1}\delta^t\right]
}.
}
$$

（符号 $\sup$ 叫“上确界”，在有限个方案里你可以直接把它理解成“最大值 $\max$”。）

**Gittins 指数定理**证明了一件震撼数学界的事：只要各选项相互独立，**每一轮都无脑选择当前 Gittins 指数最大的那个臂，就能在无限轮的博弈中获得理论上的最高总期望收益！**（证明细节可参考 [Frostig 与 Weiss 的经典综述](https://bpb-us-w2.wpmucdn.com/campuspress.yale.edu/dist/3/352/files/2012/01/fourbandits.pdf)。）

---

## 算清分数——手算下界与动态规划求指数

公式看起来有点抽象？我们立刻用最初的“老按钮 A vs 新按钮 B”手算一遍，亲眼看看为什么平均分更低的 B，算出来的指数反而更高！

### 手算一次：为什么平均点击率更低的 B 值得先试？

设定条件（折扣因子 $\delta = 0.9$）：

- **老按钮 A**：点击率确知为 **$0.52$**。因为没有新情报可学，不管怎么试，它每一轮的平均收益都是 $0.52$，所以它的指数就是 **$G_{0.9}(A) = 0.52$**。
- **新按钮 B**：处于未知状态 $\operatorname{Beta}(1,1)$，当前预测点击率只有 **$0.50$**（比 A 低！）。

现在我们为 B 设计一个极简的“两步止损计划”：**先试 1 次；如果点击了，就再试 1 次然后结束；如果没点击，立刻止损结束。**

| 第 1 次测试结果 | 发生概率 | 更新后的新状态 | 第 2 次是否继续？ | 第 2 次点击概率 |
| --- | --- | --- | --- | --- |
| **点击** | $1/2$ | $\operatorname{Beta}(2,1)$ | 继续测试 | $2/3$ |
| **未点击** | $1/2$ | $\operatorname{Beta}(1,2)$ | 立刻停止 | — |

我们来算这笔账（注意第 2 轮发生的事情要乘上折扣 $\delta = 0.9$）：

- **期望折扣收益 $Q$**：第 1 次肯定拿 $0.5$ 分；有 $1/2$ 的概率进入第 2 次并拿到 $2/3$ 分。

$$
Q = \frac{1}{2} + 0.9 \times \frac{1}{2} \times \frac{2}{3} = 0.5 + 0.3 = 0.8.
$$

- **期望折扣轮数 $D$**：第 1 轮必然消耗 $1$ 轮；有 $1/2$ 的概率消耗第 2 轮。

$$
D = 1 + 0.9 \times \frac{1}{2} = 1.45.
$$

看看这个两步计划的性价比：

$$
\frac{Q}{D} = \frac{0.8}{1.45} \approx \mathbf{0.551724}.
$$

这还只是我们随手写的一个两步计划，如果允许更长、更灵活的止损计划，B 的完整 Gittins 指数只会更高！也就是说：

$$
G_{0.9}(\operatorname{Beta}(1,1)) \ge 0.551724 > 0.52 = G_{0.9}(A).
$$

**虽然眼下 B 的平均点击率（$0.50$）不如 A（$0.52$），但因为 B 拥有“试对了就继续赚、试错了立刻跑”的期权价值，Gittins 策略会毫不犹豫地先选 B！** 如果把“先按此规则试 B，结束后永远用 A”与“从头到尾只用 A”对比，前者凭空多赚了 $0.8 - 0.52 \times 1.45 = 0.046$ 的期望折扣收益。

### 计算机怎么求精确指数？变成“收租金”问题

人类手算可以用两步计划估出下界，计算机要怎么算出精确的 Gittins 指数呢？数学家把“求最大比值”巧妙地转化成了一个**“收租金（退休选项）”**问题：

假设你玩这个按钮时，**每拉动一次拉杆，都要向管理员交一笔固定的租金 $c$**。

- 如果租金 $c$ 很便宜（$c < G_\delta(s)$），你总能找到一套止损玩法，让自己扣除租金后还能净赚一笔（净收益 $> 0$）。
- 如果租金 $c$ 太贵了（$c \ge G_\delta(s)$），怎么玩都是亏本，不如直接放弃（收益为 $0$）。

**那个让你“玩与不玩刚好打平”的临界租金 $c$，就是 Gittins 指数！**

有了租金 $c$，我们就能用**动态规划（Dynamic Programming）**写状态转移方程。设 $V_c(\alpha, \beta)$ 为当前状态下能赚到的最大期望净收益，每一步只有两个选择——“不玩了（拿 0 元）”或“再玩一轮（赚 $p-c$，然后看结果进入下一轮）”：

$$
\boxed{
V_c(\alpha,\beta)
= \max\left\{
0,\;
p - c + \delta\Big[
p V_c(\alpha+1,\beta) + (1-p) V_c(\alpha,\beta+1)
\Big]
\right\}, \quad p = \frac{\alpha}{\alpha+\beta}.
}
$$

在实际编程时，只要设定一个足够大的推演深度 $H$（截断误差不超过 $\delta^H / (1-\delta)$），然后在 $[0, 1]$ 区间内用**二分法**猜租金 $c$：算出 $V_c^{(H)}(\alpha,\beta) > 0$ 就把租金调高，等于 $0$ 就把租金调低，很快就能锁定精确的 Gittins 指数（具体算法参见 [Chakravorty 与 Mahajan 的计算指南](https://adityam.github.io/files/projects/bandits/book/2013-bandit-computations.pdf)）。

> **为什么单独算分就能解决全局问题？（选读直觉）**
> 假如你有 $K$ 个按钮，每个有 $M$ 种状态，合起来有 $M^K$ 种组合，直接算会爆炸。Gittins 之所以允许分开算，本质在于**相邻交换论证**：如果两段独立的试用计划 $A$ 和 $B$ 紧挨着执行，对比“先 A 后 B”与“先 B 后 A”的期望收益差，化简后恰好等于 $(1-\delta)D_A D_B \left(\frac{Q_A}{D_A} - \frac{Q_B}{D_B}\right)$。因为前面因子全为正，谁的性价比 $Q/D$ 高，谁就应该排在前面！

---

## 把问题换成任务调度——未知耗时任务，先运行谁？

现在，让我们带着刚才学会的武器，杀回文章开头那个“任务 A（4 秒）vs 任务 B（90% 1 秒，10% 100 秒）”的处理器调度难题！

### 我们的目标：缩短任务在系统里的平均停留时间

在服务器和操作系统调度中，每个任务 $j$ 在 $A_j$ 时刻到达，在 $C_j$ 时刻完成，它在系统里总共待的时间 $T_j = C_j - A_j$ 称为**响应时间（Response Time）**（包含排队等待和实际运行）。

如果任务长度完全已知，结论非常简单：**短任务优先（SRPT）**。比如 1 秒和 10 秒两个任务同时到达：

- 先做 10 秒再做 1 秒：完成时刻是 $10$ 和 $11$，平均响应时间 $10.5$ 秒。
- 先做 1 秒再做 10 秒：完成时刻是 $1$ 和 $11$，平均响应时间骤降到 $6$ 秒。

但如果任务长度**未知**，只知道它的耗时概率分布，怎么办？

### 调度版 Gittins 指数：给任务分配“试跑预算”

把多臂老虎机的“试玩几轮并止损”翻译成任务调度的语言，简直严丝合缝：

| 对比维度 | 经典多臂老虎机 | 未知耗时任务调度 |
| --- | --- | --- |
| 候选对象 | 按钮 / 老虎机（可反复玩） | 队列里的任务（做完就离开系统） |
| 当前状态 $s$ | 累计点击与未点击次数 $(\alpha, \beta)$ | 任务类型 + **已获服务量 $a$** |
| 局部试用计划 | 根据反馈决定何时停止试玩 | **再给它最多 $\Delta$ 秒预算**，提前做完就释放 CPU，没做完就停下来重估 |
| 指数的分子 | 这段试用期的期望折扣收益 | 这段预算内**完成任务的概率** $\Pr(S \le a+\Delta \mid S > a)$ |
| 指数的分母 | 这段试用期消耗的期望折扣轮数 | 这段预算**实际消耗的平均时间** $\mathbb{E}[\min(S-a, \Delta) \mid S > a]$ |
| 最终目标 | 最大化累计折扣收益 | 最小化所有任务的平均响应时间 |

把“完成 1 个任务”记作获得 1 单位收益，我们就得到了**调度版 Gittins 指数**（代表“每投入 1 秒平均算力，最多能换来多少个任务完工”）：

$$
\boxed{
G(a)
= \sup_{\Delta > 0}
\frac{
\Pr(S \le a+\Delta \mid S > a)
}{
\mathbb{E}[\min(S-a,\Delta) \mid S > a]
}.
}
$$

*(注：排队论论文中也常使用它的倒数，称为 $\operatorname{rank}(a) = 1/G(a)$。记住：**Gittins 指数越大越优先，rank 越小越优先**。两条理论路线的统一视角可参考 [Scully 与 Terenin 的教程](https://ziv.codes/scully_gittins_2025/scully_gittins_2025.pdf)。)*

### 完整手算开头难题：Gittins 究竟省了多少时间？

现在用公式把开头的任务 A 和任务 B 算个底朝天！

**刚到达时（已获服务量 $a = 0$）**

- **任务 A**：确定需要 4 秒。给少于 4 秒的预算，完成概率是 $0$；给 4 秒预算，完成概率是 $1$，耗时 $4$ 秒。所以 $G_A(0) = 1 / 4 = \mathbf{0.25}$。
- **任务 B**：$90\%$ 概率 1 秒，$10\%$ 概率 100 秒。我们试着给它不同的预算 $\Delta$：

| 给 B 的试跑预算 $\Delta$ | 预算内完成概率（分子） | 实际消耗的平均时间（分母） | 性价比（指数候选值） |
| --- | --- | --- | --- |
| $0.5$ 秒 | $0$ | $0.5$ 秒 | $0$ |
| **$1$ 秒** | **$0.9$** | $0.9 \times 1 + 0.1 \times 1 = \mathbf{1\text{ 秒}}$ | **$0.9$** |
| $4$ 秒 | $0.9$ | $0.9 \times 1 + 0.1 \times 4 = 1.3$ 秒 | $\approx 0.692$ |
| $100$ 秒 | $1.0$ | $0.9 \times 1 + 0.1 \times 100 = 10.9$ 秒 | $\approx 0.092$ |

一目了然！当预算设为 $\Delta = 1$ 秒时，性价比达到巅峰 $G_B(0) = \mathbf{0.9} > 0.25$。于是调度器**先运行 B 一秒**！

**1 秒后，如果 B 还没完成（$a = 1$）**

条件情报 $S_B > 1$ 排除了 1 秒短任务，B 彻底暴露出 100 秒长任务的身份，还剩 99 秒。它的指数瞬间暴跌：

$$
G_B(1) = \frac{1}{99} \approx \mathbf{0.0101}.
$$

而还没动过的 A 指数依然是 $0.25$。于是调度器**立刻暂停 B，转头先把 4 秒的 A 做完**，最后再回来把 B 剩下的 99 秒跑完。

```mermaid
flowchart TD
    A["初始状态 (t=0)<br>G_B(0) = 0.9 vs G_A(0) = 0.25"] --> B["先给任务 B 试跑 1 秒"]
    B --> C{"1 秒后 B 完成了吗？"}
    C -->|"90% 概率：完成了！"| D["B 在第 1 秒离开<br>接着做 A，A 在第 5 秒离开"]
    C -->|"10% 概率：没完成"| E["B 暴露为 100 秒长任务<br>指数暴跌至 1/99"]
    E --> F["暂停 B，优先跑完 A（第 5 秒离开）<br>再恢复 B（第 104 秒离开）"]
```

**总账对比**

我们来算算“死板先做 A（FCFS）”和“Gittins 策略”的最终期望平均响应时间：

| B 的真实情况 | 概率 | 调度策略 | A 完成时刻 | B 完成时刻 | 两任务平均响应时间 |
| --- | --- | --- | --- | --- | --- |
| 1 秒短任务 | $0.9$ | 先做 A | $4$ | $5$ | $(4+5)/2 = 4.5$ 秒 |
| 1 秒短任务 | $0.9$ | **Gittins** | $5$ | $1$ | $(5+1)/2 = \mathbf{3.0\text{ 秒}}$ |
| 100 秒长任务 | $0.1$ | 先做 A | $4$ | $104$ | $(4+104)/2 = 54.0$ 秒 |
| 100 秒长任务 | $0.1$ | **Gittins** | $5$ | $104$ | $(5+104)/2 = \mathbf{54.5\text{ 秒}}$ |

按概率加权求总期望：

- **先做 A**：$0.9 \times 4.5 + 0.1 \times 54.0 = \mathbf{9.45\text{ 秒}}$。
- **Gittins**：$0.9 \times 3.0 + 0.1 \times 54.5 = \mathbf{8.15\text{ 秒}}$。

Gittins 仅仅用一次“1 秒试探 + 及时止损”，就在 $10\%$ 的长任务分支里只付出了 $0.5$ 秒的微小代价，却在 $90\%$ 的短任务分支里省下了整整 $1.5$ 秒，最终把整体平均响应时间硬生生压低了 **$13.8\%$**！

> **理论基石**：在经典的 **M/G/1 排队模型**（任务按泊松过程随机到达、耗时服从任意分布、单处理器、可无损抢占恢复、系统负载 $\rho = \lambda \mathbb{E}[S] < 1$）下，[Scully 与 Harchol-Balter 证明了](https://ziv.codes/scully_gittins_2021/scully_gittins_2021.pdf)：**在所有掌握相同分布信息的调度算法中，Gittins 策略能达到理论上最低的平均响应时间。**

---

## 常见算法横向对比与连续时间补充

### 调度算法家族对比

| 调度算法 | 优先级依据 | 需要什么信息？ | 在 Task A vs B 例子中的表现 |
| --- | --- | --- | --- |
| **FCFS**（先到先服务） | 谁先来先做谁 | 仅到达时间 | 若 A 排前面，就死板先做 A（平均 $9.45$ 秒） |
| **RR**（时间片轮转） | 大家轮流跑一小段 | 就绪队列与时间片 | A 和 B 交替运行，短任务被拖慢 |
| **SRPT**（最短剩余时间） | 真实剩余时间最少者优先 | **上帝视角**（精确知道每个任务总长） | 已知 B 短就先 B，已知 B 长就先 A（理论极限） |
| **SERPT**（最短期望剩余时间） | 条件期望剩余时间 $m(a)=\mathbb{E}[S-a\mid S>a]$ 最小者优先 | 耗时分布 + 已运行时间 $a$ | 初始对比 $4$ 秒和 $10.9$ 秒，**被平均数欺骗，误选了 A** |
| **LAS**（最少已获服务优先） | 谁运行得最少就先跑谁 | 仅已运行时间 $a$ | 新任务优先试跑，但不知道该在何时止损 |
| **Gittins** | 最佳试跑预算下的“完成概率 / 期望耗时”最高者优先 | 耗时分布 + 已运行时间 $a$ | **先试 B 一秒，若未完成立刻止损切去 A**（平均 $8.15$ 秒） |

这里最值得玩味的是 **SERPT 与 Gittins 的区别**：SERPT 只看“如果我一口气把这个任务做完，平均还要多久”（即 $1/m(a)$），而 Gittins 允许“先试一小段 $\Delta$，不行就撤”，因此总有 $G(a) \ge 1/m(a)$。而当所有任务长度都确定已知时，Gittins 指数自动退化为 $1/r$（$r$ 为剩余时间），**SRPT 正是 Gittins 在信息完全确定时的特例**！

### 连续时间补充：生存函数与无记忆性（选读）

如果任务耗时是连续曲线而不是离散的几秒，我们可以用**生存函数** $\overline{F}(x) = \Pr(S > x)$（表示任务撑过 $x$ 秒仍未结束的概率）把调度指数写得更紧凑：

$$
G(a) = \sup_{\Delta > 0}
\frac{\overline{F}(a) - \overline{F}(a+\Delta)}
{\int_a^{a+\Delta} \overline{F}(x)\,dx}.
$$

- **危险率（Hazard Rate）** $h(a) = \lim_{\Delta \downarrow 0} \frac{\Pr(S \le a+\Delta \mid S > a)}{\Delta}$ 看的是“下一瞬间的完成率”；而 Gittins 看的是“未来一整段 $\Delta$ 窗口内的最高平均完成率”。
- **指数分布的无记忆性**：如果任务耗时服从指数分布 $\overline{F}(x) = e^{-\mu x}$，无论它已经跑了多久，它接下来还需要的时间分布和刚到达时一模一样，算出来的 Gittins 指数永远是个常数 $G(a) = \mu$。这与“1 秒或 100 秒”那种跑过 1 秒就发生剧变的分布形成了鲜明对比。

---

## C++ 实现——离散分布的 $O(m)$ 精确计算

在工程中，任务耗时分布通常由历史直方图统计得到（即离散分布 $s_1 < s_2 < \cdots < s_m$，对应概率 $p_1, \ldots, p_m$）。

如何快速算出离散分布的 $G(a)$？
仔细观察公式：当试跑预算 $\Delta$ 落在两个相邻的可能完成时间点之间时，完成的概率（分子）不会增加，但白白消耗的时间（分母）却在变长。因此，**最优预算 $\Delta$ 一定精准踩在某个可能完成的时刻 $s_k - a$ 上！**

我们只需对 $s_k > a$ 的所有支撑点从小到大扫描一遍，维护已覆盖的完成概率 $P$ 和已覆盖分支的剩余工作量 $W$，时间复杂度仅为 **$O(m)$**。

下面是完整的 C++17 可运行程序，它不仅实现了 $O(m)$ 指数计算器，还完整复现了前文 A、B 任务的仿真对比。保存为 `gittins_demo.cpp`：

```cpp
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

/** @brief 总服务时间分布中的一个离散结果。 */
struct ServiceOutcome {
    int mSize;             ///< 总服务量，本文用整数秒表示。
    double mProbability;   ///< 该总服务量的概率。
};

/** @brief 当前任务的 Gittins 指数与达到该指数的试跑预算。 */
struct IndexResult {
    double mRate = 0.0;    ///< 单位服务量对应的完成机会（即 Gittins 指数）。
    double mBudget = 0.0;  ///< 从当前状态开始的最优额外服务预算。
};

/**
 * @brief 计算有限离散耗时分布下的调度版 Gittins 指数，时间复杂度 O(m)。
 * @param distribution 输入分布；服务量严格递增且为正，概率为正且总和为 1。
 * @param attained_service 当前已获服务量，非负，且任务仍未完成。
 * @return 最大指数及其最短最优预算。
 */
IndexResult gittins_index(
    const std::vector<ServiceOutcome>& distribution,
    double attained_service) {
    double surviving_mass = 0.0;
    for (const auto& outcome : distribution) {
        if (outcome.mSize > attained_service) {
            surviving_mass += outcome.mProbability;
        }
    }
    if (surviving_mass <= 0.0) {
        throw std::invalid_argument("当前状态下没有未完成的可能结果");
    }

    IndexResult best;
    double completed_mass = 0.0;
    double completed_work = 0.0;
    for (const auto& outcome : distribution) {
        if (outcome.mSize <= attained_service) {
            continue;
        }

        const double budget = outcome.mSize - attained_service;
        completed_mass += outcome.mProbability;
        completed_work += outcome.mProbability * budget;

        // 短分支按剩余工作量计费，长分支用满本次预算。
        // 分子与分母的条件概率归一化因子 surviving_mass 相同，直接约去。
        const double expected_work =
            completed_work + budget * (surviving_mass - completed_mass);
        const double rate = completed_mass / expected_work;
        if (rate > best.mRate) {
            best = {rate, budget};
        }
    }
    return best;
}

/** @brief 模拟器支持的两种调度规则。 */
enum class Policy { Fcfs, Gittins };

/** @brief 模拟器中的任务；真实长度只供执行环境判断完成事件。 */
struct Job {
    std::vector<ServiceOutcome> mDistribution;
    int mActualSize;
    int mAttainedService = 0;
    int mCompletionTime = 0;
};

/**
 * @brief 模拟同时到达的 A、B 两个任务，每次执行一秒并重新评估。
 * @param b_size B 的真实长度（1 或 100）；A 的真实长度固定为 4。
 * @param policy 调度规则；FCFS 的初始顺序为 A、B。
 * @return A、B 的完成时刻。
 */
std::array<int, 2> simulate(int b_size, Policy policy) {
    std::array<Job, 2> jobs = {
        Job{{{4, 1.0}}, 4},
        Job{{{1, 0.9}, {100, 0.1}}, b_size}
    };

    int now = 0;
    while (true) {
        std::size_t selected = jobs.size();
        double best_rate = -1.0;
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& job = jobs[i];
            if (job.mCompletionTime > 0) {
                continue;
            }
            if (policy == Policy::Fcfs) {
                selected = i;
                break;
            }

            const double rate =
                gittins_index(job.mDistribution, job.mAttainedService).mRate;
            if (rate > best_rate) {
                selected = i;
                best_rate = rate;
            }
        }
        if (selected == jobs.size()) {
            break;
        }

        // 调度器只看分布和已获服务量；环境在执行 1 秒后才揭示是否完成。
        auto& running = jobs[selected];
        ++now;
        ++running.mAttainedService;
        if (running.mAttainedService == running.mActualSize) {
            running.mCompletionTime = now;
        }
    }
    return {jobs[0].mCompletionTime, jobs[1].mCompletionTime};
}

/** @brief 用前文手算值校验程序正确性。 */
void verify_examples() {
    const std::vector<ServiceOutcome> mixed{{1, 0.9}, {100, 0.1}};
    const std::vector<ServiceOutcome> fixed{{4, 1.0}};
    const std::vector<ServiceOutcome> three_sizes{
        {1, 0.5}, {4, 0.3}, {10, 0.2}
    };
    constexpr double tolerance = 1e-10;

    const auto initial = gittins_index(mixed, 0.0);
    assert(std::abs(initial.mRate - 0.9) < tolerance);
    assert(std::abs(initial.mBudget - 1.0) < tolerance);
    assert(std::abs(gittins_index(mixed, 0.5).mRate - 1.8) < tolerance);
    assert(std::abs(gittins_index(mixed, 1.0).mRate - 1.0 / 99.0) < tolerance);
    assert(std::abs(gittins_index(fixed, 1.0).mRate - 1.0 / 3.0) < tolerance);
    assert(std::abs(gittins_index(three_sizes, 2.0).mRate - 0.3) < tolerance);

    assert((simulate(1, Policy::Fcfs) == std::array<int, 2>{4, 5}));
    assert((simulate(1, Policy::Gittins) == std::array<int, 2>{5, 1}));
    assert((simulate(100, Policy::Fcfs) == std::array<int, 2>{4, 104}));
    assert((simulate(100, Policy::Gittins) == std::array<int, 2>{5, 104}));
}

int main() {
    verify_examples();
    std::cout << "手算检查全部通过！\n" << std::fixed << std::setprecision(6);

    const std::array<Policy, 2> policies{Policy::Fcfs, Policy::Gittins};
    const std::array<const char*, 2> names{"FCFS   ", "Gittins"};
    std::array<double, 2> expected_means{};

    for (const int b_size : std::array<int, 2>{1, 100}) {
        const double probability = b_size == 1 ? 0.9 : 0.1;
        for (std::size_t i = 0; i < policies.size(); ++i) {
            const auto completion = simulate(b_size, policies[i]);
            const double mean = (completion[0] + completion[1]) / 2.0;
            expected_means[i] += probability * mean;
            std::cout << names[i] << " | B=" << std::setw(3) << b_size
                      << " | C_A=" << completion[0]
                      << " C_B=" << std::setw(3) << completion[1]
                      << " | 平均响应时间=" << mean << " 秒\n";
        }
    }
    std::cout << "--------------------------------------------------\n";
    for (std::size_t i = 0; i < policies.size(); ++i) {
        std::cout << names[i] << " 综合期望平均响应时间："
                  << expected_means[i] << " 秒\n";
    }
    return 0;
}
```

编译与运行输出：

```shell
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic gittins_demo.cpp -o gittins_demo && ./gittins_demo
```

```log
手算检查全部通过！
FCFS    | B=  1 | C_A=4 C_B=  5 | 平均响应时间=4.500000 秒
Gittins | B=  1 | C_A=5 C_B=  1 | 平均响应时间=3.000000 秒
FCFS    | B=100 | C_A=4 C_B=104 | 平均响应时间=54.000000 秒
Gittins | B=100 | C_A=5 C_B=104 | 平均响应时间=54.500000 秒
--------------------------------------------------
FCFS    综合期望平均响应时间：9.450000 秒
Gittins 综合期望平均响应时间：8.150000 秒
```

在实际工程中，因为同类任务的耗时分布是固定的，我们完全可以在**离线阶段**把“已获服务量 $a \to$ Gittins 指数”预先算成一张查找表；在线调度时只需 $O(1)$ 查表对比优先级即可。

---

## 算法对比与现实场景落地

### 与其他经典探索算法的关系（Bandit 视角）

在推荐系统、A/B 测试等探索决策中，Gittins 还有几位著名的“同行”：

| 算法 | 核心做法 | 优点与局限 |
| --- | --- | --- |
| **贪心（Greedy）** | 永远选当前平均分最高的 | 容易错过潜力股，一旦早期运气不好就被永久打入冷宫 |
| **$\varepsilon$-greedy** | $90\%$ 选当前最高，$10\%$ 随机乱选 | 简单粗暴，但哪怕摸清底细了也还在盲目随机探索 |
| **UCB1（上置信界）** | 选 $\overline{R}_i + \sqrt{\frac{2\ln t}{n_i}}$ 最大的（均分 + 探索奖励） | 无需先验分布，计算极快，适合有限轮次最小化“遗憾（Regret）”（见 [Auer 等人论文](https://people.eecs.berkeley.edu/~russell/classes/cs294/s11/readings/Auer%2Bal:2002.pdf)） |
| **Thompson Sampling** | 从每个臂的 $\operatorname{Beta}(\alpha,\beta)$ 后验里随机抽一个数，选最大的 | 实现极简，自带随机探索，无需复杂离线计算（见 [Russo 等人教程](https://web.stanford.edu/~bvr/pubs/TS_Tutorial_FnT.pdf)） |
| **Gittins 策略** | 计算“最佳止损计划”下的最高收益率 | **在折扣无限期贝叶斯模型下是理论最优解**，但依赖准确的先验分布，且需离线算表 |

### 三大真实应用场景

1. **在线内容与实验平台**：将每个候选样式建为 $\operatorname{Beta}(\alpha,\beta)$，离线算出常见状态下的 Gittins 指数表。需要注意：Gittins 假设不同选项相互独立，且没有固定的“结束日期”；如果活动明确只剩 $T$ 次展示机会，则需要把剩余次数 $T$ 纳入全局状态。
2. **可抢占的后台计算任务**：支持 Checkpoint（检查点）的批处理任务、数据库查询或文件转码。如果任务还带有业务重要程度权重 $w_j > 0$，只需把排序分数直接乘上权重，即按 **$w_j G_j(a_j)$** 排队即可（对应 M/G/1 论文中的持有成本框架）。
3. **LLM（大语言模型）推理调度**：大模型的输出长度在生成完之前是未知的，每生成一个 token 就像往前试跑一步！
   - 假设某类请求的输出长度分布为：$70\%$ 概率 32 tokens，$20\%$ 概率 128 tokens，$10\%$ 概率 512 tokens。
   - 刚起步时（$a=0$），最佳预算是 $32$ tokens，指数为 $0.7/32 = 0.021875$；如果生成了 $32$ 个 token 还没结束（$a=32$），指数立刻跌至 $(0.2/0.3)/96 \approx 0.006944$。此时如果有另一个确定还剩 64 tokens 的请求（指数 $1/64 = 0.015625$），就应该先抢占处理后者！
   - 在真实推理引擎（如 vLLM）中落地时，还需结合**连续批处理（Continuous Batching）**、**KV Cache 显存容量**以及**换入换出（Swap/Recompute）抢占开销**进行综合权衡（可参考 [FastServe](https://www.usenix.org/conference/nsdi26/presentation/wu-bingyang) 与 [Beyond Prediction](https://proceedings.mlr.press/v306/li26n.html) 的系统设计）。

### 从历史日志走向落地的工程清单

```mermaid
flowchart LR
    A["历史执行日志<br>（含未完成的右删失数据）"] --> B["离线统计各类型<br>服务时间分布"]
    B --> C["离线预计算<br>Gittins 指数查找表"]
    C --> D["在线调度器<br>读取任务类型与已跑时长 a"]
    D --> E["O(1) 查表比较优先级<br>抢占或分配算力"]
    E --> F["更新 a 与完成事件"]
    F --> D
```

- **别丢掉没跑完的数据**：收集历史数据时，如果某个任务跑了 40 秒被超时掐断了，它提供了 $S > 40$ 的情报（统计学称为**右删失观测**），应使用 Kaplan-Meier 等方法纳入分布估计。
- **关注多维评估指标**：在模拟器里用同一批流量回放对比不同策略时，除了平均响应时间，还要盯紧 **P95/P99 尾延迟**、**上下文切换/KV Cache 抢占开销**以及**查表本身的 CPU 耗时**。

---

## 随堂小练习（检验你的直觉）

### 条件更新

某任务总耗时取 $1, 4, 10$ 秒的概率分别为 $0.5, 0.3, 0.2$。现在它已经运行了 **4 秒** 仍未完成，请问它平均还需要多久？此时它的 Gittins 指数是多少？

> **解答**：跑了 4 秒仍未完成（$S > 4$），排除了 1 秒和 4 秒两种情况，它一定属于 10 秒任务，剩余 **6 秒**，Gittins 指数为 **$1/6$**。

### 均值相同，谁先跑？

任务 C 确定需要 $5$ 秒；任务 D 有 $50\%$ 概率只需 $1$ 秒，有 $50\%$ 概率需要 $9$ 秒（平均也是 $5$ 秒）。两者同时到达，先运行谁？

> **解答**：C 的指数是 $1/5 = 0.2$。D 给 $1$ 秒试跑预算的指数是 $0.5/1 = 0.5$，高于 C！所以**先试跑 D 一秒**；若 1 秒后 D 没完成，D 剩余 8 秒（指数跌为 $1/8 = 0.125$），此时立刻暂停 D 转头完成 C。

### 硬件变慢十倍

如果把整批任务搬到一台速度慢 10 倍的旧服务器上（所有耗时都乘以 10），各任务的 Gittins 指数和优先级顺序会怎么变？

> **解答**：所有预算和分母都扩大 10 倍，所有任务的指数都变为原来的 **$1/10$**，但**相对大小和优先级顺序完全不变**。

## 延伸阅读

- **经典指数与证明**：[Four Proofs of Gittins' Multiarmed Bandit Theorem](https://bpb-us-w2.wpmucdn.com/campuspress.yale.edu/dist/3/352/files/2012/01/fourbandits.pdf)
- **指数计算方法**：[Multi-Armed Bandits, Gittins Index, and Its Calculation](https://adityam.github.io/files/projects/bandits/book/2013-bandit-computations.pdf)
- **未知耗时调度理论**：[The Gittins Policy in the M/G/1 Queue](https://ziv.codes/scully_gittins_2021/scully_gittins_2021.pdf)
- **统一决策视角**：[The Gittins Index: A Design Principle for Decision-Making Under Uncertainty](https://ziv.codes/scully_gittins_2025/scully_gittins_2025.pdf)
- **Thompson Sampling 教程**：[A Tutorial on Thompson Sampling](https://web.stanford.edu/~bvr/pubs/TS_Tutorial_FnT.pdf)
- **本站相关笔记**：[负载均衡](/blog/Load-Balancing) · [vLLM 调度策略](/blog/vllm-scheduler-strategy)
