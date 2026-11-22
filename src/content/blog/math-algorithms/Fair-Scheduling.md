---
title: 公平与反馈调度：从时间片轮转到 MLFQ、EEVDF 与 DRR
date: 2026-11-14
tags: [调度算法, RR, MLFQ, LAS, 公平调度, CFS, EEVDF, WFQ, DRR]
summary: 从服务份额、时间片与切换成本理解公平调度，逐节配套 RR、PS、WRR、MLQ、MLFQ、LAS、彩票、Stride、CFS、EEVDF、GPS、WFQ 和 DRR 的 C++17 选择或记账代码。
series: 调度算法与数学分析
seriesOrder: 2
---

# 公平与反馈调度：从时间片轮转到 MLFQ、EEVDF 与 DRR

[经典单机调度](/blog/math-algorithms/Classical-Scheduling)中的 SJF 和 SRPT 依赖长度信息。交互程序、后台任务和网络流常常没有一个预先可知的结束时刻，此时更直接的问题是：**每个参与者能否及时运行，以及长期能得到多少资源？**

这篇把公平理解成明确的服务份额，并区分三个目标：首次响应快、长期份额符合权重、短任务尽早完成。它们可以相互促进，也可能冲突。

## 模型与比较口径

### 任务与服务量

与[经典单机调度](/blog/math-algorithms/Classical-Scheduling)共用到达、服务和完成时刻的记号。本篇默认单个单位速度处理器，任务到达后才能执行，可以暂停并从剩余工作恢复；除专门分析切换开销的小节外，不计调度与切换成本。讨论周转和等待时间时，先采用没有 I/O 阻塞的单段 CPU 任务模型。

| 符号 | 含义 |
| --- | --- |
| $a_i$ | 任务到达时刻，也称释放时刻 |
| $p_i>0$ | 总服务量，即实际占用 CPU 的总时间，不含排队 |
| $b_i$ | 第一次获得 CPU 的时刻 |
| $C_i$ | 完成时刻 |
| $s_i(t)$ | 到时刻 $t$ 累计获得的服务量 |
| $r_i(t)=p_i-s_i(t)$ | 剩余处理时间 |

等待和阻塞不会增加 $s_i(t)$。这里用 $p_i$、$r_i(t)$ 描述任务的实际工作量，调度器未必预先知道它们。

### 周转、等待与首次响应

| 符号 | 含义 |
| --- | --- |
| $T_i=C_i-a_i$ | 周转时间，从到达到完成的端到端延迟 |
| $W_i=T_i-p_i$ | 累计等待时间，包含被抢占后的等待 |
| $R_i=b_i-a_i$ | 首次响应时间，从到达到第一次运行 |

$W_i=T_i-p_i$ 用于无阻塞、零开销模型。若计入 I/O 阻塞时间，$T_i-p_i$ 还包含阻塞时间，不能全部算成就绪队列里的等待。

本篇的**首次响应**统一指 $R_i$，**周转时间**统一指 $T_i$。排队论中有时把到达至完成也叫 response time，阅读不同资料时要核对定义。

### 服务份额与活跃集合

| 符号 | 含义 |
| --- | --- |
| $w_i>0$ | 服务份额权重 |
| $\mathcal B(t)$ | 当前参与份额竞争的活跃集合，包含正在运行和就绪等待的任务 |
| $N(t)=\lvert\mathcal B(t)\rvert$ | 当前活跃参与者数量 |

这里的 $w_i$ 表示“应该分到多少服务”，经典调度 WSPT 中的 $w_i$ 表示“每延迟一单位时间产生多少成本”。两种权重对应不同目标，需要分别解释。

公平的参与者可以是线程、进程、用户、租户或资源组，必须先确定按谁分配份额，再统计它获得的服务量。长期公平比较的是服务量与权重，不能只数被选中了多少次。

任务阻塞后不参与 CPU 份额竞争；重新就绪后怎样放回队列，是策略的一部分。比较服务份额时，要按各参与者实际活跃的时间判断它应得的服务。

后面的网络队列把参与者换成流，把服务量单位换成字节：$\mathcal B(t)$ 表示当前有积压数据的流。链路带宽决定服务速率，数据包按整包发送；CPU 时间片与网络包长的单位需要分别处理。各策略特有的虚拟时间、预算和标签在对应小节定义。

### C++ 示例的范围与共用头文件

代码按策略放在各节。RR 给出完整有限输入调度；其余示例实现该节的服务分配、任务选择或记账步骤，输入为当前就绪状态。各代码块可按顺序放入同一个 C++17 文件，使用以下共用头文件：

```cpp
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

using Time = std::int64_t;

/**
 * @brief 检查有限正数参数。
 * @param value 待检查的权重、服务量或预算。
 * @throws std::invalid_argument 参数不是有限正数。
 */
void require_positive(long double value) {
    if (!std::isfinite(value) || value <= 0) {
        throw std::invalid_argument("参数必须为有限正数");
    }
}
```

## RR：把一次运行限制在一个时间片内

### 队列规则

RR（Round Robin，时间片轮转）维护 FIFO 就绪队列：

1. 取出队首，最多运行 $q>0$ 单位时间。
2. 提前完成就离开；发生阻塞则进入阻塞状态。
3. 时间片用完但未完成，将其放回队尾。
4. 新到达或重新就绪的任务按规定加入队列。

RR 不需要事先知道总长度。教学程序用输入长度判断任务何时完成，但选择任务时只看队列顺序。

如果新任务与时间片结束恰好发生在同一时刻，需要指定入队顺序。下面的实现先接纳新任务，再把刚运行完时间片的任务放回队尾。

### 首次响应上界来自队列长度

设 $n$ 个任务同时就绪，每个都至少还能运行一个时间片，没有新到达、阻塞和切换开销。最后一个任务首次运行前最多等待：

$$
R_{\max}\le(n-1)q.
$$

如果某些任务提前完成，等待只会减少。这个界说明小时间片有助于及时获得执行机会，但它不约束总周转时间，也不能原样用于队列无限增长的系统。

### 时间片与切换开销

假设任务足够长，每完成一段 $q$ 的有效服务就花 $c$ 做调度和切换，则有效工作比例近似为：

$$
\eta=\frac{q}{q+c}.
$$

若要求开销比例不超过 $\varepsilon$：

$$
\frac{c}{q+c}\le\varepsilon
\quad\Longrightarrow\quad
q\ge\frac{1-\varepsilon}{\varepsilon}c.
$$

例如 $c=0.1\ \mathrm{ms}$：

| 时间片 | 有效工作比例 | 10 个同时就绪任务的理想首次响应上界，不含切换 |
| --- | --- | --- |
| $q=4\ \mathrm{ms}$ | 约 $97.56\%$ | $36\ \mathrm{ms}$ |
| $q=0.1\ \mathrm{ms}$ | $50\%$ | $0.9\ \mathrm{ms}$ |

真实切换成本还包括缓存和 TLB 扰动；任务提前结束、同一任务连续运行时，也未必产生一次完整切换。因此这是用于估算参数的简化模型，不是固定的硬件常数公式。

### 首次响应好，不代表平均周转好

三个任务在时刻 0 同时到达，每个长度都是 10：

- FCFS 的完成时刻是 $(10,20,30)$，平均周转为 20；首次运行时刻是 $(0,10,20)$。
- RR 取 $q=1$，完成时刻是 $(28,29,30)$，平均周转为 29；首次运行时刻是 $(0,1,2)$。

RR 很快让每个任务开始运行，但也让三者都拖到接近最后才完成。轮转的基本行为与这一类取舍可参见 [OSTEP 调度章节](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched.pdf)。

对一批同时到达的任务，若时间片大到每个任务一次即可完成，RR 退化成 FCFS。若切换成本为零、时间片趋于零，则可以用下面的处理器共享模型理解其极限；固定 $c>0$ 时不能这样取极限，因为有效工作比例反而趋于零。

### C++ 实现：FIFO 队列与时间片

```cpp
/** @brief RR 示例的单段 CPU 任务。 */
struct CpuJob {
    Time mArrival;
    Time mBurst;
};

/** @brief 一个半开执行区间。 */
struct CpuSlice {
    std::size_t mJob;
    Time mBegin;
    Time mEnd;
};

/**
 * @brief RR 有限输入调度，时间片边界先接纳新到达。
 * @param jobs 输入任务，允许无序；时间为非负到达、正服务量。
 * @param quantum 正整数时间片。
 * @return 执行片段；最大到达时刻加总服务量须不超过 10^9。
 * @throws std::invalid_argument 参数不合法或超出数值范围。
 */
std::vector<CpuSlice> schedule_rr(const std::vector<CpuJob>& jobs,
                                  Time quantum) {
    if (quantum <= 0) throw std::invalid_argument("时间片必须为正");
    constexpr Time kLimit = 1'000'000'000;
    Time total = 0;
    Time latest = 0;
    std::vector<Time> remaining;
    for (const auto& job : jobs) {
        if (job.mArrival < 0 || job.mArrival > kLimit ||
            job.mBurst <= 0 || job.mBurst > kLimit - total) {
            throw std::invalid_argument("任务时间不合法");
        }
        total += job.mBurst;
        latest = std::max(latest, job.mArrival);
        remaining.push_back(job.mBurst);
    }
    if (latest > kLimit - total) throw std::invalid_argument("总时间过大");
    std::vector<std::size_t> order(jobs.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto lhs, auto rhs) {
        return jobs[lhs].mArrival < jobs[rhs].mArrival;
    });
    std::deque<std::size_t> ready;
    std::vector<CpuSlice> trace;
    std::size_t next = 0;
    Time now = 0;
    const auto admit = [&]() {
        while (next < order.size() && jobs[order[next]].mArrival <= now) {
            ready.push_back(order[next++]);
        }
    };
    while (next < order.size() || !ready.empty()) {
        if (ready.empty()) now = std::max(now, jobs[order[next]].mArrival);
        admit();
        const std::size_t index = ready.front();
        ready.pop_front();
        const Time duration = std::min(quantum, remaining[index]);
        trace.push_back({index, now, now + duration});
        now += duration;
        remaining[index] -= duration;
        admit();
        if (remaining[index] > 0) ready.push_back(index);
    }
    return trace;
}
```

一次循环只推进到时间片结束或任务完成；片内到达不会抢占当前 RR 时间片。总片段数为 $K=\sum_i\lceil p_i/q\rceil$，除到达排序外，队列操作总成本为 $O(K)$。

## PS 与加权共享：先定义理想公平

### 连续共享模型

PS（Processor Sharing，处理器共享）是假想的连续服务：系统中有 $N(t)$ 个任务时，每个都以 $1/N(t)$ 的速度推进。

令 $s_i(t)$ 为累计服务量：

$$
\frac{\mathrm d s_i(t)}{\mathrm dt}=\frac1{N(t)}.
$$

它不是说一颗 CPU 真能同时完整执行多个任务，而是提供一个理想基准。等权 RR 在足够细且无开销的时间片下可以逼近这个基准。

赋予正权重 $w_i$ 后，理想份额变成：

$$
\frac{\mathrm d s_i(t)}{\mathrm dt}
=\frac{w_i}{\sum_{j\in\mathcal B(t)}w_j},
$$

其中 $\mathcal B(t)$ 是当前有工作可做的参与者集合。权重为 $1:2$ 的两个持续活跃任务，服务份额为 $1/3:2/3$；一个任务完成或阻塞后，另一个可以使用全部容量。

### 公平要按什么对象统计

若直接对线程等分 CPU，一个用户创建 100 个线程、另一个只创建 1 个线程，前者就可能拿到接近 $100/101$ 的份额。因此公平的对象可以是线程、进程、用户、租户或资源组，必须先选定，再决定组内如何细分。

在同一观察窗口 $[t,t+\Delta t]$ 内，记 $\Delta s_i=s_i(t+\Delta t)-s_i(t)$ 为参与者获得的实际服务量。对窗口内持续活跃的参与者，可以比较归一化服务量：

$$
x_i=\frac{\Delta s_i}{w_i}.
$$

理想公平要求 $x_i$ 接近相等。一个辅助指标是 Jain 公平指数：

$$
J(x)=\frac{(\sum_i x_i)^2}{n\sum_i x_i^2},
\qquad \frac1n\le J\le1,
$$

其中 $n$ 是被比较的参与者数量，要求 $x_i\ge0$ 且至少一个为正。由 Cauchy–Schwarz 不等式得到上界；仅一人得到服务时达到下界。指标来源见 Jain 等人的[原始技术报告](https://www.cse.wustl.edu/~jain/papers/ftp/fairness.pdf)。

它不能单独证明延迟很好：一个系统可以让所有人同样慢，也可以长期份额正确却在短窗口内反复饿住某些任务。不同活跃时段的用户还需要按各自实际可竞争的时间修正比较口径。

### C++ 实现：推进一个活跃集合不变的时间区间

```cpp
/** @brief 理想共享模型中一个参与者的权重和累计服务量。 */
struct ShareState {
    long double mWeight;
    long double mService = 0;
    bool mRunnable = true;
};

/**
 * @brief 按权重分配一段连续服务；全部权重为 1 时就是等权 PS。
 * @param states 输入输出状态，只有可运行参与者获得服务。
 * @param duration 正时间长度，区间内不得发生到达、阻塞或完成。
 */
void advance_ps(std::vector<ShareState>& states, long double duration) {
    require_positive(duration);
    long double total_weight = 0;
    for (const auto& state : states) {
        if (state.mRunnable) {
            require_positive(state.mWeight);
            total_weight += state.mWeight;
        }
    }
    if (total_weight == 0) return;
    require_positive(total_weight);
    for (auto& state : states) {
        if (state.mRunnable) {
            state.mService += duration * (state.mWeight / total_weight);
        }
    }
}
```

例如权重为 1 和 2，推进 3 秒分别获得 1 和 2 秒服务。完整事件模拟要在下一次到达、阻塞或任一任务完成时截断区间，然后重新计算活跃集合。

## WRR：按权重分配轮次或预算

WRR（Weighted Round Robin，加权轮转）可以有不同实现：

- 给权重 $1:2$ 的两个任务安排相同长度的时间片，长期轮次数接近 $1:2$。
- 每轮分别分配 $q$ 与 $2q$ 的服务预算。

若每次都实际用满时间片，两者都可以逼近相同长期份额。但连续给某个任务多个时间片，与把它们穿插分散，短期等待表现不同。

还要区分**请求次数**和**工作量**。每轮发送 A 的一个 100 字节包、B 的一个 1500 字节包，只能保证包数相等，不能保证带宽相等。这正是后面 WFQ 与 DRR 要解决的问题。

### C++ 实现：按整数权重生成一轮执行机会

```cpp
/**
 * @brief 生成交错的加权轮转周期，每个下标出现 weight 次。
 * @param weights 各参与者的非负整数权重；0 表示不参与本轮。
 * @return 一轮选择顺序，适合权重较小且每次服务量相同的场景。
 */
std::vector<std::size_t> wrr_cycle(const std::vector<unsigned>& weights) {
    if (weights.empty()) return {};
    const unsigned rounds = *std::max_element(weights.begin(), weights.end());
    std::vector<std::size_t> cycle;
    for (unsigned round = 0; round < rounds; ++round) {
        for (std::size_t i = 0; i < weights.size(); ++i) {
            if (round < weights[i]) cycle.push_back(i);
        }
    }
    return cycle;
}
```

权重 `{1, 2}` 产生 `{0, 1, 1}`。执行机会需要对应相同有效服务量，才可以从次数比例推导 CPU 时间比例；权重很大时应使用计数式实现，避免展开整个周期。

## MLQ 与 MLFQ：分类队列与服务历史

### MLQ：固定分组

MLQ（Multilevel Queue，多级队列）按交互、批处理或业务类别分队列，每个队列内部可以使用不同策略。

队列之间若采用严格优先级，低等级可能长期没有服务；若分配固定份额或保留预算，就可以得到不同的隔离效果。**“分多级”没有自动规定级间策略。**

### C++ 实现：MLQ 从最高非空队列取任务

```cpp
/**
 * @brief 严格级间优先级的 MLQ，队列下标越小优先级越高。
 * @param queues 输入输出就绪队列，每级内部使用 FIFO。
 * @return 被取出的任务下标；所有队列为空时返回 std::nullopt。
 */
std::optional<std::size_t> pop_mlq(
    std::vector<std::deque<std::size_t>>& queues) {
    for (auto& queue : queues) {
        if (!queue.empty()) {
            const std::size_t index = queue.front();
            queue.pop_front();
            return index;
        }
    }
    return std::nullopt;
}
```

这个函数决定级间顺序；取出后运行到完成还是运行一个时间片，由该级的内部策略决定。若改用级间份额分配，也需要替换这里的严格优先选择。

### MLFQ：通过运行行为调整等级

MLFQ（Multilevel Feedback Queue，多级反馈队列）允许任务在等级之间移动。一个常见教学版本采用：

- 新任务进入最高优先级。
- 高等级非空时优先运行高等级；同级使用 RR。
- 每级拥有时间片和累计服务预算，累计用完预算后降级。
- 周期性提升任务，或用老化纠正长期等待。

这些规则的原理与“累计预算防止主动让出 CPU 来逃避降级”的讨论，见 [OSTEP 的 MLFQ 章节](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched-mlfq.pdf)。

```mermaid
flowchart TD
    A["新任务"] --> Q0["最高队列<br>短时间片，快速试运行"]
    Q0 -->|累计预算耗尽| Q1["中间队列<br>更大的服务预算"]
    Q1 -->|累计预算耗尽| Q2["最低队列<br>按轮转继续执行"]
    Q1 -->|周期提升| Q0
    Q2 -->|周期提升| Q0
```

短任务往往在高等级就完成，持续消耗 CPU 的任务逐步下移。提升机制让任务能重新竞争，也能适应一个程序从批处理阶段切换到交互阶段。

### 几何预算为什么有用

考虑无提升、每级预算等于时间片的简单版本：

$$
q_k=2^kq_0,\qquad k=0,1,2,\ldots
$$

经过第 0 到第 $k$ 级，任务累计最多获得：

$$
\sum_{j=0}^{k}q_j=q_0(2^{k+1}-1).
$$

因此预算随等级成倍增长，任务无需在每个微小长度上单独建队列，就能得到按执行规模逐步分类的效果。实际实现只有有限级，最底层通常继续轮转；不同系统也可能让“时间片”与“该级累计预算”分别配置。

### 为什么不能只看最后一次时间片

若规则是“只要主动让出 CPU 就不降级”，任务可以每次在用完时间片之前主动退出，再回来继续享受高优先级。

更稳妥的记账方式是累计该级实际用掉的 CPU 时间。阻塞或主动让出可以保留剩余额度，但不无条件清零已经消耗的额度。

MLFQ 利用的是行为反馈，没有精确长度预测。它也不是对所有工作负载都最小化平均周转的定理；预算、提升周期和 I/O 处理方式都必须作为算法的一部分公开。

### C++ 实现：按累计服务扣除本级预算

下面实现 MLFQ 的关键记账步骤。预算同时作为该级时间片；新任务以 `mLevel=0,mUsed=0` 进入，队列选择使用上面的 `pop_mlq()`。

```cpp
/** @brief MLFQ 任务在当前等级累计使用的服务量。 */
struct FeedbackState {
    Time mRemaining;
    std::size_t mLevel = 0;
    Time mUsed = 0;
};

/**
 * @brief 记录一次实际服务，累计预算耗尽后降级，最低级继续轮转。
 * @param state 输入输出任务状态，必须尚未完成。
 * @param elapsed 本次实际执行时间，不超过剩余量和本级剩余额度。
 * @param budgets 各级正预算，下标越小优先级越高。
 * @throws std::invalid_argument 状态、预算或本次执行时间不合法。
 */
void account_mlfq(FeedbackState& state, Time elapsed,
                  const std::vector<Time>& budgets) {
    if (state.mLevel >= budgets.size() ||
        std::any_of(budgets.begin(), budgets.end(), [](Time x) { return x <= 0; })) {
        throw std::invalid_argument("MLFQ 等级或预算不合法");
    }
    const Time budget = budgets[state.mLevel];
    if (state.mUsed < 0 || state.mUsed >= budget || elapsed <= 0 ||
        elapsed > state.mRemaining || elapsed > budget - state.mUsed) {
        throw std::invalid_argument("MLFQ 服务量不合法");
    }
    state.mRemaining -= elapsed;
    state.mUsed += elapsed;
    if (state.mRemaining > 0 && state.mUsed == budget) {
        state.mLevel = std::min(state.mLevel + 1, budgets.size() - 1);
        state.mUsed = 0;
    }
}

/**
 * @brief 周期提升时重建当前就绪队列，清零本级累计预算。
 * @param states 输入输出全部任务状态。
 * @param ready 当前就绪任务下标，顺序作为提升后的 FIFO 顺序。
 * @param levels 正队列级数，调用者负责保证 ready 下标合法且唯一。
 * @return 提升后的队列，未完成就绪任务均位于最高级。
 */
std::vector<std::deque<std::size_t>> boost_mlfq(
    std::vector<FeedbackState>& states, const std::vector<std::size_t>& ready,
    std::size_t levels) {
    if (levels == 0) throw std::invalid_argument("至少需要一级队列");
    std::vector<std::deque<std::size_t>> queues(levels);
    for (const std::size_t index : ready) {
        auto& state = states.at(index);
        if (state.mRemaining > 0) {
            state.mLevel = 0;
            state.mUsed = 0;
            queues[0].push_back(index);
        }
    }
    return queues;
}
```

主动阻塞或被更高等级抢占后，应保留 `mUsed`；恢复时继续扣除剩余预算。周期提升则显式重建队列。调用者还要在到达和解除阻塞事件中维护成员关系，避免同一任务重复入队。

## LAS / FB：按累计服务量优先试跑

### 不知道剩余长度，还能利用什么信息

MLFQ 用运行历史调整等级，LAS 则直接比较每个任务已经获得了多少服务。LAS（Least Attained Service，最少已获服务优先）希望在不知道总长度的情况下，让尚未充分试跑的任务先获得服务，短任务有机会较早完成。

例如，A 已经运行 10 ms 仍未完成，B 刚到达。调度器不知道谁会先结束，但知道 A 已经用过 10 ms、B 还没有运行过。LAS 会先尝试 B；如果 B 很快结束，就避免让它一直跟在 A 后面等待。这样的选择利用了**已服务量这一条可观察信息**，不要求预测剩余长度。

沿用开头的 $s_i(t)$ 表示累计服务量，也称**服务年龄**。排队 100 ms 却没运行过，服务年龄仍然为 0；任务被抢占或阻塞时，服务年龄保持不变，恢复后继续累计。

### 先服务最年轻的一组，追平后一起推进

当前活跃集合 $\mathcal B(t)$ 非空时，定义：

$$
u_{\min}(t)=\min_{j\in\mathcal B(t)}s_j(t),
\qquad
\mathcal H(t)=\{i\in\mathcal B(t):s_i(t)=u_{\min}(t)\}.
$$

$\mathcal H(t)$ 就是当前累计服务量最少的任务集合。只有一个最小者时，它独占处理器；多个任务并列时，本文采用连续 FB（Foreground–Background，前台—后台）模型，让它们等分服务：

$$
\frac{\mathrm ds_i(t)}{\mathrm dt}
=\begin{cases}
1/\lvert\mathcal H(t)\rvert,&i\in\mathcal H(t),\\
0,&i\notin\mathcal H(t).
\end{cases}
$$

处理器总速度仍为 1。与 PS 的区别是：PS 对全部活跃任务共享，FB 只对**服务年龄最小的一组**共享。这里 LAS / FB 的规则与同龄共享约定，可参见 Wierman 等人的[原始研究论文](https://www.cs.cmu.edu/~harchol/Papers/conjecture.pdf)。

随着最年轻的一组运行，它们会追上原来等待的下一组任务，届时重新计算 $\mathcal H(t)$，把追平者合并起来。若当前最年轻的 $m$ 个任务年龄为 $u$，下一组年龄为 $v>u$，在没有新到达和任务完成的情况下，追平需要：

$$
h_{\mathrm{catch}}=\frac{v-u}{1/m}=m(v-u).
$$

例如两个年龄为 0 的任务追赶一个年龄为 2 的任务，二者各以 $1/2$ 速度推进，需要 4 单位真实时间。期间若有任务完成，或新任务到达，就先处理该事件，再重新计算集合与速率。

### 三个任务的执行过程

取三个任务：

| 任务 | 到达时刻 | 实际总服务量 |
| --- | --- | --- |
| A | 0 | 6 |
| B | 2 | 1 |
| C | 3 | 4 |

这里列出总服务量是为了复算完成时刻；LAS 选择任务时只使用已经获得的服务量，不读取总长度。

| 时间区间 | 获得服务的任务 | 服务年龄的变化与原因 |
| --- | --- | --- |
| $[0,2)$ | A | 只有 A，$s_A$ 从 0 增加到 2 |
| $[2,3)$ | B | B 的年龄为 0，小于 A 的 2；运行 1 单位后完成 |
| $[3,5)$ | C | C 从年龄 0 开始试跑，运行 2 单位后追平 A |
| $[5,9)$ | A、C 各以 $1/2$ 速度运行 | 二者年龄都从 2 增加到 4，C 完成 |
| $[9,11)$ | A | A 从年龄 4 增加到 6，完成 |

所以完成时刻为：

$$
C_A=11,\qquad C_B=3,\qquad C_C=9.
$$

时刻 5 最能体现 LAS 与 SRPT 的区别：A、C 的已服务量都是 2，因此 FB 让它们共享；但它们的剩余量分别为 4、2，知道真实剩余量的 SRPT 会先完成 C。**已经执行得少，不等于剩余工作少。**

### 与 MLFQ、比例公平的关系

可以把某些 MLFQ 设计理解为用离散等级划分服务年龄。例如前面的几何预算累计形成 $q_0,3q_0,7q_0,\ldots$ 这样的边界，优先服务处于较年轻等级的任务。LAS 则直接比较精确服务年龄，不需要先分桶。

但 MLFQ 的同级轮转、周期提升、I/O 反馈和最低级规则都会改变选择结果，所以具体 MLFQ 不自动等于 LAS，也不能直接继承 LAS 的性能结论。

LAS 在这里属于按服务历史决策的策略。它没有规定每个任务始终获得一个固定权重份额；持续到来的年轻任务可能推迟老任务，因而也没有普遍的确定性等待上界。它是否改善平均周转，取决于服务年龄对剩余工作的提示作用，见[调度与排队论中的 LAS 分析](/blog/math-algorithms/Scheduling-Queueing#las-fb服务年龄什么时候值得优先)。

### C++ 实现：找出最小服务年龄集合

下面实现选择步骤，输入只包含当前就绪任务的累计服务量。返回全部并列最小者，避免把 FB 的同龄共享误写成任意选一个任务后一直运行到完成。

```cpp
/**
 * @brief 找出累计服务量最少的全部就绪任务。
 * @param attained 当前就绪任务的非负整数服务量，不包含排队时间。
 * @return 最小服务年龄任务的下标；空输入返回空集合。
 * @throws std::invalid_argument 存在负服务量。
 */
std::vector<std::size_t> las_frontier(const std::vector<Time>& attained) {
    if (attained.empty()) return {};
    if (std::any_of(attained.begin(), attained.end(),
                    [](Time value) { return value < 0; })) {
        throw std::invalid_argument("已服务量不能为负");
    }
    const auto minimum = *std::min_element(attained.begin(), attained.end());
    std::vector<std::size_t> frontier;
    for (std::size_t i = 0; i < attained.size(); ++i) {
        if (attained[i] == minimum) frontier.push_back(i);
    }
    return frontier;
}
```

输入 `{2, 0, 0}` 返回 `{1, 2}`；让这两个任务各获得 2 单位服务后，输入变为 `{2, 2, 2}`，返回集合扩展为 `{0, 1, 2}`。一次扫描选择的时间复杂度为 $O(N)$，返回集合最多占用 $O(N)$ 空间。

连续 FB 模拟需要由外层按上面的速率推进，并在到达、完成或年龄追平时重算集合。实际单核可在最年轻组内用小时间片轮转，每次执行后更新已服务量并重新选择；有限时间片实现只是连续 FB 的离散近似。

## 彩票调度：公平份额变成中奖概率

给任务 $i$ 分配 $w_i$ 张票，每次从所有活跃票中随机抽取获胜者。在参与者集合与票数固定、每次都使用相同服务量且独立抽签时：

$$
\theta_i=\frac{w_i}{\sum_jw_j},\qquad
X_i\sim\operatorname{Binomial}(K,\theta_i).
$$

$X_i$ 表示 $K$ 次抽签中任务 $i$ 获胜次数。由二项分布：

$$
\mathbb E[X_i]=K\theta_i,\qquad
\operatorname{Var}(X_i)=K\theta_i(1-\theta_i).
$$

份额估计 $X_i/K$ 的标准差为 $\sqrt{\theta_i(1-\theta_i)/K}$，随着观察窗口按 $1/\sqrt K$ 缩小。

例如 $\theta_i=0.1$、$K=100$，期望获胜 10 次，标准差为 3 次。这个窗口内实际得到 7 次或 13 次并不奇怪。

连续 $K$ 次未中奖的概率为：

$$
\Pr(X_i=0)=(1-\theta_i)^K.
$$

正概率意味着它没有有限的确定性等待上界；固定正份额下，无限次都不中奖的概率才趋于零。彩票与份额分配机制的说明见 [OSTEP 比例份额调度](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched-lottery.pdf)。

如果获胜者有时只运行很小一段就阻塞，中奖次数比例就不再直接等于实际 CPU 时间比例，需要额外按实际消耗记账。

### C++ 实现：在总票数范围内均匀抽签

```cpp
/**
 * @brief 进行一次彩票调度，0 票参与者不会被选中。
 * @param tickets 当前可运行参与者的票数。
 * @param random 输入输出随机数引擎，由调用者持有。
 * @return 获胜下标；总票数为 0 时返回 std::nullopt。
 * @throws std::invalid_argument 总票数超过 64 位无符号整数范围。
 */
std::optional<std::size_t> lottery_pick(
    const std::vector<std::uint64_t>& tickets, std::mt19937_64& random) {
    std::uint64_t total = 0;
    for (const auto count : tickets) {
        if (count > std::numeric_limits<std::uint64_t>::max() - total) {
            throw std::invalid_argument("总票数溢出");
        }
        total += count;
    }
    if (total == 0) return std::nullopt;
    std::uniform_int_distribution<std::uint64_t> distribution(0, total - 1);
    std::uint64_t selected = distribution(random);
    for (std::size_t i = 0; i < tickets.size(); ++i) {
        if (selected < tickets[i]) return i;
        selected -= tickets[i];
    }
    return std::nullopt;
}
```

不要用一个随机整数直接对总票数取模来替代均匀分布器，否则随机范围不能整除总票数时会引入偏差。固定随机种子可以复现实验，但测试不应把一次抽签结果当成长时期份额保证。

## Stride：用确定性步长减少随机波动

Stride scheduling（步幅调度）为每个任务维护：

$$
\mathrm{stride}_i=\frac K{w_i},\qquad \mathrm{pass}_i.
$$

这里 $K>0$ 是缩放常数，与前一节的抽签次数无关。每次选择 `pass` 最小的任务，运行一个固定服务单位，再执行：

$$
\mathrm{pass}_i\leftarrow\mathrm{pass}_i+\mathrm{stride}_i.
$$

例如权重 $w_A:w_B=1:2$，取 $K=6$，步长为 6 和 3，初值均为 0，同分先选 A：

| 轮次 | 选择前 $(\mathrm{pass}_A,\mathrm{pass}_B)$ | 运行者 | 选择后 |
| --- | --- | --- | --- |
| 1 | $(0,0)$ | A | $(6,0)$ |
| 2 | $(6,0)$ | B | $(6,3)$ |
| 3 | $(6,3)$ | B | $(6,6)$ |
| 4 | $(6,6)$ | A | $(12,6)$ |

三个服务单位形成一次 $1:2$ 分配。直觉上，要让各任务的 `pass` 保持相近，运行次数 $n_i$ 就应满足：

$$
n_i\frac K{w_i}\approx n_j\frac K{w_j}
\quad\Longrightarrow\quad
\frac{n_i}{n_j}\approx\frac{w_i}{w_j}.
$$

若实际运行时间可变，应按实际服务量更新计数，而不是每被选中一次就机械增加同样的步长。新任务也不能一律从 0 开始，否则老任务的 `pass` 已很大时，新任务会获得不合理的连续补偿。动态加入、离开和份额调整的完整处理见 [Waldspurger 与 Weihl 的原始报告](https://www.waldspurger.org/carl/papers/stride-mit-tm528.pdf)。

### C++ 实现：选择最小 pass，并按实际服务量增加

```cpp
/** @brief 静态活跃集合中一个 Stride 参与者的状态。 */
struct StrideState {
    long double mWeight;
    long double mPass = 0;
};

/**
 * @brief 执行一次固定服务量的 Stride 选择，缩放常数取 1。
 * @param states 输入输出当前持续活跃参与者状态。
 * @param service 本次实际提供的正服务量。
 * @return 被选择的下标；集合为空时返回 std::nullopt。
 */
std::optional<std::size_t> stride_step(std::vector<StrideState>& states,
                                      long double service) {
    require_positive(service);
    if (states.empty()) return std::nullopt;
    for (const auto& state : states) require_positive(state.mWeight);
    const auto best = std::min_element(states.begin(), states.end(),
        [](const auto& lhs, const auto& rhs) { return lhs.mPass < rhs.mPass; });
    const std::size_t index = static_cast<std::size_t>(best - states.begin());
    best->mPass += service / best->mWeight;
    return index;
}
```

这里使用浮点虚拟时间避免整数除法截断，适合小规模教学。动态加入时需选择与当前虚拟进度一致的初值；长期运行还需要处理计数精度和统一归一化。

## CFS 思路：按权重累计虚拟运行时间

CFS（Completely Fair Scheduler）用虚拟运行时间衡量“按权重归一化后已经执行了多少”：

$$
\Delta v_i=\Delta t_i\frac{w_{\mathrm{ref}}}{w_i}.
$$

这里 $w_{\mathrm{ref}}$ 是参考权重，只影响虚拟时间的统一尺度。较大权重的任务在真实执行相同时，虚拟时间增长较慢，因此可以更频繁地获得 CPU。

教学上可把核心选择理解为：优先执行 $v_i$ 较小者，让各任务的归一化进度趋于一致。若两个持续活跃任务的 $v_i$ 长期接近，就有 $s_i/w_i\approx s_j/w_j$。

实际设计还包括调度粒度、任务唤醒、分组、多核和迁移，不能用一个最小堆公式完整替代。这里解释的是 CFS 的设计思想；Linux 公平调度也在向 EEVDF 演进，具体实现应以目标内核版本为准。上述范围与原理可对照 [Linux CFS 文档](https://docs.kernel.org/scheduler/sched-design-CFS.html)（核对日期：2026-11-14）。

### C++ 实现：虚拟运行时间的选择与更新

```cpp
/** @brief CFS 思路的教学状态，候选向量只包含当前可运行者。 */
struct CfsState {
    long double mWeight;
    long double mVruntime;
};

/**
 * @brief 从当前可运行者中选择虚拟运行时间最小者。
 * @param ready 只读候选状态，同分保留输入顺序。
 * @return 候选下标；无候选时返回 std::nullopt。
 */
std::optional<std::size_t> pick_cfs(const std::vector<CfsState>& ready) {
    if (ready.empty()) return std::nullopt;
    const auto best = std::min_element(ready.begin(), ready.end(),
        [](const auto& lhs, const auto& rhs) {
            return lhs.mVruntime < rhs.mVruntime;
        });
    return static_cast<std::size_t>(best - ready.begin());
}

/**
 * @brief 按实际执行时间更新虚拟运行时间。
 * @param state 输入输出运行者状态。
 * @param elapsed 实际执行的正时间长度。
 * @param reference_weight 正参考权重，只决定统一尺度。
 */
void account_cfs(CfsState& state, long double elapsed,
                 long double reference_weight = 1) {
    require_positive(state.mWeight);
    require_positive(elapsed);
    require_positive(reference_weight);
    state.mVruntime += elapsed * (reference_weight / state.mWeight);
}
```

选择与记账分别对应“找最小虚拟进度”和“按权重归一实际消耗”。真实调度粒度、唤醒放置和组调度需要额外状态。

## EEVDF：有资格以后，再比较虚拟截止时间

EEVDF（Earliest Eligible Virtual Deadline First）把两个判断分开：

- **资格**：相对于理想份额，这个任务是否已经拿多了资源。
- **顺序**：在有资格的任务中，哪一个服务请求的虚拟截止时间最早。

以参考权重归一为 1 的简化记账模型说明。令 $V$ 为系统虚拟时间，$v_i$ 为任务虚拟运行时间，可以用：

$$
\ell_i=w_i(V-v_i)
$$

表示服务差额。$\ell_i\ge0$ 意味着该任务没有超额，具备资格；$\ell_i<0$ 则意味着已经领先。

若本次服务请求的虚拟起点为 $v_i^{\mathrm{start}}$，请求执行量为 $q_i$，则虚拟截止标签为：

$$
d_i^{\mathrm v}=v_i^{\mathrm{start}}+\frac{q_i}{w_i}.
$$

这个标签按当前服务请求计算；不应每运行一点，就无条件把整个请求从新的起点重新计算一遍。

例如所有权重为 1，$V=10$：

| 任务 | 当前 $v_i$ | 请求起点 | 请求量 | 虚拟截止标签 | 有资格吗 |
| --- | --- | --- | --- | --- | --- |
| A | 9 | 9 | 4 | 13 | 有 |
| B | 10 | 10 | 1 | 11 | 有 |
| C | 12 | 12 | 1 | 13 | 没有 |

只比较虚拟运行时间会先选 A；上述 EEVDF 规则则在合格的 A、B 中选截止标签更早的 B。它让短服务请求获得较好的响应，同时用资格条件约束长期份额。

这里的**虚拟截止时间不是墙上时钟的截止期**，也不证明业务任务一定在某时刻完成。Linux 对资格、唤醒和服务差额还有具体实现规则，见 [EEVDF 官方说明](https://docs.kernel.org/scheduler/sched-eevdf.html)（核对日期：2026-11-14）。真正的硬截止期问题见[实时调度](/blog/math-algorithms/Realtime-Scheduling)。

### C++ 实现：先筛资格，再比较当前请求的截止标签

```cpp
/** @brief 一个已经创建服务请求的 EEVDF 教学状态。 */
struct EevdfState {
    long double mVruntime;
    long double mVirtualDeadline;
};

/**
 * @brief 为一个新的服务请求创建固定虚拟截止标签。
 * @param request_start 请求开始时的虚拟运行时间。
 * @param request_size 本次请求的正实际服务量。
 * @param weight 正服务权重。
 * @return 请求状态；本请求未结束前保留该截止标签。
 */
EevdfState make_eevdf_request(long double request_start,
                             long double request_size, long double weight) {
    require_positive(request_size);
    require_positive(weight);
    return {request_start, request_start + request_size / weight};
}

/**
 * @brief 在 v <= V 的候选中选择虚拟截止时间最早者。
 * @param ready 当前可运行者与当前请求标签，不修改输入。
 * @param virtual_time 系统当前虚拟时间 V。
 * @return 合格候选下标；没有合格候选时返回 std::nullopt。
 */
std::optional<std::size_t> pick_eevdf(const std::vector<EevdfState>& ready,
                                    long double virtual_time) {
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < ready.size(); ++i) {
        if (ready[i].mVruntime > virtual_time) continue;
        if (!best || ready[i].mVirtualDeadline < ready[*best].mVirtualDeadline) {
            best = i;
        }
    }
    return best;
}
```

系统虚拟时间、服务后虚拟进度以及睡眠 / 唤醒的处理由外层维护。若返回空值，外层需要检查虚拟时间推进或候选状态，不能随意绕过资格条件选择一个领先者。

## GPS 与 WFQ：把公平共享用于网络包

### 理想流体与不可拆分的数据包

GPS（Generalized Processor Sharing，广义处理器共享）把带宽 $B$ 看成连续可分资源。当前有积压的流组成集合 $\mathcal B(t)$，流 $i$ 的速率为：

$$
b_i(t)=B\frac{w_i}{\sum_{j\in\mathcal B(t)}w_j}.
$$

网络链路一次发送一个包，不能真的同时发送每个包的一小部分。WFQ（Weighted Fair Queueing，加权公平队列）用虚拟完成标签近似这种理想顺序。

### C++ 实现：计算 GPS 的瞬时带宽

```cpp
/**
 * @brief 计算理想 GPS 参考系统中各积压流的瞬时带宽。
 * @param active_weights 当前积压流的正权重，不包含空闲流。
 * @param bandwidth 链路的正总带宽，例如字节每秒。
 * @return 与输入顺序对应的各流速率。
 */
std::vector<long double> gps_rates(
    const std::vector<long double>& active_weights, long double bandwidth) {
    require_positive(bandwidth);
    long double total = 0;
    for (const auto weight : active_weights) {
        require_positive(weight);
        total += weight;
    }
    std::vector<long double> rates;
    if (active_weights.empty()) return rates;
    require_positive(total);
    for (const auto weight : active_weights) {
        rates.push_back(bandwidth * (weight / total));
    }
    return rates;
}
```

这些是流体参考速率。若链路实际一次发送完整数据包，需要下面的包选择规则来近似参考模型。

### 虚拟完成标签

流 $i$ 的第 $k$ 个包在 $a_i^k$ 到达，长度为 $L_i^k$，前一个包的标签为 $F_i^{k-1}$。定义：

$$
F_i^k=\max\left(F_i^{k-1},V(a_i^k)\right)+\frac{L_i^k}{w_i}.
$$

- 前一项使同一流的包依次推进，也防止空闲已久的流凭过小的历史标签获得无界补偿。
- $L_i^k/w_i$ 表示按份额归一后的工作量。
- 链路空闲时，从已到达的候选包中选虚拟完成标签最小者发送。

在 GPS 参考模型忙碌时，虚拟时间按 $\mathrm dV/\mathrm dt=B/\sum_{j\in\mathcal B_{\mathrm{GPS}}(t)}w_j$ 推进。集合应来自理想参考系统，不能不加区分地替换成实际包队列中的活跃流。

若两条流权重分别为 1 和 2，两个包同在虚拟时间 0 到达、长度都为 1000，标签分别为 1000 和 500，后者先发送。虚拟标签的基础思想见 Demers、Keshav、Shenker 的[公平队列论文](https://people.eecs.berkeley.edu/~sylvia/cs268/papers/FQ1989.pdf)。

维护候选标签通常需要有序结构；实现精确参考时钟还要处理活跃集合变化。需要低成本近似时，DRR 提供另一种思路。

### C++ 实现：WFQ 标签生成与队首选择

```cpp
/** @brief 每条非空流当前队首包的虚拟完成标签。 */
struct TaggedPacket {
    std::size_t mFlow;
    long double mFinish;
};

/**
 * @brief 生成一个包的 WFQ 标签，并更新该流的末尾标签。
 * @param flow 流标识。
 * @param length 正包长，以字节表示。
 * @param weight 流的正权重。
 * @param virtual_arrival 包到达时 GPS 参考系统的虚拟时间。
 * @param previous_finish 输入输出该流上一个包的完成标签。
 * @return 新包标签，外层按流维护 FIFO 包队列。
 */
TaggedPacket tag_wfq_packet(std::size_t flow, long double length,
                            long double weight, long double virtual_arrival,
                            long double& previous_finish) {
    require_positive(length);
    require_positive(weight);
    previous_finish = std::max(previous_finish, virtual_arrival) + length / weight;
    return {flow, previous_finish};
}

/**
 * @brief 选择所有非空流的队首包中完成标签最小者。
 * @param heads 每条流最多一个队首包，输入顺序用于同分处理。
 * @return heads 中的下标；没有包时返回 std::nullopt。
 */
std::optional<std::size_t> pick_wfq(const std::vector<TaggedPacket>& heads) {
    if (heads.empty()) return std::nullopt;
    const auto best = std::min_element(heads.begin(), heads.end(),
        [](const auto& lhs, const auto& rhs) { return lhs.mFinish < rhs.mFinish; });
    return static_cast<std::size_t>(best - heads.begin());
}
```

外层在一个包发送完后才选择下一包，并把对应流的下一个队首暴露出来。`virtual_arrival` 必须来自 GPS 参考时钟；这个示例把标签计算和包选择写出来，没有把参考时钟近似成真实墙上时间。

## DRR：用累计额度补偿不同长度

DRR（Deficit Round Robin，亏空轮转）为流 $i$ 维护额度 $D_i$ 和每轮新增预算 $Q_i$：

1. 轮到该流时，令 $D_i\leftarrow D_i+Q_i$。
2. 如果队首包长度不超过 $D_i$，发送它并扣减长度；继续检查下一包。
3. 若剩余额度不足，保留额度，等下一轮继续累积。
4. 队列空了则移出活跃列表，并按基本 DRR 规则清零额度。

例如包长 1500、每轮额度 1000：第一轮无法发送，留下 1000；第二轮额度达到 2000，发送后剩余 500。这样不会因为包比单轮预算大，就永远发不出去。

### 一个直接的公平误差界

假设流持续积压、初始额度为 0、每轮都访问一次，经过 $k$ 次完整访问，已发送字节数为 $S_i(k)$。由额度守恒：

$$
S_i(k)=kQ_i-D_i(k).
$$

每次访问结束仍有队首包未发，说明剩余额度不足以发送它。若所有包长不超过 $L_{\max}$：

$$
0\le D_i(k)<L_{\max},
\qquad
kQ_i-L_{\max}<S_i(k)\le kQ_i.
$$

也就是说，在这个持续积压模型中，相对于累计预算的偏差受最大包长约束，不会随轮数线性增长。令 $Q_i$ 与 $w_i$ 成比例，就可以得到相应的长期带宽比例。

### 复杂度与延迟边界

若 $Q_i\ge L_{\max}$，每次访问非空流至少发出一个包，轮转维护成本可以摊到实际发送上，得到常见的每包摊销 $O(1)$ 结论。若允许预算任意小，一个大包可能经过很多次空访问才发出，不能把这些访问免费忽略。

大预算减少访问次数，却可能让其他流等待更久。吞吐份额接近公平，并不等于每个包都得到 WFQ 一样的时延界。算法与复杂度条件见 Shreedhar、Varghese 的 [DRR 原论文](https://web.stanford.edu/class/ee384x/EE384X/papers/DRR.pdf)。

### C++ 实现：访问一条流并保留未用完的额度

```cpp
/** @brief DRR 一条流的积压包长和可累计额度。 */
struct DrrFlow {
    Time mQuantum;
    Time mDeficit = 0;
    std::deque<Time> mPackets;
};

/**
 * @brief 完成一轮对某条非空流的访问，发送所有额度允许的队首包。
 * @param flow 输入输出流状态；包长为正，空流额度重置为 0。
 * @return 本次访问发送的包长，顺序与原 FIFO 队列相同。
 * @throws std::invalid_argument 参数不合法或额度累加溢出。
 */
std::vector<Time> visit_drr(DrrFlow& flow) {
    if (flow.mQuantum <= 0 || flow.mDeficit < 0) {
        throw std::invalid_argument("DRR 额度不合法");
    }
    if (flow.mPackets.empty()) {
        flow.mDeficit = 0;
        return {};
    }
    if (flow.mQuantum > std::numeric_limits<Time>::max() - flow.mDeficit) {
        throw std::invalid_argument("DRR 额度溢出");
    }
    flow.mDeficit += flow.mQuantum;
    std::vector<Time> sent;
    while (!flow.mPackets.empty()) {
        const Time length = flow.mPackets.front();
        if (length <= 0) throw std::invalid_argument("包长必须为正");
        if (length > flow.mDeficit) break;
        flow.mDeficit -= length;
        sent.push_back(length);
        flow.mPackets.pop_front();
    }
    if (flow.mPackets.empty()) flow.mDeficit = 0;
    return sent;
}
```

外层对活跃流做轮转，移除空流。这个函数每访问一次增加一次预算；不应每检查一个包就再次增加预算，否则一条流会获得过多服务。

## 这些方案怎样放在一起理解

| 主要需求 | 可作为起点的策略 | 要实际测量的量 |
| --- | --- | --- |
| 每个任务较快获得一次执行机会 | RR | 首次响应、队列长度、切换成本 |
| 没有长度信息，希望照顾交互任务 | MLFQ | 各级累计预算、提升周期、长任务等待 |
| 没有长度信息，希望优先试跑尚未充分服务的任务 | LAS / FB | 累计服务量、同龄共享、长任务周转与尾延迟 |
| 简单表达不同用户的份额 | 彩票、Stride、加权共享 | 服务比例、短窗口波动、动态加入行为 |
| 同时考虑长期份额和短请求响应 | 虚拟时间、EEVDF 思路 | 服务差额、请求粒度、唤醒行为 |
| 按字节公平地发送不同大小的包 | WFQ、DRR | 带宽份额、包延迟、每包调度成本 |

比例份额策略把已经使用的资源与应得份额进行比较；MLFQ、LAS 等反馈或年龄策略则用服务历史调整优先级。两者可以结合，但要分别明确份额与响应目标。记账单位可以是时间、字节或计算量，只有当它能合理代表实际消耗时，记账才具有工程意义。

## 编译与核对各策略的关键行为

把本文代码块依次放入 `fair_scheduling.cpp`，追加下面的入口。测试分别核对每个策略自己的规则；CFS、EEVDF 和 WFQ 的测试对应其教学选择步骤。

```cpp
/** @brief 核对时间片边界、份额、反馈预算、LAS 集合与虚拟时间选择。 */
int main() {
    const std::vector<CpuJob> jobs{{0, 8}, {1, 4}, {2, 2}, {3, 1}};
    const auto trace = schedule_rr(jobs, 2);
    std::vector<Time> completion(jobs.size(), -1);
    for (const auto& slice : trace) {
        assert(slice.mEnd - slice.mBegin <= 2);
        completion[slice.mJob] = slice.mEnd;
    }
    assert((completion == std::vector<Time>{15, 11, 6, 9}));
    const auto boundary = schedule_rr({{0, 2}, {1, 1}}, 1);
    assert(boundary[1].mJob == 1 && boundary[1].mBegin == 1);

    std::vector<ShareState> shares{{1}, {2}};
    advance_ps(shares, 3);
    assert(shares[0].mService == 1 && shares[1].mService == 2);
    assert((wrr_cycle({1, 2}) == std::vector<std::size_t>{0, 1, 1}));

    std::vector<std::deque<std::size_t>> queues{{}, {7}, {8}};
    assert(pop_mlq(queues) == 7);
    FeedbackState feedback{20};
    account_mlfq(feedback, 1, {2, 4, 8});
    assert(feedback.mLevel == 0 && feedback.mUsed == 1);
    account_mlfq(feedback, 1, {2, 4, 8});
    assert(feedback.mLevel == 1 && feedback.mUsed == 0);
    std::vector<FeedbackState> states{feedback};
    const auto boosted = boost_mlfq(states, {0}, 3);
    assert(states[0].mLevel == 0 && boosted[0].front() == 0);

    assert((las_frontier({2, 0, 0}) == std::vector<std::size_t>{1, 2}));
    assert((las_frontier({2, 2, 2}) == std::vector<std::size_t>{0, 1, 2}));
    assert(las_frontier({}).empty());

    std::mt19937_64 random(42);
    assert(lottery_pick({0, 10, 0}, random) == 1);
    assert(!lottery_pick({0, 0}, random));
    std::vector<StrideState> stride{{1}, {2}};
    std::vector<int> count(2, 0);
    for (int i = 0; i < 6; ++i) ++count[*stride_step(stride, 1)];
    assert(count[0] == 2 && count[1] == 4);

    std::vector<CfsState> cfs{{1, 0}, {2, 0}};
    account_cfs(cfs[0], 2);
    account_cfs(cfs[1], 2);
    assert(pick_cfs(cfs) == 1);
    const std::vector<EevdfState> eevdf{
        make_eevdf_request(9, 4, 1), make_eevdf_request(10, 1, 1),
        make_eevdf_request(12, 1, 1),
    };
    assert(pick_eevdf(eevdf, 10) == 1);

    const auto rates = gps_rates({1, 2}, 3000);
    assert(rates[0] == 1000 && rates[1] == 2000);
    long double finish_a = 0;
    long double finish_b = 0;
    const std::vector<TaggedPacket> heads{
        tag_wfq_packet(0, 1000, 1, 0, finish_a),
        tag_wfq_packet(1, 1000, 2, 0, finish_b),
    };
    assert(pick_wfq(heads) == 1);
    DrrFlow flow{1000, 0, {1500, 1500}};
    assert(visit_drr(flow).empty() && flow.mDeficit == 1000);
    assert((visit_drr(flow) == std::vector<Time>{1500}));
    assert(flow.mDeficit == 500);
    assert((visit_drr(flow) == std::vector<Time>{1500}));
    assert(flow.mDeficit == 0 && flow.mPackets.empty());
    return 0;
}
```

```shell
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic fair_scheduling.cpp -o fair_scheduling
./fair_scheduling
```

程序正常退出表示断言通过。要把选择步骤接入完整系统，需要由事件循环维护任务就绪、阻塞、完成和预算补充；每个步骤使用的状态含义已经在对应小节中声明。
