---
title: 经典单机调度：FCFS、SJF、SRTF、优先级与 HRRN
date: 2026-11-14
tags: [调度算法, FCFS, SJF, SRTF, HRRN, 贪心, 数学证明]
summary: 从任务模型与评价指标出发，逐节解释先到先服务、后到先服务、短作业优先、最短剩余时间、加权排序、优先级与 HRRN，配套各策略的 C++17 实现、交换证明、手算结果和反例。
series: 调度算法与数学分析
seriesOrder: 1
---

# 经典单机调度：FCFS、SJF、SRTF、优先级与 HRRN

假设一台处理器上同时排着一个 10 秒任务和两个 1 秒任务。先做长任务，三个任务在第 10、11、12 秒完成；先做短任务，完成时刻变成第 1、2、12 秒。整批任务都花 12 秒，但平均完成时间分别为 11 秒和 5 秒。

**排序改变的是“大家累计等了多久”，即使总工作量没有改变。** 本篇从这个现象推导经典规则，并在每个策略后面直接给出对应的 C++17 实现。

## 模型与比较口径

### 任务、服务量与运行方式

这里研究“一台处理器下一刻运行谁”。把任务分配到不同处理器，是另一层决策，见[负载均衡](/blog/math-algorithms/Load-Balancing)。负载均衡里的轮询是轮流选择服务器，CPU 调度里的轮转则是轮流给任务执行时间。

默认单机、单位速度、独立任务，每个任务只有一段 CPU 服务，没有 I/O 和切换成本。任务必须到达后才能执行。

| 符号 | 含义 |
| --- | --- |
| $a_i$ | 到达时刻，也称释放时刻 |
| $p_i>0$ | 实际占用处理器的总时间，不含排队 |
| $b_i$ | 第一次获得处理器的时刻 |
| $C_i$ | 完成时刻 |
| $s_i(t)$ | 到时刻 $t$ 累计获得的服务量 |
| $r_i(t)=p_i-s_i(t)$ | 剩余处理时间 |
| $w_i>0$ | 延迟成本权重，见 WSPT |

- **非抢占**：选中后运行到完成。
- **抢占恢复**：可以暂停，恢复时继续剩余工作。
- **在线**：只能利用已经到达的信息；到达时知道任务长度，仍然可以是在线算法。
- **工作保持**：有任务可执行就不故意空闲。

### 完成、周转、等待与首次响应

$$
T_i=C_i-a_i,\qquad W_i=T_i-p_i,\qquad R_i=b_i-a_i.
$$

- **周转时间 $T_i$**：从到达到完成，衡量整个任务的端到端延迟。
- **等待时间 $W_i$**：任务可执行但没有获得处理器的累计时间，包含抢占后的等待。
- **首次响应时间 $R_i$**：从到达到第一次运行，不包含之后再次等待的时间。

操作系统教材的 response time 常指首次响应，排队论常指到达至完成的逗留时间，本系列用中文名称区分。

对固定任务集合，$\sum_i a_i$ 与 $\sum_i p_i$ 是常数，因此最小化总完成时间、总周转和总等待等价，但与最小化首次响应不同。还可以看**减速比** $Z_i=T_i/p_i$：同样等待 10 秒，对 1 秒任务和 100 秒任务的相对影响很不一样。

单机全部同时到达且无空闲时，整批完工时间总为 $\sum_i p_i$；任务顺序仍会影响平均周转、尾延迟和各任务体验。数学上常用 $\alpha\mid\beta\mid\gamma$ 依次表示机器、约束、目标，例如 $1\parallel\sum C_i$ 就是单机静态总完成时间问题。

下面的在线实现只从已经到达、尚未完成的任务中选择。同分时按到达时刻、输入下标处理；LCFS 的栈顺序会在该节单独说明。

### C++ 示例共用的数据定义

下面各节的函数可以与这段定义放进同一个 `.cpp` 文件；文末给出使用示例。`Job` 保存输入，`Slice` 保存执行片段，任务由输入下标标识，相邻片段之间的空隙表示处理器空闲。

```cpp
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

using Time = std::int64_t;

/** @brief 单段 CPU 任务；优先级数值越小越高。 */
struct Job {
    Time mArrival;
    Time mBurst;
    int mPriority = 0;
    Time mWeight = 1;
};

/** @brief 任务 mJob 在半开区间 [mBegin, mEnd) 内占用处理器。 */
struct Slice {
    std::size_t mJob;
    Time mBegin;
    Time mEnd;
};

/**
 * @brief 验证教学示例的数值范围，并生成稳定的到达顺序。
 * @param jobs 输入任务；到达非负，长度和权重为正。
 * @return 按到达时刻、输入下标排列的任务下标。
 * @throws std::invalid_argument 参数不合法或超过安全数值范围。
 */
std::vector<std::size_t> arrival_order(const std::vector<Job>& jobs) {
    constexpr Time kLimit = 1'000'000'000;
    Time total = 0;
    Time latest = 0;
    for (const auto& job : jobs) {
        if (job.mArrival < 0 || job.mArrival > kLimit ||
            job.mBurst <= 0 || job.mBurst > kLimit - total ||
            job.mWeight <= 0 || job.mWeight > kLimit) {
            throw std::invalid_argument("不合法的任务时间或权重");
        }
        total += job.mBurst;
        latest = std::max(latest, job.mArrival);
    }
    if (latest > kLimit - total) {
        throw std::invalid_argument("最大到达时刻加总服务量不能超过 10^9");
    }
    std::vector<std::size_t> order(jobs.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto lhs, auto rhs) {
        return jobs[lhs].mArrival < jobs[rhs].mArrival;
    });
    return order;
}
```

范围限制使时刻不超过 $10^9$，后面 WSPT 和 HRRN 的交叉乘积不超过 $10^{18}$，可用 64 位整数精确比较。

## FCFS：先到先服务

### 规则与递推

FCFS（First Come First Served）也称 FIFO（First In First Out）。维护到达顺序队列，队首运行到完成，新任务追加到队尾。

把任务按到达顺序编号，设 $C_0=0$，则：

$$
b_i=\max(a_i,C_{i-1}),\qquad
C_i=b_i+p_i,\qquad
W_i=\max(0,C_{i-1}-a_i).
$$

这个递推里有两个分支：上一个任务尚未完成就等待；处理器已经空闲则到达后立即运行。

- 到达事件本来有序时，入队和出队各为 $O(1)$，总模拟成本为 $O(n)$。
- 离线输入无序时，先排序需要 $O(n\log n)$。
- 不依赖任务长度预测，规则容易解释，后来的任务不会插到队列前面。

### 长任务为什么会拖住许多短任务

若 $n$ 个任务都在时刻 0 到达，顺序为 $\pi(1),\ldots,\pi(n)$：

$$
C_{\pi(k)}=\sum_{j=1}^{k}p_{\pi(j)},
\qquad
\sum_{k=1}^{n}C_{\pi(k)}
=\sum_{j=1}^{n}(n-j+1)p_{\pi(j)}.
$$

排在第一位的任务长度被计算了 $n$ 次，因为它不仅影响自己，也影响后面的每个任务。长任务在队首造成的集中等待常称为**护航效应（convoy effect）**；在包含 I/O 的系统里，还可能进一步影响设备利用率。经典 CPU 调度行为见 [OSTEP](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched.pdf)。

在有限任务长度且服务器持续推进的模型下，FCFS 不会让后来者插到已入队任务前面；不过等待时间没有固定上界，前面排多少工作，就可能等多久。

### 适用场景

任务长度相近、切换代价高、顺序语义重要，或者需要一个容易核查的基线时，FCFS 很合适。若一条长请求会堵住大量短请求，则应检查是否能分队列、允许抢占或改变服务粒度。

### C++ 实现：沿到达顺序推进

```cpp
/**
 * @brief 非抢占 FCFS；处理器空闲时跳到下一任务的到达时刻。
 * @param jobs 输入任务，不修改输入。
 * @return 按时间排列的执行片段。
 */
std::vector<Slice> schedule_fcfs(const std::vector<Job>& jobs) {
    const auto order = arrival_order(jobs);
    std::vector<Slice> trace;
    Time now = 0;
    for (const std::size_t index : order) {
        now = std::max(now, jobs[index].mArrival);
        trace.push_back({index, now, now + jobs[index].mBurst});
        now += jobs[index].mBurst;
    }
    return trace;
}
```

循环里的 `max` 直接对应前面递推式的开始时刻，跳过空闲区间。

## LCFS：后到先服务的两种含义

LCFS（Last Come First Served）也称 LIFO，可以用栈理解，但必须说明是否抢占。

- **非抢占 LCFS**：当前任务完成以后，从等待者中选最近到达的任务。
- **抢占恢复 LCFS**：新任务立即打断当前任务；新任务完成后，恢复最近被暂停的任务。

例如 $A=(a=0,p=4)$、$B=(1,2)$、$C=(2,1)$：

| 规则 | 执行时间线 |
| --- | --- |
| 非抢占 LCFS | $A:[0,4)$，$C:[4,5)$，$B:[5,7)$ |
| 抢占恢复 LCFS | $A:[0,1)$，$B:[1,2)$，$C:[2,3)$，$B:[3,4)$，$A:[4,7)$ |

栈的操作简单，新任务也能更快得到服务，但旧任务会被后来者反复推迟，适合作为理解服务次序的对照模型。

### C++ 实现：等待栈与抢占恢复栈

同一时刻到达时先按输入顺序入栈，因此输入中靠后的任务先出栈。下面分别实现非抢占与抢占恢复两种版本。

```cpp
/**
 * @brief 非抢占 LCFS，当前任务完成后再取最近到达的等待者。
 * @param jobs 输入任务，不修改输入。
 * @return 执行片段。
 */
std::vector<Slice> schedule_lcfs(const std::vector<Job>& jobs) {
    const auto order = arrival_order(jobs);
    std::vector<std::size_t> stack;
    std::vector<Slice> trace;
    std::size_t next = 0;
    Time now = 0;
    while (next < order.size() || !stack.empty()) {
        if (stack.empty()) now = std::max(now, jobs[order[next]].mArrival);
        while (next < order.size() && jobs[order[next]].mArrival <= now) {
            stack.push_back(order[next++]);
        }
        const std::size_t index = stack.back();
        stack.pop_back();
        trace.push_back({index, now, now + jobs[index].mBurst});
        now += jobs[index].mBurst;
    }
    return trace;
}

/**
 * @brief 抢占恢复 LCFS，新到达任务压栈并暂停原来的栈顶。
 * @param jobs 输入任务，不修改输入。
 * @return 执行片段；暂停任务的剩余量保存在 remaining 中。
 */
std::vector<Slice> schedule_lcfs_preemptive(const std::vector<Job>& jobs) {
    const auto order = arrival_order(jobs);
    std::vector<Time> remaining;
    for (const auto& job : jobs) remaining.push_back(job.mBurst);
    std::vector<std::size_t> stack;
    std::vector<Slice> trace;
    std::size_t next = 0;
    Time now = 0;
    while (next < order.size() || !stack.empty()) {
        if (stack.empty()) now = std::max(now, jobs[order[next]].mArrival);
        while (next < order.size() && jobs[order[next]].mArrival <= now) {
            stack.push_back(order[next++]);
        }
        const std::size_t index = stack.back();
        Time duration = remaining[index];
        if (next < order.size()) {
            duration = std::min(duration, jobs[order[next]].mArrival - now);
        }
        trace.push_back({index, now, now + duration});
        now += duration;
        remaining[index] -= duration;
        if (remaining[index] == 0) stack.pop_back();
    }
    return trace;
}
```

抢占版的运行者一直保留在栈中，直到剩余量归零才移除；新任务完成以后，自然恢复上一层。

## SJF：最短作业优先

### 选择规则

SJF（Shortest Job First）在处理器空闲时，选择已到达任务中总长度最短者，并运行到完成：

$$
i^*=\arg\min_{i\in\mathcal R(t)}p_i.
$$

也会遇到 SJN、SPN 等名字。静态排序理论中的 **SPT（Shortest Processing Time）** 通常指同样的短处理时间优先顺序。

已知到达事件时，可以用按 $p_i$ 排序的最小堆管理**已经到达**的候选任务，按到达事件逐步接纳，整体成本为 $O(n\log n)$。

### 交换论证：同时到达时为什么最优

考虑单机、所有任务在时刻 0 可用、非抢占、无切换成本，目标为 $\sum_i C_i$。任取一对相邻任务 $i,j$，它们之前已用掉时间 $t$。

若先 $i$ 后 $j$，两者对目标的贡献为：

$$
(t+p_i)+(t+p_i+p_j)=2t+2p_i+p_j.
$$

若交换为先 $j$ 后 $i$：

$$
(t+p_j)+(t+p_j+p_i)=2t+2p_j+p_i.
$$

前一种减去后一种，得到：

$$
\Delta=p_i-p_j.
$$

当 $p_i>p_j$ 时，交换严格改善总完成时间。前面的任务不受影响，后面的任务也不受影响，因为这两项总长度没有变。

因此不断消除“长任务排在短任务前面”的相邻逆序，就得到 SPT：

$$
\boxed{\text{SPT 最小化 }1\parallel\sum_i C_i.}
$$

同一批任务的到达与服务总量固定，它也最小化平均周转和平均等待。这一经典交换论证及其加权推广见 [Elements of Scheduling 第 4 章](https://elementsofscheduling.nl/PDF/Ch04.pdf)。

### 有到达时间时，结论为什么不能照搬

设 $A=(0,100)$，$B=(1,1)$。

- 工作保持的非抢占 SJF 在时刻 0 只能选 A，完成时刻为 $C_A=100,C_B=101$，总和为 $201$。
- 如果预先知道 B 即将到来，可以故意空闲至时刻 1，先做 B，再做 A，完成时刻为 $C_B=2,C_A=102$，总和为 $104$。

第二个方案在有到达时间的离线问题中合法，却不是工作保持策略。这个例子已经足以说明：**“在就绪队列里选最短者”不等于任意释放时间下的全局最优。**

### 长度从哪里来

CPU 调度里常常不知道下一段 CPU burst（两次阻塞之间的执行段）长度，可以用历史指数平滑预测：

$$
\widehat p_{k+1}=\alpha p_k+(1-\alpha)\widehat p_k,
\qquad 0\le\alpha\le1.
$$

$\alpha$ 越大，越重视最近一次；越小，越平滑。

一旦排序依据变成 $\widehat p_i$，真实 $p_i$ 下的最优性便不再成立；特别是把长任务严重低估时，非抢占策略仍可能把队列堵住。

### C++ 实现：只把已到达任务放入长度堆

```cpp
/**
 * @brief 非抢占 SJF，按总长度、到达时刻、输入下标选择任务。
 * @param jobs 输入任务，不修改输入。
 * @return 执行片段。
 */
std::vector<Slice> schedule_sjf(const std::vector<Job>& jobs) {
    const auto order = arrival_order(jobs);
    using Entry = std::tuple<Time, Time, std::size_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> ready;
    std::vector<Slice> trace;
    std::size_t next = 0;
    Time now = 0;
    while (next < order.size() || !ready.empty()) {
        if (ready.empty()) now = std::max(now, jobs[order[next]].mArrival);
        while (next < order.size() && jobs[order[next]].mArrival <= now) {
            const std::size_t index = order[next++];
            ready.emplace(jobs[index].mBurst, jobs[index].mArrival, index);
        }
        const auto [duration, arrival, index] = ready.top();
        static_cast<void>(arrival);
        ready.pop();
        trace.push_back({index, now, now + duration});
        now += duration;
    }
    return trace;
}
```

每个任务入堆、出堆各一次；运行途中到达的任务会在当前任务完成后统一接纳。

## SRTF / SRPT：最短剩余时间优先

### 允许新短任务打断旧长任务

SRTF（Shortest Remaining Time First）与 SRPT（Shortest Remaining Processing Time）在这里指同一种策略：

$$
i^*(t)=\arg\min_{i\in\mathcal R(t)}r_i(t).
$$

它比较的是**剩余长度**，而不是原始长度。一个原本需要 100 秒、已经执行 99 秒的任务，只剩 1 秒，应排在新来的 2 秒任务前面。

在精确已知长度的基础模型中，只需在到达和完成事件重新选择：运行者的剩余长度持续减少，等待者的剩余长度不变；没有新到达时，当前最短者始终保持最短。利用事件驱动和最小堆，可以在 $O(n\log n)$ 时间内模拟有限输入。

### 最优性究竟保证什么

单机、独立任务、已知处理量、可以零成本抢占并恢复时，SRPT 最小化给定到达序列上的 $\sum_i C_i$，也就最小化总周转时间。它不需要提前知道未来到达。经典结论是 Schrage 的 [A Proof of the Optimality of the Shortest Remaining Processing Time Discipline](https://doi.org/10.1287/opre.16.3.687)。

可以沿用 SJF 的“**写出交换前后的完成时刻，再比较总和**”来理解。区别在于，允许抢占以后，两个任务的服务片段之间可能夹着其他任务，需要把这些间隔也保留下来。

#### 先看连续执行的情形

设时刻 $t$ 两个任务都已到达且未完成，剩余量分别为：

$$
r_i(t)=x,\qquad r_j(t)=y,\qquad 0<x\le y.
$$

若从 $t$ 开始连续执行这两个任务，原方案先长后短，即 $j\to i$：

$$
C_j=t+y,\qquad C_i=t+y+x,
$$

$$
C_i+C_j=2t+x+2y.
$$

交换为先短后长，即 $i\to j$：

$$
C'_i=t+x,\qquad C'_j=t+x+y,
$$

$$
C'_i+C'_j=2t+2x+y.
$$

与 SJF 的推导一样，原方案减去交换后的方案：

$$
\boxed{
\Delta=(C_i+C_j)-(C'_i+C'_j)=y-x\ge0.
}
$$

因此，先完成剩余量更短的任务，不会增加两者完成时间之和。这次比较使用的是**时刻 $t$ 的剩余量**，与两个任务原来总共多长无关。

#### 有其他任务插入时，保留它们的所有时间片

上面的 $t+x$ 只适用于连续执行。为了处理一般的抢占调度，固定原方案 $\sigma$，定义二者从时刻 $t$ 起累计获得的服务量：

$$
Q(u)=\int_t^u
\mathbf1_{\{\sigma(v)\in\{i,j\}\}}\,\mathrm dv,
\qquad u\ge t.
$$

这里 $\sigma(v)$ 表示原方案在时刻 $v$ 运行的任务。运行 $i$ 或 $j$ 时，$Q$ 以速率 1 增长；运行其他任务或空闲时，$Q$ 保持不变。可以把 $Q$ 看作**只给这两个任务计数的服务时钟**。

再定义：累计服务量第一次达到 $z$ 时，真实时间走到了哪里？

$$
\theta(z)=\inf\{u\ge t:Q(u)\ge z\},
\qquad 0<z\le x+y.
$$

例如 $\theta(2)=5$，表示这两个任务合计获得 2 单位服务时，墙上时钟已经走到时刻 5；其间可能有其他任务在执行。

记原方案中两者较早、较晚的完成时刻为：

$$
C_{\mathrm{first}}=\min(C_i,C_j),\qquad
C_{\mathrm{last}}=\max(C_i,C_j).
$$

第一个任务完成时，至少已经为二者提供了 $x$ 单位服务：完成 $i$ 本身需要 $x$；完成 $j$ 则需要 $y\ge x$。两者都完成时，合计恰好获得 $x+y$ 单位服务。因此：

$$
Q(C_{\mathrm{first}})\ge x,\qquad
\theta(x)\le C_{\mathrm{first}},\qquad
\theta(x+y)=C_{\mathrm{last}}.
$$

现在构造交换后的方案 $\sigma'$：**保留原来属于这两个任务的全部服务时段，以及其他任务和空闲时段的位置；只把二者服务时段中最早的 $x$ 单位分给 $i$，剩下的 $y$ 单位分给 $j$。**

于是交换后的完成时刻可以直接写成：

$$
\boxed{
C'_i=\theta(x)\le C_{\mathrm{first}},\qquad
C'_j=\theta(x+y)=C_{\mathrm{last}}.
}
$$

像 SJF 一样相减，得到一般情形的交换不等式：

$$
\begin{aligned}
\Delta
&=(C_i+C_j)-(C'_i+C'_j)\\
&=(C_{\mathrm{first}}+C_{\mathrm{last}})
  -(\theta(x)+C_{\mathrm{last}})\\
&=C_{\mathrm{first}}-\theta(x)\ge0.
\end{aligned}
$$

所有其他任务的时间片没有移动，所以它们的完成时刻不变；时刻 $t$ 以前的安排也不变。又因为 $i,j$ 在 $t$ 时都已经到达，重新分配之后的服务片段不会违反释放约束。因此对整个任务集合也有：

$$
\sum_k C_k-\sum_k C'_k=\Delta\ge0.
$$

这里比较的是**两者完成时刻的总和**。长任务自己的完成时刻可能推迟，但二者中最后完成的时刻保持不变，而短任务的完成时刻不晚于原来第一个任务的完成时刻。

#### 手算一个被第三个任务打断的例子

取 $t=0$、短任务剩余 $x=2$、长任务剩余 $y=4$，中间还要运行任务 $k$：

| 时间区间 | 原方案 $\sigma$ | 交换后 $\sigma'$ |
| --- | --- | --- |
| $[0,2)$ | 长任务 $j$ | 短任务 $i$ |
| $[2,3)$ | 任务 $k$ | 任务 $k$ |
| $[3,5)$ | 长任务 $j$ | 长任务 $j$ |
| $[5,7)$ | 短任务 $i$ | 长任务 $j$ |

任务 $k$ 完全不动，两个方案使用的 $i,j$ 服务时段也完全相同。服务时钟及其达到关键服务量的时刻为：

$$
Q(u)=
\begin{cases}
u,&0\le u\le2,\\
2,&2\le u\le3,\\
u-1,&3\le u\le7,
\end{cases}
\qquad
\theta(2)=2,\quad\theta(6)=7.
$$

原方案 $C_i=7,C_j=5$；交换后 $C'_i=2,C'_j=7$。代入上面的公式：

$$
\Delta=(7+5)-(2+7)=3
=C_{\mathrm{first}}-\theta(x)=5-2.
$$

长任务从时刻 5 推迟到 7，短任务从 7 提前到 2，总完成时间仍然减少了 3；最后完成的时刻都为 7。

#### 从两任务交换到 SRPT

在一个最优方案第一次偏离 SRPT 的位置，选择当前剩余量最短的就绪任务 $i$，以及原方案正在运行的任务 $j$。上面的交换保持之前的调度不变，又不会增加总完成时间，因此修正后仍然是最优方案。

如果接下来还有其他较长的就绪任务占用了本应运行 $i$ 的时间，可以继续对它与 $i$ 做同样交换，直到调度前缀与 SRPT 一致，或遇到下一次到达、完成事件。对有限任务逐段延长这个前缀，就得到与 SRPT 一致的最优方案。

证明过程中需要查看原方案的未来服务片段来构造对比方案，而 SRPT 实际执行时只需依据当前就绪任务的剩余量即可决策。

注意，这个论证依赖可抢占、可恢复和单位速度假设。如果存在显著的切换代价，或者任务可以并行占用多个设备，就需要重新核算成本。

### 平均最优与饥饿并不矛盾

让一个长任务先到，再持续送来能够占满处理器的短任务，就可以使长任务一直得不到完成机会。SRPT 追求平均最优，不保证每个任务都有确定的等待上界。

具体来说，不同输入模型下的表现不同：

- **有限输入**：所有任务处理量有限、到达最终停止时，SRPT 会完成每个任务。
- **任意在线输入**：可以构造长期偏向新短任务的序列，长任务可能无限推迟。
- **稳定随机队列**：是否有有限均值、长任务条件延迟怎样，应由到达和服务分布分析，与持续过载的反例不同。

需要等待保障时，可以加老化或保留最低服务份额；加入这些机制后就属于新策略，不再直接适用纯 SRPT 的最优性。

### C++ 实现：运行到下一个到达或完成事件

```cpp
/**
 * @brief SRTF，堆键为剩余量；到达事件上重新比较。
 * @param jobs 输入任务，不修改输入。
 * @return 执行片段，相邻片段可能属于同一个任务。
 */
std::vector<Slice> schedule_srtf(const std::vector<Job>& jobs) {
    const auto order = arrival_order(jobs);
    using Entry = std::tuple<Time, Time, std::size_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> ready;
    std::vector<Slice> trace;
    std::size_t next = 0;
    Time now = 0;
    while (next < order.size() || !ready.empty()) {
        if (ready.empty()) now = std::max(now, jobs[order[next]].mArrival);
        while (next < order.size() && jobs[order[next]].mArrival <= now) {
            const std::size_t index = order[next++];
            ready.emplace(jobs[index].mBurst, jobs[index].mArrival, index);
        }
        auto [remaining, arrival, index] = ready.top();
        ready.pop();
        Time duration = remaining;
        if (next < order.size()) {
            duration = std::min(duration, jobs[order[next]].mArrival - now);
        }
        trace.push_back({index, now, now + duration});
        now += duration;
        remaining -= duration;
        if (remaining > 0) ready.emplace(remaining, arrival, index);
    }
    return trace;
}
```

运行者先出堆，更新后再入堆（避免直接修改堆内元素的排序键）。若新任务没有更短，重新选择后仍然继续原任务，所以相邻切片边界可能是同一个任务的连续执行，而非上下文切换。

## WSPT：任务的重要性不相同时

### 从平均完成时间改为加权完成时间

设所有任务同时可用，每延迟一单位时间，任务 $i$ 产生权重为 $w_i>0$ 的成本，目标是：

$$
\min\sum_i w_iC_i.
$$

相邻任务 $i,j$ 的两种顺序之差为：

$$
\begin{aligned}
\Delta
&=w_i(t+p_i)+w_j(t+p_i+p_j)\\
&\quad-w_j(t+p_j)-w_i(t+p_j+p_i)\\
&=w_jp_i-w_ip_j.
\end{aligned}
$$

因此先做 $i$ 不劣于先做 $j$ 的条件是：

$$
\boxed{\frac{p_i}{w_i}\le\frac{p_j}{w_j}.}
$$

这就是 **WSPT（Weighted Shortest Processing Time） / Smith 规则**，也可以理解成优先选择“每单位处理时间消除的成本” $w_i/p_i$ 较大者。

例如 A 的 $(p,w)=(6,3)$，B 为 $(3,1)$：

- SJF 先 B 后 A，加权完成时间为 $1\times3+3\times9=30$。
- WSPT 先 A 后 B，加权完成时间为 $3\times6+1\times9=27$。

所以“更短”与“单位时间更值得完成”不总是一回事。

### 实现与边界

- 排序时可以比较 $p_iw_j$ 与 $p_jw_i$，避免除法与浮点误差，同时注意整数乘法溢出。
- $w_i$ 代表延迟成本，与 CPU 份额分配没有直接对应关系。
- 证明要求任务同时可用；存在不同到达时间或允许抢占时，按当前 $p_i/w_i$ 或 $r_i(t)/w_i$ 贪心都可能偏离全局最优。

### C++ 实现：按比值排序静态任务

```cpp
/**
 * @brief WSPT，要求所有任务在时刻 0 可用。
 * @param jobs 输入任务；mWeight 表示单位延迟成本。
 * @return 按 p / w 升序运行的执行片段。
 * @throws std::invalid_argument 存在非零到达时刻。
 */
std::vector<Slice> schedule_wspt(const std::vector<Job>& jobs) {
    auto order = arrival_order(jobs);
    for (const auto& job : jobs) {
        if (job.mArrival != 0) {
            throw std::invalid_argument("此 WSPT 实现要求全部任务同时可用");
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](auto lhs, auto rhs) {
        return jobs[lhs].mBurst * jobs[rhs].mWeight <
               jobs[rhs].mBurst * jobs[lhs].mWeight;
    });
    std::vector<Slice> trace;
    Time now = 0;
    for (const std::size_t index : order) {
        trace.push_back({index, now, now + jobs[index].mBurst});
        now += jobs[index].mBurst;
    }
    return trace;
}
```

稳定排序保留同比值任务的输入顺序。这里主动拒绝不同到达时刻，保证函数的使用条件与上面的最优性结论一致。

## 优先级调度：先定义优先级的语义

优先级调度本身没有规定分数从哪里来。它可以来自任务重要性、截止期、用户等级，也可以来自动态等待信息。

必须明确：

- 数值大表示更重要，还是数值小表示更重要。
- 新来的高优先级任务是否可以抢占当前任务。
- 同级使用 FCFS、RR，还是继续按其他指标排序。
- 低优先级能否通过等待提升等级，以及是否有资源预留。

### 严格优先级与老化

严格优先级始终选择最高等级就绪任务。如果高等级工作持续填满服务能力，低等级任务可能饥饿。

一种**老化（aging）** 规则是让“越大越优先”的分数随等待增长：

$$
P_i(t)=P_i^{\mathrm{base}}+\gamma W_i(t),\qquad\gamma>0.
$$

在没有阻塞的模型中，当前累计等待为 $W_i(t)=t-a_i-s_i(t)$；若直接用 $t-a_i$，会把已经运行的时间也算作等待。

老化能缓解长期等待，但要保证绝对无饥饿，还需配合有界的基础优先级、确定的同分规则以及受控的任务到达量。

### 优先级反转来自资源依赖

低优先级任务 L 持有锁，高优先级 H 需要这把锁，中优先级 M 又不断抢占 L。H 虽然优先级最高，仍可能被 M 间接阻挡，这就是**优先级反转**。

优先级继承让 L 在持锁期间继承等待者的高优先级，以便尽快释放资源；优先级上限协议进一步约束锁带来的阻塞。它们直接处理的是资源等待关系，而非单纯调整就绪队列位置。锁协议与经典结果见 Sha、Rajkumar、Lehoczky 的 [Priority Inheritance Protocols](https://doi.org/10.1109/12.57058)。

### C++ 实现：非抢占固定优先级

```cpp
/**
 * @brief 固定优先级调度；数值越小越优先，同级按 FCFS。
 * @param jobs 输入任务，不修改输入。
 * @return 非抢占执行片段。
 */
std::vector<Slice> schedule_priority(const std::vector<Job>& jobs) {
    const auto order = arrival_order(jobs);
    using Entry = std::tuple<int, Time, std::size_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> ready;
    std::vector<Slice> trace;
    std::size_t next = 0;
    Time now = 0;
    while (next < order.size() || !ready.empty()) {
        if (ready.empty()) now = std::max(now, jobs[order[next]].mArrival);
        while (next < order.size() && jobs[order[next]].mArrival <= now) {
            const std::size_t index = order[next++];
            ready.emplace(jobs[index].mPriority, jobs[index].mArrival, index);
        }
        const std::size_t index = std::get<2>(ready.top());
        ready.pop();
        trace.push_back({index, now, now + jobs[index].mBurst});
        now += jobs[index].mBurst;
    }
    return trace;
}
```

如果加入老化，键会随等待时间变化，静态堆无法反映这些动态改动；需要在决策时重新计算分数，或采用支持动态优先级更新的数据结构。

## HRRN：最高响应比优先

HRRN（Highest Response Ratio Next）是非抢占策略，每次选任务时比较：

$$
H_i(t)=\frac{W_i(t)+p_i}{p_i}
=1+\frac{W_i(t)}{p_i}.
$$

这里的“响应比”指假设任务现在立即运行，其预计周转时间相对于自身长度的倍数。

### 为什么同时照顾短任务和久等任务

- 固定等待时间时，$p_i$ 越小，分数越大，保留短任务优先的倾向。
- 固定长度时，分数随等待线性增长，长任务也会逐渐提升优先级。
- 增长速率为 $1/p_i$，因此长任务的分数增长仍较慢。

假设当前时刻 10，任务 A 从时刻 0 等到现在、需要 10 单位服务，任务 B 从时刻 9 等到现在、需要 2 单位服务：

$$
H_A=1+10/10=2,\qquad H_B=1+1/2=1.5.
$$

此时 HRRN 先做 A，SJF 则先做 B；A 凭借较长的等待时间获得了更高优先级。

### 动态分数的实现细节

HRRN 的等待者分数具有不同斜率，时间推进后，两个等待者的相对顺序可能改变，因此需要动态重算，而不能仅在入队时计算一次并存入静态堆。

教学实现可以在每次任务完成后扫描所有就绪任务，最坏总成本为 $O(n^2)$。比较 $W_i/p_i$ 时可以交叉相乘，同时注意保证数值范围安全。

它是平衡短任务和等待时间的启发式规则，没有 SPT / SRPT 那样的总完成时间最优保证；在无界在线输入下，单靠分数随时间增长也无法保证统一的等待上界。

### C++ 实现：每次选择时重新计算响应比

```cpp
/**
 * @brief 非抢占 HRRN；在每次完成后重新扫描响应比分数。
 * @param jobs 输入任务，不修改输入。
 * @return 执行片段。
 */
std::vector<Slice> schedule_hrrn(const std::vector<Job>& jobs) {
    const auto order = arrival_order(jobs);
    std::vector<std::size_t> ready;
    std::vector<Slice> trace;
    std::size_t next = 0;
    Time now = 0;
    while (next < order.size() || !ready.empty()) {
        if (ready.empty()) now = std::max(now, jobs[order[next]].mArrival);
        while (next < order.size() && jobs[order[next]].mArrival <= now) {
            ready.push_back(order[next++]);
        }
        const auto best = std::min_element(ready.begin(), ready.end(),
            [&](std::size_t lhs, std::size_t rhs) {
                const Time left = (now - jobs[lhs].mArrival) * jobs[rhs].mBurst;
                const Time right = (now - jobs[rhs].mArrival) * jobs[lhs].mBurst;
                if (left != right) return left > right;
                return std::tie(jobs[lhs].mArrival, lhs) <
                       std::tie(jobs[rhs].mArrival, rhs);
            });
        const std::size_t index = *best;
        ready.erase(best);
        trace.push_back({index, now, now + jobs[index].mBurst});
        now += jobs[index].mBurst;
    }
    return trace;
}
```

比较器中的“大于”表示响应比更大者应被选中；共同的常数 1 被消掉。与 SJF 相比，主要变化就是重新计算等待与长度的比值。

## 同一组任务的完整比较

使用以下四个任务。优先级数值越小越高，优先级策略采用非抢占版本，RR 的时间片为 2：

| 任务 | 到达 $a_i$ | 长度 $p_i$ | 优先级 |
| --- | --- | --- | --- |
| A | 0 | 8 | 2 |
| B | 1 | 4 | 1 |
| C | 2 | 2 | 3 |
| D | 3 | 1 | 0 |

### 时间线

下表用半开区间 $[u,v)$ 表示从 $u$ 运行到 $v$。SRTF 在剩余长度相同时保留到达更早者；RR 在时间片边界先接纳新到达，再把未完成任务放到队尾。

| 策略 | 执行顺序与区间 |
| --- | --- |
| FCFS | A $[0,8)$ → B $[8,12)$ → C $[12,14)$ → D $[14,15)$ |
| SJF | A $[0,8)$ → D $[8,9)$ → C $[9,11)$ → B $[11,15)$ |
| SRTF | A $[0,1)$ → B $[1,2)$ → C $[2,4)$ → D $[4,5)$ → B $[5,8)$ → A $[8,15)$ |
| HRRN | A $[0,8)$ → D $[8,9)$ → C $[9,11)$ → B $[11,15)$ |
| 非抢占优先级 | A $[0,8)$ → D $[8,9)$ → B $[9,13)$ → C $[13,15)$ |
| RR，$q=2$ | A $[0,2)$ → B $[2,4)$ → C $[4,6)$ → A $[6,8)$ → D $[8,9)$ → B $[9,11)$ → A $[11,15)$ |

RR 最后一段 A 实际占两个相邻时间片；这里只为简洁合并。SRTF 在时刻 3 比较 C 的剩余 1 与 D 的长度 1，按同分规则继续 C。

### 从完成时刻复算指标

| 策略 | 完成时刻 $(C_A,C_B,C_C,C_D)$ | 平均周转 | 平均等待 | 平均首次响应 |
| --- | --- | --- | --- | --- |
| FCFS | $(8,12,14,15)$ | 10.75 | 7.00 | 7.00 |
| SJF | $(8,15,11,9)$ | 9.25 | 5.50 | 5.50 |
| SRTF | $(15,8,4,5)$ | 6.50 | 2.75 | 0.25 |
| HRRN | $(8,15,11,9)$ | 9.25 | 5.50 | 5.50 |
| 非抢占优先级 | $(8,13,15,9)$ | 9.75 | 6.00 | 6.00 |
| RR，$q=2$ | $(15,11,6,9)$ | 8.75 | 5.00 | 2.00 |

例如 RR 中 B 首次运行于 2、完成于 11：$R_B=2-1=1$，$T_B=11-1=10$，$W_B=10-4=6$。其中首次响应时间 1 只是第一次等待，全部等待时间为 6。

所有策略的整批完成时刻都是 15，因为始终有工作且没有额外开销。这个例子中 SJF 与 HRRN 恰好相同；换成上一节的久等任务，二者就会不同。

## 怎样选择实现的数据结构

| 策略 | 常见就绪队列结构 | 有限输入的典型成本 |
| --- | --- | --- |
| FCFS / 非抢占 LCFS | 队列 / 栈 | 到达有序时 $O(n)$ |
| SJF / 非抢占固定优先级 | 最小堆 | 包含到达排序时 $O(n\log n)$ |
| SRTF | 按剩余时间的堆，运行者暂时出堆 | 到达与完成事件共 $O(n)$，总 $O(n\log n)$ |
| WSPT | 静态排序 | $O(n\log n)$ |
| HRRN | 决策时重新扫描或维护动态顺序 | 直接扫描为 $O(n^2)$ |
| RR | FIFO 队列 | $O(n\log n+K)$，$K$ 为执行时间片总数 |

复杂度仅衡量调度计算本身的开销，实际系统还需计入抢占、缓存扰动、锁和状态保存等成本。下一篇的[公平与反馈调度](/blog/math-algorithms/Fair-Scheduling)会进一步讨论为什么时间片既不能无限大，也不能无限小。

## 编译与复算

把本文代码块按出现顺序放入 `classical_scheduling.cpp`，再加入下面的入口。时间片轮转的函数在[公平与反馈调度](/blog/math-algorithms/Fair-Scheduling)的 RR 一节中。

```cpp
/** @brief 用手算完成时刻核对各策略，并检查累计服务量。 */
int main() {
    const std::vector<Job> jobs{{0, 8, 2}, {1, 4, 1}, {2, 2, 3}, {3, 1, 0}};
    using Scheduler = std::vector<Slice> (*)(const std::vector<Job>&);
    const std::vector<Scheduler> schedulers{
        schedule_fcfs, schedule_sjf, schedule_srtf,
        schedule_hrrn, schedule_priority,
    };
    const std::vector<std::vector<Time>> expected{
        {8, 12, 14, 15}, {8, 15, 11, 9}, {15, 8, 4, 5},
        {8, 15, 11, 9}, {8, 13, 15, 9},
    };
    for (std::size_t k = 0; k < schedulers.size(); ++k) {
        const auto trace = schedulers[k](jobs);
        std::vector<Time> completed(jobs.size(), -1);
        std::vector<Time> served(jobs.size(), 0);
        Time previous_end = 0;
        for (const auto& slice : trace) {
            assert(slice.mBegin >= previous_end);
            assert(slice.mBegin >= jobs[slice.mJob].mArrival);
            assert(slice.mEnd > slice.mBegin);
            served[slice.mJob] += slice.mEnd - slice.mBegin;
            completed[slice.mJob] = slice.mEnd;
            previous_end = slice.mEnd;
        }
        assert(completed == expected[k]);
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            assert(served[i] == jobs[i].mBurst);
        }
    }

    const std::vector<Job> nested{{0, 4}, {1, 2}, {2, 1}};
    const auto lcfs = schedule_lcfs(nested);
    assert(lcfs[1].mJob == 2 && lcfs[1].mBegin == 4);
    const auto preempted = schedule_lcfs_preemptive(nested);
    assert(preempted.back().mJob == 0 && preempted.back().mEnd == 7);

    const auto weighted = schedule_wspt({{0, 6, 0, 3}, {0, 3, 0, 1}});
    assert(weighted.front().mJob == 0 && weighted.back().mEnd == 9);
    const auto idle = schedule_srtf({{7, 2}, {2, 1}});
    assert(idle.front().mBegin == 2 && idle.back().mBegin == 7);
    assert(schedule_fcfs({}).empty());
    return 0;
}
```

```shell
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic classical_scheduling.cpp -o classical_scheduling
./classical_scheduling
```

程序正常退出表示断言通过。首次运行时刻取任务第一个片段的起点，完成时刻取最后一个片段的终点，再按开头的定义复算周转、等待和首次响应即可。
