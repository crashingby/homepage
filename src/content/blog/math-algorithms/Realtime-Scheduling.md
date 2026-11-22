---
title: 实时与截止期调度：EDD、EDF、LLF、RM 和 DM 的数学分析
date: 2026-11-14
tags: [实时调度, EDF, RM, DM, 截止期, 响应时间分析, C++]
summary: 区分最大延误、迟到任务数与硬截止期可行性，逐节给出 EDD、Moore–Hodgson、EDF、LLF、RM、DM 和 CBS 的 C++17 示例，并推导需求界、利用率界与固定优先级响应时间分析。
series: 调度算法与数学分析
seriesOrder: 3
---

# 实时与截止期调度：EDD、EDF、LLF、RM 和 DM 的数学分析

任务平均完成得快，并不保证每个任务都在规定时间前完成。实时调度关心的是**截止期约束能否一直满足**，因此需要最坏执行时间、到达间隔和资源阻塞的模型。

本篇先研究一批静态任务，再转向不断产生作业的周期 / 偶发任务。到达时刻记为 $a_i$，完成时刻记为 $C_i$，周转时间为 $C_i-a_i$；这里关心每个任务是否按时完成。平均周转、首次响应与工作保持等概念可参见[经典单机调度开头](/blog/math-algorithms/Classical-Scheduling)。

## 三种截止期目标不要混用

一个作业的完成时刻为 $C_i$，绝对截止时刻为 $d_i$：

$$
L_i=C_i-d_i,\qquad
\operatorname{Tard}_i=\max(0,L_i),\qquad
U_i^{\mathrm{late}}=\mathbf1_{\{C_i>d_i\}}.
$$

| 目标 | 含义 | 不能推出什么 |
| --- | --- | --- |
| 最小化 $\max_i L_i$ | 控制最坏延误 | 不一定让迟到任务最少 |
| 最小化 $\sum_i\operatorname{Tard}_i$ | 控制迟到时间总量 | 不一定让最大延误最小 |
| 最小化 $\sum_iU_i^{\mathrm{late}}$ | 尽量多的任务按时完成 | 不关心被放弃任务迟到多久 |
| 要求所有 $C_i\le d_i$ | 检查整个输入是否可行 | 不以平均延迟最小为目标 |

**硬实时**要求在声明的模型内证明截止期满足；软实时则可以容忍一定迟到并衡量损失。若一个系统已经不可行，EDF 等规则也不能创造额外的处理时间，需要改变准入、预算、频率或任务集合。

### C++ 示例的数据定义

各策略的代码直接放在相应小节，可以与下面的共用定义按顺序放进同一个 C++17 文件。`DeadlineJob` 表示一批静态作业；`ReadyJob` 表示已经释放、用于运行时选择的作业状态。

```cpp
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

using Time = std::int64_t;

/** @brief 静态作业的释放、执行量和绝对截止时刻。 */
struct DeadlineJob {
    Time mArrival;
    Time mExecution;
    Time mDeadline;
};

/** @brief 已经释放的作业，剩余量为 0 时不参与选择。 */
struct ReadyJob {
    Time mDeadline;
    Time mRemaining;
};

/**
 * @brief 验证 EDD 与 Moore–Hodgson 教学输入的静态单机条件。
 * @param jobs 全部在 0 时刻可用、执行量和截止时刻为正的作业。
 * @throws std::invalid_argument 输入不合法或总执行量超过 10^9。
 */
void validate_static_jobs(const std::vector<DeadlineJob>& jobs) {
    constexpr Time kLimit = 1'000'000'000;
    Time total = 0;
    for (const auto& job : jobs) {
        if (job.mArrival != 0 || job.mExecution <= 0 ||
            job.mExecution > kLimit - total ||
            job.mDeadline <= 0 || job.mDeadline > kLimit) {
            throw std::invalid_argument("需要合法的静态作业参数");
        }
        total += job.mExecution;
    }
}
```

## EDD：静态任务按到期日排序

EDD（Earliest Due Date，最早到期日优先）把同时可用的任务按 $d_i$ 升序排列，非抢占执行。

在单机、任务独立、全部于时刻 0 可用、无切换成本的模型中，它最小化最大延误：

$$
\boxed{1\parallel L_{\max}\text{ 由 EDD 最优求解。}}
$$

### 交换论证

假设相邻任务 $i,j$ 在时刻 $t$ 开始，当前顺序为 $i\to j$，但 $d_i>d_j$。原方案中 $j$ 的延误为：

$$
L_j=t+p_i+p_j-d_j.
$$

交换后：

$$
L'_j=t+p_j-d_j\le L_j,
$$

$$
L'_i=t+p_j+p_i-d_i\le t+p_j+p_i-d_j=L_j.
$$

两者的新延误都不超过原来 $j$ 的延误；其他任务的完成时间不变。因此消除截止期逆序不会增大最大延误，最终得到 EDD。完整问题定义与证明见 [Elements of Scheduling 第 3 章](https://elementsofscheduling.nl/PDF/Ch03.pdf)。

如果 EDD 的 $L_{\max}\le0$，全部任务按时完成；如果 EDD 的最优 $L_{\max}>0$，这个静态问题就没有所有任务都准时的方案。

这里没有不同到达时刻的约束。任务陆续到来且不可抢占时，不能只把“选就绪者中截止最早的”当成同一个定理。

### C++ 实现：按截止时刻排序

```cpp
/**
 * @brief 生成 EDD 执行顺序，同截止时刻保留输入顺序。
 * @param jobs 全部在时刻 0 可用的静态作业，不修改输入。
 * @return 按绝对截止时刻升序排列的输入下标。
 */
std::vector<std::size_t> edd_order(const std::vector<DeadlineJob>& jobs) {
    validate_static_jobs(jobs);
    std::vector<std::size_t> order(jobs.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto lhs, auto rhs) {
        return jobs[lhs].mDeadline < jobs[rhs].mDeadline;
    });
    return order;
}
```

沿返回顺序累加执行量就得到各任务完成时刻，再减去截止时刻计算最大延误。这里不需要在运行期间重新排序，因为所有任务从时刻 0 就已经可用。

## Moore–Hodgson：让迟到任务数量最少

在同样的静态单机模型里，若目标是迟到任务数，而不是最大延误，可以用 Moore–Hodgson：

1. 按 EDD 顺序扫描。
2. 暂时把新任务加入计划按时完成的集合，累加处理量。
3. 若累计处理量超过当前截止期，从当前集合移走长度最大的任务。
4. 最后按 EDD 执行保留集合，把移走的任务放在后面。

算法的关键是：当前前缀如果已经装不下，至少要排除一个任务；排除最长者可以最大程度释放容量，为之后保留更多任务。最大堆支持加入和删除最长者，总成本为 $O(n\log n)$。正确性与适用范围见[第 5 章](https://elementsofscheduling.nl/PDF/Ch05.pdf)。

例如 A、B、C 的 $(p_i,d_i)$ 分别为 $(4,4),(2,5),(3,6)$：

- 直接 EDD：完成时刻为 $4,6,9$，B 和 C 迟到。
- 扫到 B 时，总处理量 6 超过截止期 5，移走 A，剩余总量 2。
- 加入 C 后总量 5，不超过截止期 6。
- 最终执行 B $[0,2)$、C $[2,5)$、A $[5,9)$，只有 A 迟到。

它没有让总工作消失，而是选择了哪些任务优先保住截止期。若任务有不同迟到惩罚权重，简单删除最长者通常不能保证加权目标最优。

### C++ 实现：EDD 扫描加最长任务堆

```cpp
/** @brief 计划按时完成的集合，以及放到末尾的集合。 */
struct MoorePlan {
    std::vector<std::size_t> mOnTime;
    std::vector<std::size_t> mLate;
};

/**
 * @brief 静态无权 Moore–Hodgson 调度，最小化迟到任务数量。
 * @param jobs 全部在时刻 0 可用的静态作业。
 * @return 先按 mOnTime、再按 mLate 执行的下标序列。
 */
MoorePlan moore_hodgson(const std::vector<DeadlineJob>& jobs) {
    const auto order = edd_order(jobs);
    std::priority_queue<std::pair<Time, std::size_t>> longest;
    std::vector<bool> retained(jobs.size(), false);
    Time total = 0;
    for (const std::size_t index : order) {
        longest.emplace(jobs[index].mExecution, index);
        retained[index] = true;
        total += jobs[index].mExecution;
        if (total > jobs[index].mDeadline) {
            const auto [duration, removed] = longest.top();
            longest.pop();
            retained[removed] = false;
            total -= duration;
        }
    }
    MoorePlan plan;
    for (const std::size_t index : order) {
        if (retained[index]) plan.mOnTime.push_back(index);
        else plan.mLate.push_back(index);
    }
    return plan;
}
```

删除的是当前候选集合中最长者，可能是刚加入的任务，也可能是之前已经保留的任务。末尾任务仍然需要执行，只是它们不再占用计划准时完成集合的前缀容量。

## 从“作业”转向“周期任务”

一个实时任务 $\tau_i$ 会反复产生作业，用三元组表示：

$$
\tau_i=(E_i,P_i,D_i).
$$

| 符号 | 含义 |
| --- | --- |
| $E_i$ | 单个作业的最坏执行时间，WCET |
| $P_i$ | 周期，或偶发任务两次释放的最小间隔 |
| $D_i$ | 从释放到截止的相对截止期 |
| $a_{i,k}$ | 第 $k$ 个作业的实际释放时刻 |
| $d_{i,k}=a_{i,k}+D_i$ | 第 $k$ 个作业的绝对截止时刻 |

为避免与普通调度的完成时刻 $C_i$、周转时间 $T_i$ 混淆，这里使用 $E_i,P_i$ 表示执行预算和周期。

- **隐式截止期**：$D_i=P_i$。
- **受限截止期**：$D_i\le P_i$。
- **任意截止期**：允许 $D_i>P_i$，同一任务的多个作业可能重叠。
- **周期任务**：严格每隔 $P_i$ 释放。
- **偶发任务（sporadic task）**：相邻释放至少间隔 $P_i$，不一定恰好等于它。

后面的基本判据默认单机、独立、完全可抢占、抢占恢复无成本、没有释放抖动、锁阻塞和自挂起。周期任务若带固定相位，某些分析可以更精确；偶发模型则需要对所有合法到达方式给出保证。

### C++ 的周期任务定义

```cpp
/** @brief 受限截止期偶发任务的执行预算、最小间隔和相对截止期。 */
struct RealtimeTask {
    Time mExecution;
    Time mPeriod;
    Time mDeadline;
};

/**
 * @brief 验证下面的基本单机分析使用的受限截止期参数。
 * @param tasks 输入任务，单个正时间参数不超过 10^9。
 * @throws std::invalid_argument 参数非法或相对截止期大于周期。
 */
void validate_realtime_tasks(const std::vector<RealtimeTask>& tasks) {
    constexpr Time kLimit = 1'000'000'000;
    for (const auto& task : tasks) {
        if (task.mExecution <= 0 || task.mExecution > kLimit ||
            task.mPeriod <= 0 || task.mPeriod > kLimit ||
            task.mDeadline <= 0 || task.mDeadline > task.mPeriod) {
            throw std::invalid_argument("需要合法的受限截止期参数");
        }
    }
}
```

执行预算可以大于截止期，表示一个合法描述但显然不可行的任务；验证函数保留它，让具体判定函数报告不可调度。

## EDF：每次选绝对截止期最早的作业

EDF（Earliest Deadline First）在就绪作业中选择 $d_{i,k}$ 最小者。更早截止的新作业到来时，可以抢占当前作业。

它比较的是每个**作业的绝对截止期**。某个任务相对截止期较短，并不意味着它的任何一次作业都一定排在其他任务之前。

### 单机可行性最优

对于独立作业、单机、任意释放时刻、可零成本抢占的模型，如果存在满足所有截止期的方案，EDF 也可以满足。

交换直觉如下：某个可行方案在时刻 $t$ 运行 $j$，而已就绪的 $i$ 截止更早。把 $i$ 的一小段服务提前到 $t$，将 $j$ 的等量服务放到原先服务 $i$ 的位置。$i$ 更早推进；$j$ 最晚被移到 $i$ 的截止期前，而 $d_i\le d_j$，所以不会因此超出 $j$ 的截止期。不断消除这种逆序，就得到 EDF 的执行规则。

这个结论是**有可行解时能找到可行调度**，不是最小化平均周转，也不是过载时最小化迟到任务数。周期模型下的经典 EDF / RM 结论见 [Liu 与 Layland 原论文](https://www.cs.cmu.edu/~ssaewong/research/liu_layland.pdf)。

### 隐式截止期的利用率条件

定义总利用率：

$$
U=\sum_{i=1}^{n}\frac{E_i}{P_i}.
$$

在上述理想单机模型、$D_i=P_i$ 的周期 / 偶发任务集合中：

$$
\boxed{\text{EDF 可调度}\iff U\le1.}
$$

必要性来自长期容量：每单位时间平均需要 $U$ 的处理量，不能超过处理器容量 1。充分性可以由下一节的需求界直接看出。

$U=1$ 是理想模型允许的边界；实际存在中断、调度开销或 WCET 估计误差时，需要把这些成本纳入分析，不能把模型里的满载条件直接当成工程余量。

### C++ 实现：在已释放作业中比较绝对截止期

```cpp
/**
 * @brief EDF 的运行时选择，已完成作业不参与。
 * @param ready 已经释放的作业，同截止时刻按输入顺序处理。
 * @return 被选择的下标；没有未完成作业时返回 std::nullopt。
 */
std::optional<std::size_t> pick_edf(const std::vector<ReadyJob>& ready) {
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < ready.size(); ++i) {
        if (ready[i].mRemaining <= 0) continue;
        if (!best || ready[i].mDeadline < ready[*best].mDeadline) best = i;
    }
    return best;
}
```

外层在作业到达和完成时调用它，并在更早截止作业被选中时暂停原运行者。`ReadyJob::mDeadline` 存放的是 $a_{i,k}+D_i$，不能直接填任务的相对截止期 $D_i$。

## 需求界：低利用率也可能错过很近的截止期

### 一个反例

两个任务均为 $(E,P,D)=(2,10,3)$。总利用率只有 $0.4$，但如果同时释放，时刻 3 以前要执行 4 单位工作，一台处理器最多提供 3 单位。

因此它们不可行。原因是**短时间窗口里的工作挤在一起**，长期平均利用率看不出来。

### 推导 demand bound function

对于受限截止期的偶发任务，长度为 $h$ 的区间里，既在区间内释放、又必须在区间内完成的作业，最多有：

$$
\max\left(0,\left\lfloor\frac{h-D_i}{P_i}\right\rfloor+1\right)
$$

个。第一个作业至少需要留下 $D_i$ 的释放到截止窗口，之后每增加一个作业，区间至少再增加 $P_i$。

因此任务 $i$ 的**需求界函数**为：

$$
\operatorname{dbf}_i(h)=
\max\left(0,\left\lfloor\frac{h-D_i}{P_i}\right\rfloor+1\right)E_i.
$$

在独立、可抢占、单机的偶发任务模型中，精确判据是：

$$
\boxed{\forall h>0,\quad \sum_i\operatorname{dbf}_i(h)\le h.}
$$

若有一个窗口的需求超过容量，任何调度都无法成功；反过来，EDF 的首次截止期违约可以追溯到一个需求超过容量的忙区间。需求判定的经典结果见 Baruah、Mok、Rosier 的[原始论文与作者机构记录](https://profiles.wustl.edu/en/publications/preemptively-scheduling-hard-real-time-sporadic-tasks-on-one-proc-2/)。

当 $D_i=P_i$ 时：

$$
\operatorname{dbf}_i(h)
=\left\lfloor\frac h{P_i}\right\rfloor E_i
\le h\frac{E_i}{P_i}.
$$

于是总需求不超过 $hU$，$U\le1$ 就足够。前面的反例在 $h=3$ 时得到总需求 4，立刻检测出不可行。

需求只在 $h=D_i+kP_i$ 一类位置跳变，但仍需要一个有理论依据的检查区间上界。随便模拟 100 个周期没有违约，并不自动构成对所有未来到达的证明。

### C++ 实现：核对一个指定窗口的总需求

```cpp
/**
 * @brief 检查指定长度窗口的总需求是否不超过单机容量。
 * @param tasks 受限截止期偶发任务，不修改输入。
 * @param horizon 非负整数窗口长度。
 * @return 该窗口满足需求界时为 true；不是对所有窗口的完整判定。
 * @throws std::invalid_argument 窗口长度为负或任务参数非法。
 */
bool edf_window_fits(const std::vector<RealtimeTask>& tasks, Time horizon) {
    validate_realtime_tasks(tasks);
    if (horizon < 0) throw std::invalid_argument("窗口长度不能为负");
    Time demand = 0;
    for (const auto& task : tasks) {
        if (horizon < task.mDeadline) continue;
        const Time releases = (horizon - task.mDeadline) / task.mPeriod + 1;
        // 不先做可能溢出的乘法，只在剩余容量足够时累加。
        if (releases > (horizon - demand) / task.mExecution) return false;
        demand += releases * task.mExecution;
    }
    return true;
}
```

前面的反例传入 `horizon=3` 时返回 `false`。验证一个窗口足以发现不可行，证明所有未来可行则仍需检查有理论覆盖保证的全部候选窗口。

## LLF：看还剩多少可浪费的时间

LLF（Least Laxity First）也称 LST（Least Slack Time），优先选择松弛度最小的作业：

$$
\ell_i(t)=d_i-t-r_i(t).
$$

- $\ell_i(t)>0$：若之后独占处理器，仍可空等这么久再开始。
- $\ell_i(t)=0$：必须立刻执行且不再受阻，才可能按时完成。
- $\ell_i(t)<0$：即使现在独占处理器，也来不及了。

若作业正在运行，$r_i(t)$ 与时间同时以单位速度下降 / 上升，因此松弛度不变：

$$
\frac{\mathrm d\ell_i}{\mathrm dt}=-1-(-1)=0.
$$

若作业在等待，剩余量不变，松弛度每单位时间减少 1。与 EDF 相比，LLF 同时看截止期和剩余工作量。

例如时刻 4，A 的 $(d,r)=(10,2)$，B 为 $(12,7)$，松弛度分别为 4 和 1。EDF 先选 A，LLF 先选 B。

由于等待者松弛度不断下降，LLF 的重选时刻不止到达与完成事件；两个作业接近同一松弛度时还可能频繁切换。实现必须明确时间粒度和同分规则，并重新计入开销。

### C++ 实现：比较当前松弛度

```cpp
/**
 * @brief LLF 选择，松弛度最小者优先，同分保留输入顺序。
 * @param ready 已经释放的作业，截止和剩余量绝对值不超过 10^9。
 * @param now 当前非负时刻，不超过 10^9。
 * @return 未完成候选下标；没有候选时返回 std::nullopt。
 */
std::optional<std::size_t> pick_llf(const std::vector<ReadyJob>& ready,
                                  Time now) {
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < ready.size(); ++i) {
        if (ready[i].mRemaining <= 0) continue;
        const Time slack = ready[i].mDeadline - now - ready[i].mRemaining;
        if (!best || slack < ready[*best].mDeadline - now -
                                  ready[*best].mRemaining) {
            best = i;
        }
    }
    return best;
}
```

这个函数也会选出负松弛度的作业，表示当前已经来不及；它不会自动修复不可行性。完整 LLF 模拟还应在等待者的松弛度追上运行者时重新选择，或明确采用离散时间粒度。

## RM：周期越短，固定优先级越高

RM（Rate Monotonic，速率单调）给周期更短的任务更高的固定优先级。任务的每个作业沿用这个优先级，与 EDF 随作业截止时刻变化不同。

对独立、可抢占、隐式截止期任务，RM 在固定任务优先级分配中具有最优性：如果某种固定优先级分配可以保证该任务集合，RM 也可以。这个“最优”只比较固定优先级方案，不包括 EDF 等动态优先级。

### Liu–Layland 利用率界

一个有 $n$ 个任务的经典充分条件为：

$$
\boxed{U\le n(2^{1/n}-1).}
$$

| 任务数 | 充分条件的阈值 |
| --- | --- |
| 1 | $1$ |
| 2 | $2(\sqrt2-1)\approx0.8284$ |
| 3 | 约 $0.7798$ |
| 趋于无穷 | $\ln2\approx0.6931$ |

极限来自：

$$
2^{1/n}=e^{\ln2/n}=1+\frac{\ln2}{n}+O(n^{-2}).
$$

**这是对所有相应任务集合都安全的充分界，不是某一组任务的最大可用利用率。** 超过界只能说这个快速测试不能证明可调度，不能立即判定失败。

例如 $(E,P,D)=(1,2,2),(2,4,4)$ 的利用率为 1，RM 仍能满足截止期。周期成整倍数的谐波结构，让干扰分布比最坏一般情况更规整。

### C++ 实现：生成 RM 固定优先级顺序

```cpp
/**
 * @brief 生成 RM 优先级，同周期保留输入顺序。
 * @param tasks 受限截止期任务；经典 RM 最优性要求隐式截止期。
 * @return 从高到低的任务下标。
 */
std::vector<std::size_t> rm_order(const std::vector<RealtimeTask>& tasks) {
    validate_realtime_tasks(tasks);
    std::vector<std::size_t> order(tasks.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto lhs, auto rhs) {
        return tasks[lhs].mPeriod < tasks[rhs].mPeriod;
    });
    return order;
}
```

排序只生成任务的固定优先级；实际可调度性仍需要利用率充分条件或后面的响应时间分析验证。

## DM：相对截止期越短，固定优先级越高

DM（Deadline Monotonic，截止期单调）按任务的**相对截止期** $D_i$ 升序分配固定优先级。

在独立、可抢占、无抖动和自挂起、受限截止期的偶发任务模型中，DM 是最优的固定任务优先级分配；$D_i=P_i$ 时退化为 RM。

如果任务有已知固定相位、任意截止期、释放抖动或复杂依赖，则不能默认沿用这一最优性。模型边界与反例可参见 Davis 等人的[优先级分配综述](https://hipert.unimore.it/people/marko/papers/JSA16.pdf)。

| 规则 | 排序键 | 排序对象 |
| --- | --- | --- |
| RM | 周期 $P_i$ | 任务，优先级固定 |
| DM | 相对截止期 $D_i$ | 任务，优先级固定 |
| EDF | 当前作业的绝对截止期 $a_{i,k}+D_i$ | 作业，运行时动态比较 |

### C++ 实现：生成 DM 固定优先级顺序

```cpp
/**
 * @brief 生成 DM 优先级，同相对截止期保留输入顺序。
 * @param tasks 受限截止期任务，不修改输入。
 * @return 从高到低的任务下标。
 */
std::vector<std::size_t> dm_order(const std::vector<RealtimeTask>& tasks) {
    validate_realtime_tasks(tasks);
    std::vector<std::size_t> order(tasks.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto lhs, auto rhs) {
        return tasks[lhs].mDeadline < tasks[rhs].mDeadline;
    });
    return order;
}
```

例如任务 A 的 $(P,D)=(5,5)$，任务 B 为 $(10,3)$，RM 先 A，DM 先 B。排序以后要按这个顺序重排任务，再交给固定优先级响应时间判定函数。

## 固定优先级响应时间分析

### 为什么只有自身执行时间还不够

低优先级作业执行期间，高优先级任务可能多次释放并抢占它。设 $\operatorname{hp}(i)$ 是高于任务 $i$ 的任务集合，最坏情况下的响应时间通过不动点迭代计算：

$$
x_i^{(0)}=E_i,
\qquad
x_i^{(k+1)}=E_i+
\sum_{j\in\operatorname{hp}(i)}
\left\lceil\frac{x_i^{(k)}}{P_j}\right\rceil E_j.
$$

这个响应时间指**释放到完成**，与普通调度里“第一次获得 CPU”的首次响应不同。

在长为 $x$ 的响应窗口内，高优先级任务 $j$ 最多以最小间隔产生 $\lceil x/P_j\rceil$ 次相关干扰。窗口变长会容纳更多干扰，因此反复迭代直到稳定，或超过 $D_i$。

- 收敛到 $x_i\le D_i$：该任务通过判定。
- 迭代超过 $D_i$：在这里的精确偶发模型中，存在导致截止期违约的合法到达。
- 所有任务都通过，才能保证整个固定优先级任务集合。

这使用了受限截止期与临界瞬间性质。对于 $D_i>P_i$，还可能需要检查忙区间里的后续作业，不能直接用这一条递推判定全部情况。递推与证明可对照前述[优先级分配文献](https://hipert.unimore.it/people/marko/papers/JSA16.pdf)。

### 超过利用率界，却仍然可行

取 RM 任务 $\tau_1=(2,5,5)$、$\tau_2=(3,7,7)$：

$$
U=\frac25+\frac37=\frac{29}{35}\approx0.82857,
$$

略大于两任务充分界约 $0.82843$。高优先级任务响应时间为 2；低优先级迭代为：

$$
3\longrightarrow3+\lceil3/5\rceil\times2=5
\longrightarrow3+\lceil5/5\rceil\times2=5.
$$

得到 $5\le7$，所以可调度。

### EDF 可以，而 RM 不行

把第二个任务改成 $\tau_2=(4,7,7)$：

$$
U=\frac25+\frac47=\frac{34}{35}<1.
$$

EDF 满足隐式截止期利用率条件。RM 的低优先级迭代却是：

$$
4\longrightarrow6\longrightarrow8>7.
$$

同步释放时，高优先级任务执行 $[0,2)$ 与 $[5,7)$；低优先级只在 $[2,5)$ 获得 3 单位服务，截止期 7 到来时还差 1。这是动态优先级可以优于固定优先级的具体例子。

### 加入阻塞需要新的依据

若某个锁协议已经给出可靠的最坏阻塞上界 $B_i$，常见扩展把自身工作项换成 $E_i+B_i$。但 $B_i$ 必须依据具体协议计算，不能凭经验随意填写。

释放抖动、不可抢占段、缓存相关抢占延迟、自挂起等都可能改变干扰计算。使用保守上界时，判定不通过意味着“当前分析无法保证”，不一定代表实际必然违约。

## C++17：受限截止期的精确基本判定

下面程序对应无阻塞、无抖动、无自挂起的单机固定优先级模型。输入按**从高到低**的优先级排列；可以先按周期排序得到 RM，或按相对截止期排序得到 DM。

返回每个任务的最坏响应时间；若不可调度，返回 `std::nullopt`；不合法的时间参数抛出异常。使用整数时间，单个参数不超过 $10^9$，累加前先判断是否已超过截止期，避免乘法溢出。

```cpp
/**
 * @brief 判定受限截止期任务集合在给定固定优先级下是否可调度。
 * @param tasks 输入任务，按优先级从高到低排列，不修改输入。
 * @return 各任务的最坏响应时间；不可调度时返回 std::nullopt。
 * @throws std::invalid_argument 时间非正、超出范围或截止期大于周期。
 */
std::optional<std::vector<Time>> analyze_fixed_priority(
    const std::vector<RealtimeTask>& tasks) {
    validate_realtime_tasks(tasks);

    std::vector<Time> response_times;
    response_times.reserve(tasks.size());
    for (std::size_t i = 0; i < tasks.size(); ++i) {
        const auto& task = tasks[i];
        Time response = task.mExecution;
        if (response > task.mDeadline) {
            return std::nullopt;
        }

        while (true) {
            Time demand = task.mExecution;
            for (std::size_t j = 0; j < i; ++j) {
                const auto& higher = tasks[j];
                const Time releases = response / higher.mPeriod +
                                      (response % higher.mPeriod != 0);
                // 先用剩余容量比较，只有不会超过截止期时才乘加。
                if (releases > (task.mDeadline - demand) /
                                   higher.mExecution) {
                    return std::nullopt;
                }
                demand += releases * higher.mExecution;
            }
            if (demand == response) {
                response_times.push_back(response);
                break;
            }
            response = demand;
        }
    }
    return response_times;
}

```

对前面的可行例子，函数返回的最坏响应时间为 `2, 5`。这是解析判定，保证严格限于程序声明的任务模型。

## EDF 加预算：CBS 与资源预留

EDF 决定谁先执行，但一个实际超出预算的任务仍可能影响其他任务。CBS（Constant Bandwidth Server）在 EDF 外增加预算与补充规则，用来约束服务消耗和提供隔离。

以服务器预算 $Q$、周期 $P$ 表示预留份额，名义带宽为 $Q/P$。预算耗尽后的延后或补充行为是算法的一部分，不能理解为“任何滑动窗口里都可以无条件执行 $Q$”。

Linux `SCHED_DEADLINE` 使用 EDF 与 CBS 思路，并且需要相应准入控制；`runtime`、`deadline`、`period` 与任务实际 WCET / 截止期的对应关系，也必须由调用者正确建立。实现语义见 [Linux Deadline Task Scheduling](https://docs.kernel.org/scheduler/sched-deadline.html)（核对日期：2026-11-14）。

### C++ 实现：隐式截止期硬 CBS 的预算步骤

下面固定服务器截止期等于周期，使用**硬 CBS** 的教学变体：预算耗尽后暂停到当前服务器截止时刻，随后补充预算。EDF 负责比较服务器的调度截止期；外层还需要准入控制和定时器。

```cpp
/** @brief 硬 CBS 服务器的预算状态，初始尚未建立周期。 */
struct CbsServer {
    Time mBudget;
    Time mPeriod;
    Time mRemaining = 0;
    Time mDeadline = 0;
    bool mThrottled = false;
};

/**
 * @brief 唤醒或补充硬 CBS 服务器，防止提前唤醒绕过预算限制。
 * @param server 输入输出服务器状态，预算不超过周期。
 * @param now 非负当前时刻；now + period 不超过 10^9。
 * @return 当前允许参与 EDF 竞争时为 true。
 * @throws std::invalid_argument 时间或预算状态不合法。
 */
bool wake_cbs(CbsServer& server, Time now) {
    constexpr Time kLimit = 1'000'000'000;
    if (server.mBudget <= 0 || server.mPeriod < server.mBudget ||
        server.mPeriod > kLimit || now < 0 || now > kLimit - server.mPeriod ||
        server.mRemaining < 0 || server.mRemaining > server.mBudget ||
        server.mDeadline < 0 || server.mDeadline > kLimit) {
        throw std::invalid_argument("CBS 参数或状态不合法");
    }
    if (server.mThrottled && now < server.mDeadline) return false;
    const bool reset = server.mDeadline <= now ||
        server.mRemaining * server.mPeriod >
            server.mBudget * (server.mDeadline - now);
    if (reset) {
        server.mRemaining = server.mBudget;
        server.mDeadline = now + server.mPeriod;
        server.mThrottled = false;
    }
    return !server.mThrottled && server.mRemaining > 0;
}

/**
 * @brief 扣除服务器实际消耗的预算，耗尽后进入暂停状态。
 * @param server 输入输出服务器状态，必须已经通过 wake_cbs。
 * @param elapsed 正实际执行时间，不超过当前剩余预算。
 * @throws std::invalid_argument 服务器正在暂停或执行量超出预算。
 */
void account_cbs(CbsServer& server, Time elapsed) {
    if (server.mThrottled || elapsed <= 0 || elapsed > server.mRemaining) {
        throw std::invalid_argument("CBS 执行量超出当前可用预算");
    }
    server.mRemaining -= elapsed;
    if (server.mRemaining == 0) server.mThrottled = true;
}
```

唤醒时的交叉乘法就是比较“剩余预算 / 剩余窗口”与预留带宽 $Q/P$。参数限制保证乘积安全。完整系统应在预算耗尽的精确时刻停止执行，并在补充时刻再次调用 `wake_cbs()`。

## 多核与实际成本会改变结论

- 单机 EDF 的 $U\le1$ 不能直接改写成“$m$ 核只要 $U\le m$ 就总能满足截止期”。任务并行能力和瞬时竞争仍然限制可行性。
- 分区调度先把任务放到某个核，再在核内分析；全局调度允许迁移，两者需要不同的判据。
- WCET 应覆盖目标硬件和运行条件；平均执行时间不能代替最坏执行预算。
- 调度开销、不可抢占区和资源阻塞要进入分析，不能仅在平均性能测试中观察。

从学习路线看，先掌握“EDD 优化静态最大延误、EDF 判定动态可行性、RM / DM 用固定优先级组织任务”，再用需求界与响应时间迭代验证，能避免把几个相似名字混成同一个规则。

## 编译与核对

把本文代码块按顺序放进 `realtime_scheduling.cpp`，追加下面的入口。前半部分核对策略选择，后半部分核对解析判定与服务器预算。

```cpp
/** @brief 核对静态顺序、动态选择、可调度性与 CBS 预算。 */
int main() {
    const std::vector<DeadlineJob> jobs{{0, 4, 4}, {0, 2, 5}, {0, 3, 6}};
    assert((edd_order(jobs) == std::vector<std::size_t>{0, 1, 2}));
    const auto plan = moore_hodgson(jobs);
    assert((plan.mOnTime == std::vector<std::size_t>{1, 2}));
    assert((plan.mLate == std::vector<std::size_t>{0}));

    const std::vector<ReadyJob> ready{{10, 2}, {12, 7}};
    assert(pick_edf(ready) == 0);
    assert(pick_llf(ready, 4) == 1);
    assert(!edf_window_fits({{2, 10, 3}, {2, 10, 3}}, 3));

    const std::vector<RealtimeTask> different{{1, 5, 5}, {1, 10, 3}};
    assert((rm_order(different) == std::vector<std::size_t>{0, 1}));
    assert((dm_order(different) == std::vector<std::size_t>{1, 0}));
    const auto feasible = analyze_fixed_priority({{2, 5, 5}, {3, 7, 7}});
    assert(feasible.has_value());
    assert((*feasible == std::vector<Time>{2, 5}));
    assert(!analyze_fixed_priority({{2, 5, 5}, {4, 7, 7}}));
    const auto harmonic = analyze_fixed_priority({{1, 2, 2}, {2, 4, 4}});
    assert(harmonic && (*harmonic == std::vector<Time>{1, 4}));

    CbsServer server{2, 5};
    assert(wake_cbs(server, 0) && server.mDeadline == 5);
    account_cbs(server, 2);
    assert(!wake_cbs(server, 2));
    assert(wake_cbs(server, 5));
    assert(server.mRemaining == 2 && server.mDeadline == 10);
    return 0;
}
```

```shell
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic realtime_scheduling.cpp -o realtime_scheduling
./realtime_scheduling
```

正常退出表示这些断言通过。测试输入体现各规则的区别；要获得系统级截止期保证，还必须满足对应定理的全部模型条件。
