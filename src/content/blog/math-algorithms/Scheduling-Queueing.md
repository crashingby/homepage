---
title: 调度与排队论：从等待时间公式到 SRPT、LAS 和 Gittins
date: 2026-11-14
tags: [排队论, 调度算法, M/G/1, SRPT, PS, LAS, Gittins]
summary: 从工作量守恒和 Little 定律推导 FCFS 的 P–K 公式与非抢占优先级队列，分析 PS、SJF、SRPT 的延迟及 LAS 对服务分布的依赖，并在对应小节给出 cμ、SERPT 和 Gittins 的 C++17 选择代码。
series: 调度算法与数学分析
seriesOrder: 4
---

# 调度与排队论：从等待时间公式到 SRPT、LAS 和 Gittins

有限任务的时间线回答“这四个任务怎样执行”；排队论回答“任务一直随机到来时，长期平均等待多久”。两种分析互相补充，但不能把有限样本的一次结果直接当成稳态定理。

本篇中的 **$T$ 指到达至完成的周转 / 系统逗留时间**，$W$ 指没有获得服务的累计等待时间。它们与操作系统教材里的首次响应时间不是同一个量。调度规则本身见[经典单机调度](/blog/math-algorithms/Classical-Scheduling)和[公平调度](/blog/math-algorithms/Fair-Scheduling)。

如果任务只有一段服务、没有阻塞，单个任务满足 $T=W+S$。这里从确定的任务序列转向随机到达与随机长度：策略既可能知道真实长度，也可能只知道类别、概率分布和已经获得的服务量；这些信息条件会改变可用算法和最优性结论。

## 统一随机模型：M/G/1

基本假设为：

- 到达过程是速率 $\lambda$ 的 Poisson 过程，即 M。
- 服务时间 $S>0$ 独立同分布，服从一般分布 G，并与到达独立。
- 只有一个单位速度服务器，即 1。
- 队列容量无限，没有丢弃、超时取消、休假和切换开销。
- 策略工作保持；若允许抢占，则可从原进度恢复。

定义：

$$
m=\mathbb E[S],\qquad
\rho=\lambda m,\qquad
C_S^2=\frac{\operatorname{Var}(S)}{m^2}.
$$

$\rho$ 是负载，$C_S^2$ 是服务时间的平方变异系数。常见稳定稳态分析要求 $\rho<1$。需要注意，**稳定不等于所有性能指标的期望都有限**；例如 FCFS 的有限平均等待还需要有限二阶矩。

若一个策略引入额外重算或切换，实际服务需求就发生变化，必须重新计算负载。不能把无成本抢占模型中的结论原样用于这种系统。

### C++ 示例的共用头文件

FCFS、SJF、SRPT 的执行代码在[经典单机调度](/blog/math-algorithms/Classical-Scheduling)对应小节，PS 的服务分配和 LAS 的选择代码在[公平调度](/blog/math-algorithms/Fair-Scheduling)对应小节。本篇在 $c\mu$、SERPT、Gittins 的讲解旁补上各自的选择代码；将它们与下面的头文件按顺序放进同一个 C++17 文件即可编译。

```cpp
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>
```

## 工作量相同，为什么平均人数会不同

### 剩余工作量的轨迹

令 $V(t)$ 表示系统内全部剩余处理量。固定一条到达与服务长度样本路径：

- 每到来一个长度为 $p_i$ 的任务，$V$ 增加 $p_i$。
- 只要 $V(t)>0$，单位速度服务器使它以速率 1 减少。

因此，在上述工作保持、无开销模型里，FCFS、SJF、SRPT、PS 的**总剩余工作量轨迹相同**。不过系统任务数 $N(t)$ 可以不同：提前完成一个短任务，会少留一个等待完成的对象，却不改变已经处理的总工作量。

### 总周转时间等于人数曲线下的面积

考虑从空系统开始，到时刻 $H$ 所有有限输入都已经完成：

$$
\sum_iT_i
=\sum_i\int_0^H\mathbf1_{\{a_i\le t<C_i\}}\,\mathrm dt
=\int_0^H N(t)\,\mathrm dt.
$$

每个任务在系统中停留一秒，就给面积增加一单位。短任务先完成可以让人数曲线较早下降，这解释了“总工作一样，平均周转却不同”。

### Little 定律连接稳态平均值

在稳定且相应平均量存在的系统中：

$$
\boxed{\mathbb E[N]=\lambda\mathbb E[T],\qquad
\mathbb E[N_q]=\lambda\mathbb E[W].}
$$

第二式用于相应的等待人数 / 等待时间口径；非抢占单机时，$N_q$ 就是不含运行者的队列长度。PS 的流体模型没有相同的离散“正在等或正在跑”划分，不应机械套用这个 $N_q$ 解释。

Little 定律本身不要求 Poisson 到达，也不要求 FCFS。它给出人数、流量和时间之间的关系，但仅知道到达率，仍不能据此决定平均延迟。已有[负载均衡笔记](/blog/math-algorithms/Load-Balancing)从多服务器分流角度讨论了这一关系。

## FCFS 的 Pollaczek–Khinchine 公式

### 先看新任务遇到的剩余服务

采用非抢占 FCFS。令 $B$ 表示到达时正在运行任务的剩余服务量；服务器空闲时取 0。

一段长度为 $s$ 的服务过程，其剩余量从 $s$ 线性降至 0，曲线下的面积为 $s^2/2$。长时间观察中，单位时间完成约 $\lambda$ 个任务，所以时间平均剩余量为：

$$
\mathbb E[B]=\frac{\lambda\mathbb E[S^2]}2.
$$

Poisson 到达具有 **PASTA（Poisson Arrivals See Time Averages）** 性质，因此到达者观察到的平均剩余量等于这一时间平均值。这个“随机到达更容易撞上长服务段”的效应，是二阶矩出现的原因。

### 把等待拆成正在服务和前面的排队者

FCFS 下，一个新任务需要等当前剩余服务，以及队列中已经排在前面的所有任务：

$$
\mathbb E[W]=\mathbb E[B]+\mathbb E[N_q]\mathbb E[S].
$$

尚未服务任务的长度与其此前等待状态独立，结合 $\mathbb E[N_q]=\lambda\mathbb E[W]$：

$$
\mathbb E[W]=\frac{\lambda\mathbb E[S^2]}2+\rho\mathbb E[W].
$$

移项得到 **P–K 公式**：

$$
\boxed{
\mathbb E[W_{\mathrm{FCFS}}]
=\frac{\lambda\mathbb E[S^2]}{2(1-\rho)},\qquad
\mathbb E[T_{\mathrm{FCFS}}]
=m+\frac{\lambda\mathbb E[S^2]}{2(1-\rho)}.
}
$$

公式和剩余服务面积推导可对照 [MIT 的 M/G/1 讲义](https://web.mit.edu/modiano/www/6.263/lec8.pdf)。这里是 **FCFS 的等待公式**，不能因为系统同属 M/G/1，就给 SJF、SRPT 或 PS 直接套上它。

### 用方差解释延迟

由 $\mathbb E[S^2]=m^2(1+C_S^2)$：

$$
\mathbb E[W_{\mathrm{FCFS}}]
=\frac{\rho m(1+C_S^2)}{2(1-\rho)}.
$$

固定平均服务时间和利用率时，服务长度波动越大，FCFS 的平均等待越长。这里的波动通过二阶矩计入，并不是只看最长任务一次出现了多少秒。

若 $\mathbb E[S]<\infty$、$\rho<1$，但 $\mathbb E[S^2]=\infty$，系统可以稳定而 FCFS 的平均等待为无穷。有限实验仍会得到有限数字，所以还必须检查分布尾部和估计的不确定性。

## PS：平均周转不依赖服务时间方差

在理想等权 M/G/1/PS 模型中：

$$
\boxed{\mathbb E[T_{\mathrm{PS}}\mid S=x]=\frac{x}{1-\rho},
\qquad \mathbb E[T_{\mathrm{PS}}]=\frac m{1-\rho}.}
$$

条件平均减速比为 $1/(1-\rho)$，与任务长度 $x$ 无关。这个等式是稳态平均结果，不表示某个具体任务每时每刻都拿到固定的 $1-\rho$ 速率。PS 与 SRPT 的条件响应公式可见 [Bansal 与 Harchol-Balter 的分析](https://www.cs.cmu.edu/~harchol/Papers/Sigmetrics01.pdf)。

减去两个平均周转公式：

$$
\mathbb E[T_{\mathrm{FCFS}}]-\mathbb E[T_{\mathrm{PS}}]
=\frac{\rho m}{2(1-\rho)}(C_S^2-1).
$$

因此，在完全相同的理想负载下：

- $C_S^2>1$：PS 平均周转比 FCFS 小。
- $C_S^2=1$：二者平均周转相等。
- $C_S^2<1$：FCFS 平均周转比 PS 小。

取 $m=1\ \mathrm{s}$、$\rho=0.8$：

| 服务时间波动 | FCFS 平均周转 | PS 平均周转 |
| --- | --- | --- |
| $C_S^2=0$，确定长度 | $3\ \mathrm{s}$ | $5\ \mathrm{s}$ |
| $C_S^2=1$ | $5\ \mathrm{s}$ | $5\ \mathrm{s}$ |
| $C_S^2=9$ | $21\ \mathrm{s}$ | $5\ \mathrm{s}$ |

这个表只比较平均周转。首次响应、尾部、加权公平和实际切换成本还需要分别分析。

## 非抢占优先级队列：高等级仍可能被长任务挡住

### 多类别模型

将任务分为 $K$ 类，第 1 类优先级最高，每类独立 Poisson 到达；同类 FCFS，类内服务时间独立同分布，调度不使用该任务尚未揭示的具体长度。

记：

$$
\rho_k=\lambda_k\mathbb E[S_k],\qquad
A_k=\sum_{j=1}^k\rho_j,\qquad A_0=0,
$$

$$
B_0=\frac12\sum_{j=1}^K\lambda_j\mathbb E[S_j^2],\qquad
\rho=A_K<1.
$$

对于第 $k$ 类任务，记平均等待为 $\overline W_k$。它要等：当前运行者的剩余量、已有的高优先级与同级排队任务、等待期间新来的更高优先级任务。

由 PASTA 与逐类 Little 定律：

$$
\overline W_k
=B_0+\sum_{j=1}^{k}\rho_j\overline W_j
+\overline W_k\sum_{j=1}^{k-1}\rho_j.
$$

其中同级后来者排在它后面，所以最后一项只包括严格高优先级。逐类解递推可得：

$$
\boxed{\overline W_k=
\frac{B_0}{(1-A_{k-1})(1-A_k)}.}
$$

条件、递推和闭式公式可对照 [MIT 优先级队列讲义](https://ocw.mit.edu/courses/1-203j-logistical-and-transportation-planning-methods-fall-2006/aece89b6e5d7f4d41d10a3dd1fa503b0_lec8.pdf)。

### 一个可以手算的例子

高优先级任务到达率 $\lambda_1=0.2$，固定长度 1；低优先级任务到达率 $\lambda_2=0.1$，固定长度 4。时间单位为秒：

$$
\rho_1=0.2,\quad\rho_2=0.4,\quad
B_0=\frac{0.2\times1^2+0.1\times4^2}{2}=0.9.
$$

于是：

$$
\overline W_1=\frac{0.9}{0.8}=1.125,\qquad
\overline W_2=\frac{0.9}{0.8\times0.4}=2.8125.
$$

即使是最高优先级，分子仍含低优先级任务的二阶矩：**非抢占服务器已经开始运行一个长任务时，高优先级也必须等待它结束。**

若允许抢占恢复，分析中的阻挡项会改变，不能继续用这个非抢占公式。

## 等待守恒到底守恒了什么

在上述非抢占严格优先级模型里：

$$
\begin{aligned}
\sum_{k=1}^K\rho_k\overline W_k
&=B_0\sum_{k=1}^K
\frac{\rho_k}{(1-A_{k-1})(1-A_k)}\\
&=B_0\sum_{k=1}^K
\left(\frac1{1-A_k}-\frac1{1-A_{k-1}}\right)\\
&=\frac{\rho B_0}{1-\rho}.
\end{aligned}
$$

中间利用 $A_k-A_{k-1}=\rho_k$ 得到望远镜求和。改变类别优先级顺序，不改变这个按**负载**加权的等待总量。

然而，随机到达任务的总体平均等待是：

$$
\mathbb E[W]=
\frac{\sum_k\lambda_k\overline W_k}{\sum_k\lambda_k}.
$$

它按到达率加权，并不是按负载 $\rho_k=\lambda_k\mathbb E[S_k]$ 加权。不同类别的平均长度不一样时，前一个守恒式并不要求后一个平均值不变。

更不能把这条非抢占类别公式直接套到使用剩余量信息的 SRPT。所谓“调度只能让一部分人变好、让另一部分人等量变差”，缺少了指标权重和模型前提。

### $c\mu$ 规则与 WSPT 的联系

若类别 $k$ 的每个任务每单位逗留时间产生成本 $c_k$，单位时间平均成本为 $\sum_k c_k\lambda_k\mathbb E[T_k]$。在上述类别模型的非抢占固定优先级方案中，按：

$$
c_k\mu_k=\frac{c_k}{\mathbb E[S_k]}
$$

从大到小分配优先级，可以最小化这个成本。该规则可从相邻类别交换推导，见上述 MIT 讲义。

它与静态 [WSPT](/blog/math-algorithms/Classical-Scheduling) 的“权重除以处理量”相似，但这里按类别平均服务时间排序，不能据此把任意分布、任意可抢占动态问题都化为同一个比值。

### C++ 实现：按类别成本率生成优先级

```cpp
/** @brief 类别的单位逗留成本和平均服务时间。 */
struct ClassCost {
    long double mCost;
    long double mMeanService;
};

/**
 * @brief 按 c / E[S] 降序生成非抢占类别优先级。
 * @param classes 类别统计，成本非负，平均服务时间为正，均须有限。
 * @return 从高到低的类别下标，同分保留输入顺序。
 * @throws std::invalid_argument 参数不是合法的有限统计量。
 */
std::vector<std::size_t> cmu_order(const std::vector<ClassCost>& classes) {
    std::vector<long double> rates;
    for (const auto& item : classes) {
        if (!std::isfinite(item.mCost) || item.mCost < 0 ||
            !std::isfinite(item.mMeanService) || item.mMeanService <= 0) {
            throw std::invalid_argument("类别成本或均值不合法");
        }
        const long double rate = item.mCost / item.mMeanService;
        if (!std::isfinite(rate)) throw std::invalid_argument("成本率溢出");
        rates.push_back(rate);
    }
    std::vector<std::size_t> order(classes.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto lhs, auto rhs) {
        return rates[lhs] > rates[rhs];
    });
    return order;
}
```

外层按这个类别优先级选择队列，同类保持 FCFS。这里使用的是类别平均服务量，不会在运行途中偷偷读取某个任务尚未揭示的真实长度。

## SJF 与 SRPT：把长度信息写进延迟公式

这一节假设服务时间分布连续，有密度 $f(x)$、分布函数 $F(x)$，有限二阶矩，且 $\rho<1$。连续性用于避免正概率的等长任务及其同分规则问题。

定义由长度不超过 $x$ 的任务贡献的负载：

$$
\rho(x)=\lambda\int_0^x u f(u)\,\mathrm du.
$$

### SJF 的条件等待

把长度区间划成越来越细的非抢占优先级类别，短区间优先。对长度 $x$ 附近的一个趋于无穷小类别，上一节公式的两个累积负载都趋近 $\rho(x)$，得到：

$$
\mathbb E[W_{\mathrm{SJF}}\mid S=x]
=\frac{\lambda\mathbb E[S^2]}{2(1-\rho(x))^2},
$$

$$
\mathbb E[T_{\mathrm{SJF}}\mid S=x]
=x+\frac{\lambda\mathbb E[S^2]}{2(1-\rho(x))^2}.
$$

短任务只会被排队中的更短任务插队，但仍要等待任意长度的当前运行者，因而分子保留了完整的 $\mathbb E[S^2]$。长任务对应较大的 $\rho(x)$，受到更多竞争。

这里是持续随机到达下的条件平均分析，与“所有任务同时到达时 SPT 的交换证明”是两个不同层次的结果。

### SRPT 的条件周转

定义截断二阶矩：

$$
M_2(x)=\mathbb E[\min(S,x)^2]
=\int_0^x u^2f(u)\,\mathrm du+x^2(1-F(x)).
$$

SRPT 的条件周转可以拆成首次获得服务前的时间，以及开始后直到完成的时间：

$$
\boxed{
\mathbb E[T_{\mathrm{SRPT}}\mid S=x]
=\frac{\lambda M_2(x)}{2(1-\rho(x))^2}
+\int_0^x\frac{\mathrm du}{1-\rho(u)}.
}
$$

第一项不是整个生命周期内的累计等待；第二项已经包含开始运行之后遭遇的抢占。若要得到本系列定义的总等待，应再用 $\mathbb E[W\mid S=x]=\mathbb E[T\mid S=x]-x$。

公式可对照 [SRPT 原始分析文献中的等式 1–3](https://www.cs.cmu.edu/~harchol/Papers/Sigmetrics01.pdf)。直觉上，任务剩余量逐渐缩小时，能够抢占它的新任务集合也逐渐缩小，受到的竞争负载从较大的 $\rho(x)$ 向较小的 $\rho(u)$ 变化。

总体平均需要再按任务长度分布积分：

$$
\mathbb E[T]=\int_0^\infty \mathbb E[T\mid S=x]f(x)\,\mathrm dx.
$$

不能把平均长度 $m$ 直接代进条件公式来代替积分；通常 $g(\mathbb E[S])\ne\mathbb E[g(S)]$。

## M/M/1 中“调度无关”需要信息条件

若 $S$ 为速率 $\mu$ 的指数分布，$m=1/\mu$、$\mathbb E[S^2]=2/\mu^2$，FCFS 与 PS 的平均周转都为：

$$
\mathbb E[T]=\frac1{\mu-\lambda}.
$$

指数分布的无记忆性意味着：**在不知道真实长度，只观察到任务尚未完成时**，已经服务一段时间不改变未来剩余量的指数分布。工作保持、无开销且不利用未揭示长度的调度，因而有相同的总体平均人数和周转。

但“在到达时就知道每个任务的真实长度”的 SRPT 使用了更多信息。即使这些真实长度最初来自指数分布，也不能用无记忆性把已知长度的信息抹掉，更不能宣称所有调度都一样。

## 未知长度：从已服务量到条件剩余时间

### LAS / FB：服务年龄什么时候值得优先

LAS 选择累计获得服务最少的任务，同龄最小者在连续 FB 模型中共享处理器。它的设计动机、年龄追平过程、与 MLFQ 的关系及 C++ 代码，见[公平与反馈调度的 LAS / FB 小节](/blog/math-algorithms/Fair-Scheduling#las-fb按累计服务量优先试跑)。这里讨论它为什么依赖服务分布。

已获得服务 $u$ 但尚未完成，说明 $S>u$。再运行 $h>0$ 单位后能够完成的条件概率是：

$$
\Pr(S-u\le h\mid S>u)
=\frac{F(u+h)-F(u)}{1-F(u)},
$$

要求 $1-F(u)>0$。如果这个概率随 $u$ 增大而减小，那么给相同的试跑预算时，年轻任务更容易完成，LAS 的偏好就有了分布上的依据；如果它随年龄增大而增加，老任务反而可能更接近完成。

对于有密度的服务分布，可以进一步定义**完成风险率**：

$$
\eta(u)=\frac{f(u)}{1-F(u)}.
$$

在连续性条件下，$\eta(u)\,\mathrm du$ 近似表示“已经服务到 $u$ 且未完成，再服务很短的 $\mathrm du$ 就完成”的概率。它衡量服务年龄对近期完成机会的提示作用。

在相同服务分布和负载、$\rho<1$ 的基本 M/G/1 模型中，允许无成本抢占恢复，连续 FB 与 PS 的**总体平均周转**有如下比较：

- $\eta(u)$ 随年龄非增时，$\mathbb E[T_{\mathrm{FB}}]\le\mathbb E[T_{\mathrm{PS}}]$。
- $\eta(u)$ 随年龄非减时，$\mathbb E[T_{\mathrm{FB}}]\ge\mathbb E[T_{\mathrm{PS}}]$。
- 风险率为常数时，对应指数分布，两者总体平均周转相同。

这些结论及其条件见 Wierman、Bansal、Harchol-Balter 的[FB 与 PS 平均周转比较论文](https://www.cs.cmu.edu/~harchol/Papers/conjecture.pdf)。它们比较的是总体均值，不保证每个长度组或尾延迟都有相同方向的改善；风险率不单调时，也不能仅凭方差大或某个分布标签来决定优劣。

一个不需要稳态公式的反例是：两个实际长度都为 2 的任务同时到达。连续 FB 从一开始就让它们各以 $1/2$ 速度运行，二者都在时刻 4 完成，平均周转为 4；FCFS 的完成时刻为 2、4，平均为 3。这只是有限输入的比较，但足以说明“未知长度时，LAS 总是最优”并不成立。

策略执行时，LAS 只使用已服务量；评价其效果时，仍需要知道长度分布。下一节的 SERPT 则进一步把分布用于每次选择，直接计算条件平均剩余时间。

### SERPT：选择条件期望剩余时间最小者

已获得服务 $u$ 但尚未完成，意味着知道 $S>u$。条件平均剩余时间是：

$$
m(u)=\mathbb E[S-u\mid S>u]
=\frac{\int_u^\infty\Pr(S>x)\,\mathrm dx}{\Pr(S>u)},
$$

要求分母为正。SERPT（Shortest Expected Remaining Processing Time）按 $m(u)$ 从小到大选择任务。

它不等于 $\mathbb E[S]-u$。例如总长度有 $90\%$ 概率为 1、$10\%$ 概率为 100，初始均值为 10.9；执行 1 单位后仍未完成，就确定剩余 99，而不是 9.9。

对于指数分布，$m(u)=1/\mu$ 始终不变；对于其他分布，$m(u)$ 可能升高、降低或不单调。SERPT 是自然的条件均值策略，但一般不能等同于 Gittins。二者及变体的区别见 [Simple Near-Optimal Scheduling for the M/G/1](https://arxiv.org/abs/1907.10792)。

### C++ 实现：根据离散分布计算条件剩余均值

```cpp
/** @brief 一个可能的总服务时间与其先验概率。 */
struct SizePoint {
    long double mSize;
    long double mProbability;
};

/** @brief 长度未知任务的可观察状态：先验分布和已服务量。 */
struct ObservedJob {
    std::vector<SizePoint> mDistribution;
    long double mAttained;
};

/**
 * @brief 验证离散分布和未完成条件，返回幸存概率。
 * @param job 未完成任务状态，所有长度为正，概率非负且和接近 1。
 * @return Pr(S > attained)，严格大于 0。
 * @throws std::invalid_argument 分布或未完成状态不合法。
 */
long double surviving_mass(const ObservedJob& job) {
    if (!std::isfinite(job.mAttained) || job.mAttained < 0) {
        throw std::invalid_argument("已服务量不合法");
    }
    long double total = 0;
    long double surviving = 0;
    for (const auto& point : job.mDistribution) {
        if (!std::isfinite(point.mSize) || point.mSize <= 0 ||
            !std::isfinite(point.mProbability) || point.mProbability < 0) {
            throw std::invalid_argument("离散分布参数不合法");
        }
        total += point.mProbability;
        if (point.mSize > job.mAttained) surviving += point.mProbability;
    }
    if (std::abs(total - 1) > 1e-12L || surviving <= 0) {
        throw std::invalid_argument("分布未归一化或任务已不可能尚未完成");
    }
    return surviving;
}

/**
 * @brief 计算已知尚未完成时的条件期望剩余服务量。
 * @param job 输入可观察状态，不修改输入。
 * @return E[S - attained | S > attained]。
 */
long double expected_remaining(const ObservedJob& job) {
    const long double surviving = surviving_mass(job);
    long double weighted_remaining = 0;
    for (const auto& point : job.mDistribution) {
        if (point.mSize > job.mAttained) {
            weighted_remaining +=
                point.mProbability * (point.mSize - job.mAttained);
        }
    }
    return weighted_remaining / surviving;
}

/**
 * @brief SERPT 选择条件期望剩余服务量最小者。
 * @param ready 当前就绪未完成任务，允许各自具有不同分布。
 * @return 候选下标；空输入返回 std::nullopt，同分保留输入顺序。
 */
std::optional<std::size_t> pick_serpt(const std::vector<ObservedJob>& ready) {
    std::optional<std::size_t> best;
    long double minimum = std::numeric_limits<long double>::infinity();
    for (std::size_t i = 0; i < ready.size(); ++i) {
        const long double remaining = expected_remaining(ready[i]);
        if (!best || remaining < minimum) {
            best = i;
            minimum = remaining;
        }
    }
    return best;
}
```

只有 `mSize > mAttained` 的可能性可以保留。外层运行任务后更新已服务量；在任务完成、新任务到达或候选分数次序可能变化时重新选择。

### Gittins：把“先试一段，再决定”算进去

在只观察服务年龄、知道长度分布的基本模型中，考虑再给任务试运行 $\Delta>0$ 的预算。可以定义调度指数：

$$
G(u)=\sup_{\Delta>0}
\frac{\Pr(S-u\le\Delta\mid S>u)}
{\mathbb E[\min(S-u,\Delta)\mid S>u]}.
$$

分子是预算内完成的概率，分母是这次尝试实际消耗的期望服务量。选择较大的指数，允许任务在试跑未完成后更新判断并暂停。

若剩余长度确定为 $r$，选择 $\Delta=r$ 得到 $G=1/r$，因此退化为最短剩余时间规则。长度未知时，指数还包含短时间试探后重新选择的价值，单一的期望剩余时间未必能概括。

在独立 Poisson 到达、已知正确的任务分布、单机、允许无成本抢占恢复等相应 M/G/1 条件下，Gittins 对可用信息下的平均周转具有最优性。严格模型与证明见 [The Gittins Policy in the M/G/1 Queue](https://ziv.codes/scully_gittins_2021/scully_gittins_2021.pdf)，直觉和 C++ 计算实现见本站 [Gittins 笔记](/blog/math-algorithms/Gittins)。

### C++ 实现：枚举有完成概率变化的试跑预算

离散分布中，只需要考虑剩余长度的可能取值：两次可能完成之间，完成概率不变而尝试成本增加，因此区间内部不会出现更好的比值。下面把预算枚举直接写出来，便于和定义逐项对应。

```cpp
/**
 * @brief 枚举离散剩余长度，计算调度版 Gittins 指数。
 * @param job 当前未完成任务的可观察状态，不修改输入。
 * @return 单位期望试跑成本能获得的最大完成概率。
 */
long double gittins_index(const ObservedJob& job) {
    static_cast<void>(surviving_mass(job));
    std::vector<long double> budgets;
    for (const auto& point : job.mDistribution) {
        if (point.mSize > job.mAttained && point.mProbability > 0) {
            budgets.push_back(point.mSize - job.mAttained);
        }
    }
    std::sort(budgets.begin(), budgets.end());
    budgets.erase(std::unique(budgets.begin(), budgets.end()), budgets.end());
    long double best = 0;
    for (const long double budget : budgets) {
        long double completion_mass = 0;
        long double expected_cost = 0;
        for (const auto& point : job.mDistribution) {
            if (point.mSize <= job.mAttained) continue;
            const long double remaining = point.mSize - job.mAttained;
            if (remaining <= budget) completion_mass += point.mProbability;
            expected_cost += point.mProbability * std::min(remaining, budget);
        }
        best = std::max(best, completion_mass / expected_cost);
    }
    return best;
}

/**
 * @brief 选择 Gittins 指数最大的就绪未完成任务。
 * @param ready 当前候选状态，不修改输入。
 * @return 候选下标；空输入返回 std::nullopt，同分保留输入顺序。
 */
std::optional<std::size_t> pick_gittins(const std::vector<ObservedJob>& ready) {
    std::optional<std::size_t> best;
    long double maximum = 0;
    for (std::size_t i = 0; i < ready.size(); ++i) {
        const long double index = gittins_index(ready[i]);
        if (!best || index > maximum) {
            best = i;
            maximum = index;
        }
    }
    return best;
}
```

分子和分母都应除以幸存概率，但计算比值时相同归一化因子抵消，因此代码可以直接使用未归一的幸存概率质量。此直观版本对 $m$ 个支持点需要 $O(m^2)$ 时间；[Gittins 专题](/blog/math-algorithms/Gittins)还给出了排序后线性扫描的实现。

## 预测误差为什么值得单独建模

实际系统往往只有估计长度 $\widehat p_i$。一个简单做法是把预测剩余量写成 $\max(\widehat p_i-s_i(t),0)$，再执行类似 SRPT 的选择。

但严重低估的任务会进入“预测剩余量已经为零，实际上仍没结束”的状态。如果始终把零当成最高优先级，它可能继续阻挡其他任务。

这不是一个小的实现细节：使用估计长度与使用真实长度，是不同的信息模型。关于朴素估计 SRPT 的性能边界及改进，见 [Uniform Bounds for Scheduling with Job Size Estimates](https://arxiv.org/abs/2110.00633)。

工程上需要明确预测耗尽后的规则，例如重新估计、限制连续运行预算或转入受保护的公平队列。每一种修改都会改变策略，应使用误差分布和真实轨迹验证。

## 从平均公式走到实际评估

| 数学结果 | 能解释的现象 | 不能直接承诺的结果 |
| --- | --- | --- |
| P–K 公式 | FCFS 对服务长度二阶矩很敏感 | 非 Poisson 到达、相关服务下的精确均值 |
| PS 条件均值 | 相同负载下平均减速比与长度无关 | 每个任务的固定速率或确定性截止期 |
| 优先级队列公式 | 不同类别之间的等待分配 | 抢占模型或有锁依赖的同样公式 |
| SRPT 最优性 | 精确长度、无成本抢占下的平均周转 | 每个长度组的尾延迟都最小 |
| Gittins 最优性 | 正确概率模型下利用未知长度信息 | 多机、批处理、显存约束下直接最优 |

做随机模拟时，应区分启动空队列的瞬态和稳态样本，使用足够长的运行、重复实验和置信区间。若观察窗口结束时还有任务未完成，不能只统计已完成任务后就把偏短的均值当成全体结果；应说明截尾处理，或停止到达后把观察队列排空。

对 GPU / LLM 服务，批大小会改变实际服务速率，抢占可能涉及 KV 状态搬运或重算，多阶段请求还同时占用不同资源。可以先用这些单机公式建立直觉，再结合[负载均衡](/blog/math-algorithms/Load-Balancing)与[vLLM 调度笔记](/blog/llm-inference/vllm-scheduler-strategy)检查模型与实际执行的差距。

## 编译与核对信息更新

把本文代码块依次放入 `queue_scheduling.cpp`，追加这个入口，核对“先看条件均值”与“先试一段”的选择差别。

```cpp
/** @brief 核对类别排序、SERPT 与 Gittins 的可手算例子。 */
int main() {
    assert((cmu_order({{1, 4}, {1, 1}}) == std::vector<std::size_t>{1, 0}));

    const ObservedJob stable{{{4, 1}}, 0};
    ObservedJob uncertain{{{1, 0.9L}, {100, 0.1L}}, 0};
    assert(std::abs(expected_remaining(uncertain) - 10.9L) < 1e-12L);
    assert(pick_serpt({stable, uncertain}) == 0);
    assert(std::abs(gittins_index(stable) - 0.25L) < 1e-12L);
    assert(std::abs(gittins_index(uncertain) - 0.9L) < 1e-12L);
    assert(pick_gittins({stable, uncertain}) == 1);

    // 已试跑 1 单位仍未完成，说明它属于总长度为 100 的可能性。
    uncertain.mAttained = 1;
    assert(std::abs(expected_remaining(uncertain) - 99) < 1e-12L);
    assert(std::abs(gittins_index(uncertain) - 1.0L / 99) < 1e-12L);
    assert(pick_gittins({stable, uncertain}) == 0);
    assert(!pick_serpt({}) && !pick_gittins({}));
    return 0;
}
```

```shell
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic queue_scheduling.cpp -o queue_scheduling
./queue_scheduling
```

程序正常退出表示断言通过。这里验证的是可观察状态下的分数与选择；持续到达的随机模拟还需要单独生成事件并统计完整周转时间。
