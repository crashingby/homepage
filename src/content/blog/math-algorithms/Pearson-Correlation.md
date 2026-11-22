---
title: 皮尔逊相关系数（PCC）
date: 2026-11-19
tags: [统计学, 相关系数, PCC, C++]
summary: 从期望、方差与协方差出发，说明皮尔逊相关系数如何通过标准化消除量纲、以夹角余弦度量线性关联，并给出总体与样本公式、手算示例和 C++17 实现。
---

# 皮尔逊相关系数（PCC）

在同一批输入上测量两种实现的耗时，每个输入都会得到一对数值 $(x_i, y_i)$。我们很自然会问：**当第一种实现耗时变长时，第二种实现是否也跟着成比例地变长？这种趋势有多规律？**

**皮尔逊相关系数（Pearson correlation coefficient，简称 PCC）** 就是用来回答这个问题的指标。它把两列配对数值之间的**线性关联方向与强弱**浓缩成一个 $[-1, 1]$ 之间的无量纲数值：

- **正值**表示两者倾向于同向变化（一种变慢时，另一种往往也变慢）；
- **负值**表示两者倾向于反向变化（一种变慢时，另一种往往变快）；
- **绝对值越接近 $1$**，散点越紧密地贴合在一条直线上；越接近 $0$，线性趋势越弱。

根据计算对象是已知概率分布还是实际观测数据，PCC 分别记作**总体相关系数 $\rho$** 与**样本相关系数 $r$**。下面先从概率基础出发引出 $\rho$，解释它为什么有效、代表什么，再过渡到实际工程中使用的样本公式 $r$。

## 基础铺垫：期望、方差与协方差

### 随机变量与期望

从可能的输入里随机抽取一个，让两种实现分别在**同一个输入**上运行。把随机试验的结果映射为数值的函数叫作**随机变量**。这里，第一种实现的耗时记作 $X$，第二种记作 $Y$。每抽到一个输入，就得到一对具体的观测值 $(x,y)$。

假设只有三种可能的输入，抽取概率和两种实现的耗时如下。表中每一行给出一对耗时及其出现概率，合起来就是 $(X,Y)$ 的**联合分布**。

| 输入 | 抽取概率 | 耗时 $X$（毫秒） | 耗时 $Y$（毫秒） |
| --- | ---: | ---: | ---: |
| A | $1/4$ | 2 | 6 |
| B | $1/2$ | 4 | 3 |
| C | $1/4$ | 6 | 8 |

**期望**用 $\mathbb E$ 表示。在这个例子里，求期望就是把每行的数值乘以该行的概率再相加。两列耗时的期望也叫**总体均值**，分别记为 $\mu_X$ 和 $\mu_Y$。

$$
\begin{aligned}
\mu_X=\mathbb E[X]&=\tfrac14\cdot 2+\tfrac12\cdot 4+\tfrac14\cdot 6=4,\\
\mu_Y=\mathbb E[Y]&=\tfrac14\cdot 6+\tfrac12\cdot 3+\tfrac14\cdot 8=5.
\end{aligned}
$$

### 方差与标准差

减去均值称为**中心化**。$X-\mu_X$ 表示第一种实现的耗时比自身均值高或低多少。因为 $\mu_X$ 就是 $X$ 的期望，所以偏差的期望 $\mathbb E[X-\mu_X]=0$。要衡量波动幅度，先将偏差平方，再取期望，得到**方差** $\operatorname{Var}(X)$。方差开平方得到**总体标准差** $\sigma_X$，单位与原始耗时相同。

$$
\operatorname{Var}(X)=\mathbb E[(X-\mu_X)^2],\qquad
\sigma_X=\sqrt{\operatorname{Var}(X)}.
$$

表中 $X$ 的三个偏差是 $-2,0,2$，加权平方和为 $\tfrac14(-2)^2+\tfrac12(0)^2+\tfrac14(2)^2=2$。$Y$ 的偏差是 $1,-2,3$，同法得到方差 $9/2$。所以 $\sigma_X=\sqrt{2}$，$\sigma_Y=3/\sqrt{2}$，两者都以毫秒为单位。

### 协方差

要描述两列数值怎样一起变化，就将同一行里两个变量的偏差相乘，再对这些乘积取期望。这个量叫**协方差**，用 $\operatorname{Cov}(X,Y)$ 表示。

$$
\operatorname{Cov}(X,Y)=\mathbb E[(X-\mu_X)(Y-\mu_Y)].
$$

- 两个耗时都高于各自的均值，或都低于各自的均值时，乘积为正；
- 一个耗时高于自身均值，另一个低于自身均值时，乘积为负。

例如抽到 A 时，两个偏差为 $-2$ 和 $1$，方向相反；抽到 C 时，偏差为 $2$ 和 $3$，方向相同。把三行的偏差乘积按概率加权，得到协方差 $1\,\mathrm{ms}^2$。

$$
\tfrac14(-2)(1)+\tfrac12(0)(-2)+\tfrac14(2)(3)=1.
$$

## 什么是 PCC：消除量纲的协同变化

### 协方差的局限：只知道方向，看不出强弱

协方差 $\operatorname{Cov}(X,Y)=1\,\mathrm{ms}^2>0$ 告诉我们，整体上 $X$ 与 $Y$ 倾向于同向波动。但只看数值 $1$，我们无法判断这种关联到底算强还是弱——因为**协方差带着单位，而且会随数据尺度放大或缩小**。

如果把上面的耗时从「毫秒」换算成「微秒」，所有数值乘以 $1000$，数据背后的规律完全没变，协方差却会暴涨一百万倍，变成 $10^6\,\mu\mathrm{s}^2$。面对一个随单位剧烈跳动的数字，我们急需一把统一的标尺。

### 总体皮尔逊相关系数 $\rho$

解决尺度依赖的方法很直接：**先各自除以自己的标准差，再算协方差**。

把偏差 $(X-\mu_X)$ 除以标准差 $\sigma_X$，就把「比均值高或低几毫秒」换算成了「比均值高或低**几个标准差**」，即无量纲的**标准化偏差**（z-score）。把两个标准化偏差相乘再取期望，就得到了**总体皮尔逊相关系数 $\rho$**（要求 $\sigma_X,\sigma_Y$ 有限且大于零）：

$$
\rho=\mathbb E\!\left[\frac{X-\mu_X}{\sigma_X}\cdot\frac{Y-\mu_Y}{\sigma_Y}\right]
=\frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}.
$$

代入前面算出的数值：

$$
\rho=\frac{1}{\sqrt{2}\cdot(3/\sqrt{2})}=\frac{1}{3}.
$$

### PCC 到底代表什么意思

得到 $\rho=1/3$ 之后，可以从三个角度理解它的含义：

1. **标准化尺度下的线性联动强度**。在总体分布中，当 $X$ 比均值多出 $1$ 个标准差时，$Y$ 在线性预测上平均相应变化 $\rho$ 个标准差（在这个例子里是 $1/3$ 个标准差）。对比数据本身：从 A 到 C，$X$ 从 $2$ 升到 $6$，$Y$ 也从 $6$ 升到 $8$，呈上升趋势；但中间高概率的 B（$X=4, Y=3$）把 $Y$ 往下拉了一段，使得三点无法排成一条直线，因此 $\rho=1/3$ 体现出**中等偏弱的正线性关联**。
2. **数据点贴合直线的程度，而非直线有多陡**。PCC 衡量的是散点**围绕一条直线聚集的紧密程度**以及倾斜方向（向上还是向下），而不是斜率本身的大小。无论线性关系是 $Y=0.01X+100$ 还是 $Y=100X-5$，只要所有点都严丝合缝地落在这条正斜率直线上，都有 $\rho=+1$。
3. **几何意义：中心化向量的夹角余弦**。如果把中心化后的偏差看成向量，协方差 $\operatorname{Cov}(X,Y)$ 对应两者的内积，而 $\sigma_X, \sigma_Y$ 对应各自的长度（范数）。内积除以长度之积，正是两个中心化波动方向之间的**夹角余弦 $\cos\theta$**：
   - **$\rho=1$**（$\theta=0^\circ$）：两组标准化偏差完全同步，散点全部落在同一条正斜率直线上；
   - **$\rho=-1$**（$\theta=180^\circ$）：两组标准化偏差完全反向，散点全部落在同一条负斜率直线上；
   - **$\rho=0$**（$\theta=90^\circ$）：两个中心化波动模式正交，数据整体上没有线性倾斜趋势。

由柯西–施瓦茨不等式可知 $|\operatorname{Cov}(X,Y)|\le\sigma_X\sigma_Y$，因此 **PCC 恒落在 $[-1, 1]$ 区间内**。

### 平移与单位缩放不变性

正因为 PCC 只看中心化后的标准化波动，它天然具备简单的变换性质：

- **平移不变**：给某一列加上常量（比如固定开销 $+10\,\mathrm{ms}$），样本值与均值同步平移，偏差保持原值，PCC 不变；
- **正缩放不变**：把一列乘以正数（比如把毫秒换成微秒），分子和分母会乘以同一个因子并互相约去，PCC 不变；
- **负缩放反向**：把一列乘以负数，分子变号而分母保持为正，PCC 符号翻转。

## 从总体公式到样本公式

现实测量中我们通常拿不到“所有输入及精确概率”，只有一组有限的成对观测 $(x_1,y_1),\dots,(x_n,y_n)$（$n\ge 2$）。此时用样本统计量来估计总体，得到**样本皮尔逊相关系数 $r$**。

用样本均值 $\bar{x}$ 和 $\bar{y}$ 代替总体均值：

$$
\bar{x}=\frac{1}{n}\sum_{i=1}^n x_i,\qquad
\bar{y}=\frac{1}{n}\sum_{i=1}^n y_i.
$$

做中心化得到每对样本的偏差 $d_{x,i}=x_i-\bar{x}$、$d_{y,i}=y_i-\bar{y}$，记下两列偏差的平方和与乘积和：

$$
S_{xx}=\sum_{i=1}^n d_{x,i}^2,\qquad
S_{yy}=\sum_{i=1}^n d_{y,i}^2,\qquad
S_{xy}=\sum_{i=1}^n d_{x,i}d_{y,i}.
$$

样本协方差和样本标准差通常采用 $n-1$ 作自由度分母（因为偏差和恒为零，知道前 $n-1$ 个偏差即可确定最后一个）：

$$
s_{xy}=\frac{S_{xy}}{n-1},\qquad
s_x=\sqrt{\frac{S_{xx}}{n-1}},\qquad
s_y=\sqrt{\frac{S_{yy}}{n-1}}.
$$

按照与总体相同的思路，用样本协方差除以两个样本标准差。两个标准差各提供一个 $1/\sqrt{n-1}$，恰好与协方差中的 $1/(n-1)$ 约掉，得到简洁的样本公式：

$$
\boxed{r=\frac{s_{xy}}{s_x s_y}=\frac{S_{xy}}{\sqrt{S_{xx}}\sqrt{S_{yy}}}}
$$

写成向量形式更加直观：把 $d_x=(d_{x,1},\dots,d_{x,n})$ 和 $d_y=(d_{y,1},\dots,d_{y,n})$ 看作 $n$ 维空间里的两个中心化向量，$S_{xy}$ 就是它们的内积 $d_x\cdot d_y$，$\sqrt{S_{xx}}$ 和 $\sqrt{S_{yy}}$ 分别是它们的欧氏长度 $\|d_x\|_2$ 和 $\|d_y\|_2$。因此 **$r$ 就是样本中心化向量的余弦相似度**，同样满足 $r\in[-1,1]$。

样本 $r$ 既是观测数据线性关联的摘要，也是总体 $\rho$ 的估计。例如对前文分布抽样 4 次，若恰好得到 A、B、B、C，样本中各输入的频率与总体概率一致，算得的 $r$ 也等于 $1/3$。若任意一列全为常数，其偏差平方和为零，分母为零，样本相关系数无定义。样本计算公式也可参考 [NIST Dataplot 的相关系数文档](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/correlat.htm)。

## 手算一组样本

用 $(1,2)$、$(2,4)$、$(3,3)$ 三对观测数据计算样本 $r$。两列均值分别为 $\bar{x}=2$ 和 $\bar{y}=3$。

| $x_i$ | $y_i$ | $d_{x,i}$ | $d_{y,i}$ | $d_{x,i}d_{y,i}$ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | -1 | -1 | 1 |
| 2 | 4 | 0 | 1 | 0 |
| 3 | 3 | 1 | 0 | 0 |

平方和分别为 $S_{xx}=2$ 和 $S_{yy}=2$，乘积和为 $S_{xy}=1$，因此：

$$
r=\frac{1}{\sqrt{2}\sqrt{2}}=0.5.
$$

从几何上看，中心化向量 $d_x=(-1,0,1)$ 与 $d_y=(-1,1,0)$ 的夹角余弦为 $0.5$，对应夹角 $60^\circ$：整体呈正线性关联（$x$ 增大时 $y$ 总体偏高），但中间点 $(2,4)$ 偏离了直线，使相关性停在 $0.5$。

## 解读时要看什么

- **只捕捉线性关系**。取 $x=(-2,-1,0,1,2)$，每一项都严格满足确定性关系 $y_i=x_i^2$。由于对称性，相反数对应的 $x$ 偏差符号相反而 $y$ 偏差相等，乘积成对抵消，最终得到 $r=0$。PCC 只能发现直线趋势，阅读结果时配合散点图才能看出曲线规律。
- **对离群点敏感**。偏差会直接进入乘积与平方和，少数远离主群的点就能明显拉动向量的方向，从而显著改变 $r$。
- **样本量过小会虚高**。只有两对样本且两列均有变化时，两点总能唯一确定一条斜率非零的直线，因此必然有 $|r|=1$。报告 $r$ 时应一并记录实际参与计算的配对数量 $n$。
- **相关不等同于因果**。PCC 只刻画两组观测值在样本中的共同变化模式，判断因果关系需要实验设计或其他领域依据。

## C++17 两遍计算

第一遍确认输入为有限值，并求两列均值。这里先减去每列的首项，再在平移后的坐标中求均值和偏差。若数据带有很大的共同偏移，累加的是相对首项的小差值。第二遍用中心化的偏差直接累加 $S_{xx}$、$S_{yy}$ 和 $S_{xy}$。

```cpp
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <optional>
#include <vector>

/**
 * @brief 计算两列配对样本的皮尔逊相关系数。
 *
 * @param[in] x 第一列观测值。
 * @param[in] y 第二列观测值，y[i] 与 x[i] 来自同一样本。
 * @return [-1, 1] 内的相关系数。输入无效、平方和为零或累加溢出时返回 std::nullopt。
 */
std::optional<double> pearson_correlation(
    const std::vector<double>& x,
    const std::vector<double>& y) {
    const std::size_t n = x.size();
    if (n < 2 || y.size() != n) {
        return std::nullopt;
    }

    const long double origin_x = x.front();
    const long double origin_y = y.front();
    long double sum_x = 0.0L;
    long double sum_y = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) {
            return std::nullopt;
        }
        sum_x += x[i] - origin_x;
        sum_y += y[i] - origin_y;
    }
    const long double sample_count = static_cast<long double>(n);
    const long double mean_shifted_x = sum_x / sample_count;
    const long double mean_shifted_y = sum_y / sample_count;

    long double sum_xx = 0.0L;
    long double sum_yy = 0.0L;
    long double sum_xy = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
        const long double dx = (x[i] - origin_x) - mean_shifted_x;
        const long double dy = (y[i] - origin_y) - mean_shifted_y;
        sum_xx += dx * dx;
        sum_yy += dy * dy;
        sum_xy += dx * dy;
    }

    if (sum_xx == 0.0L || sum_yy == 0.0L || !std::isfinite(sum_xx) ||
        !std::isfinite(sum_yy) || !std::isfinite(sum_xy)) {
        return std::nullopt;
    }

    const long double r = sum_xy / std::sqrt(sum_xx) / std::sqrt(sum_yy);
    return static_cast<double>(std::clamp(r, -1.0L, 1.0L));
}

int main() {
    constexpr double tolerance = 1e-12;
    const std::vector<double> x{1.0, 2.0, 3.0};

    const auto r = pearson_correlation(x, {2.0, 4.0, 3.0});
    assert(r && std::abs(*r - 0.5) < tolerance);

    const auto negative = pearson_correlation(x, {5.0, 3.0, 1.0});
    assert(negative && std::abs(*negative + 1.0) < tolerance);
    assert(!pearson_correlation(x, {7.0, 7.0, 7.0}));

    std::cout << "PCC = " << r.value() << '\n';
}
```

将代码保存为 `pcc.cpp`，编译后运行会输出 `PCC = 0.5`。

```shell
g++ -std=c++17 -O2 -Wall -Wextra pcc.cpp -o pcc
./pcc
```

- **复杂度**。两遍扫描的时间复杂度为 $O(n)$，额外空间复杂度为 $O(1)$。
- **返回值**。样本少于两对、长度不一致、含 `NaN` 或无穷大，以及任一列为常量时，函数返回 `std::nullopt`。累加值溢出时也返回空值。计算结果为零时，返回包含 `0.0` 的 `std::optional`。
- **数值精度**。展开式 $S_{xx}=\sum_i x_i^2-(\sum_i x_i)^2/n$ 在数据带有很大共同偏移时要用两个接近的大数相减，容易损失有效位。示例用 `long double` 保存偏差和累加值，其精度与指数范围取决于平台。依次除以两个平方根，可以避免先计算 $S_{xx}S_{yy}$ 时溢出。`std::clamp` 将舍入后略超出区间的结果限制在 $[-1,1]$。
