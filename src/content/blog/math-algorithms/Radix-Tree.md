---
title: 前缀树与 Radix Tree：从基础索引到前缀缓存调度
date: 2026-11-23
tags: [前缀树, Trie, Radix Tree, 缓存淘汰, 请求调度, DFS]
summary: 从字符序列的前缀复用出发，系统铺垫普通前缀树（Trie）与压缩前缀树（Radix Tree）的构建、拆边和三种查询语义，进而串联前缀闭合缓存淘汰与 DFS 请求调度，通过逐步演算展示如何压低重复计算。
---

# 前缀树与 Radix Tree：从基础索引到前缀缓存调度

假设你在维护一个按符号逐个推进的计算系统——它可能是语言模型推理中逐 token 生成键值缓存（KV Cache）的引擎，也可能是逐段解析 URL 路径的路由或编译流水线。每多读入一个符号，系统就基于刚才的状态做一步确定的推演：如果前面的计算结果还留在缓存里，新请求就能“站在巨人的肩膀上”直接续算，不必从头来过。

这里有一个很关键的约束：**系统只能复用“从头开始一致”的前缀，而不能复用半路才一致的后缀。** 比如处理完 `abcd` 后，如果 `abc` 的状态还在缓存里，紧接着来一个 `abce`，就可以直接接在 `abc` 后面只算最后一步 `e`；但如果是 `wbcd`，虽然它和 `abcd` 共享着 `bcd`，可第一步的父状态分别是 `w` 和 `a`，后面的三步依然得各自重算一遍。

更进一步，真实的缓存容量 $M$ 总是有限的。如果队列里同时排着 `abcd`、`wxyz`、`abce`、`wxyq` 四个请求，系统一板一眼地按到达顺序先算 `abcd`、再算 `wxyz`，很有可能在计算 `wxyz` 时就把 `abc` 挤出缓存——等第三位 `abce` 上场时，原本能直接白捡的三步已经荡然无存。

围绕这个场景，整套前缀复用机制其实在联手回答三个问题：

1. **怎么找（索引结构）**：如何在大量历史序列中，快速查出当前请求能接上的最长前缀？（Trie $\to$ Radix Tree）
2. **留什么（缓存淘汰）**：缓存空间满了以后，前缀之间的父子依赖怎样限制我们能删掉谁？（前缀闭合与叶子淘汰）
3. **先算谁（请求调度）**：当多个请求同时等待时，怎样的执行顺序能尽量保住公共前缀、让总计算量降到最低？（FCFS、最长命中优先与 DFS 调度）

```mermaid
flowchart TD
    A["核心问题：状态按前缀递推<br>如何最大化复用已算前缀？"] --> B["数学模型与成本记账<br>前缀关系、状态转移、代价 c(p) 与占用 b(p)"]
    B --> C["索引铺垫：普通前缀树 Trie<br>逐符号建树、插入查找与长链痛点"]
    C --> D["路径压缩：Radix Tree<br>合并单分支、拆边演示与三种查询语义"]
    D --> E["缓存淘汰：前缀闭合约束<br>引用保护、合格叶子集合与代价权衡"]
    E --> F["请求调度：重排改变命中率<br>FCFS vs 最长命中 vs DFS 逐步演算"]
```

---

## 问题建模与符号约定

在展开树结构之前，先把后面要用到的符号和记账方式统一起来。

设符号表为有限集合 $\Sigma$，空序列记作 $\varepsilon$，长度为 $m$ 的序列写作 $s = x_1 x_2 \cdots x_m \in \Sigma^m$，用 $|s| = m$ 表示序列长度（$|\varepsilon| = 0$）。对于两个序列 $p$ 和 $s$：

- 若存在后缀 $t \in \Sigma^*$ 使得 $s = pt$，称 $p$ 是 $s$ 的**前缀**，记作 $p \preceq s$；若 $t \ne \varepsilon$，称 $p$ 是**真前缀**，记作 $p \prec s$。
- 序列 $s$ 的全体前缀构成集合 $\operatorname{Pref}(s) = \{p \in \Sigma^* \mid p \preceq s\}$。
- 两个序列 $u, v$ 的**最长公共前缀（Longest Common Prefix）** 记作 $\operatorname{lcp}(u, v)$。例如 $\operatorname{lcp}(\text{abcd}, \text{abce}) = \text{abc}$。

从空状态 $S(\varepsilon) = S_0$ 出发，系统每读入一个符号 $x \in \Sigma$，就执行一次确定性状态转移：

$$
S(px) = F(S(p), x).
$$

因为函数 $F$ 是确定的，只要输入序列的前缀 $p$ 完全相同，中间状态 $S(p)$ 就完全一致，这也是状态能够被后续请求复用的前提。

| 符号 | 含义 |
| --- | --- |
| $p \preceq s$ | $p$ 是序列 $s$ 的前缀；$p \prec s$ 表示真前缀 |
| $\operatorname{lcp}(u, v)$ | 序列 $u$ 与 $v$ 的最长公共前缀 |
| $S(p)$ | 处理完前缀 $p$ 后的完整状态 |
| $c(p) > 0$ | 从**父前缀**到 $p$ 这一步增量计算的花费 |
| $b(p) > 0$ | 这一步状态增量在缓存中占据的空间 |
| $C(p), B(p)$ | 从根到 $p$ 的累计计算量与累计空间占用 |
| $M$ | 缓存的最大可用容量 |
| $h(q)$ | 请求 $q$ 在当前缓存中命中的最长前缀长度 |

为了把“算了多少”和“占了多少”算清楚，我们对任意非空前缀 $p$ 累加沿途每一步的成本与空间（并约定 $C(\varepsilon) = 0$、$B(\varepsilon) = 0$）：

$$
C(p) = \sum_{\varepsilon \prec u \preceq p} c(u), \qquad B(p) = \sum_{\varepsilon \prec u \preceq p} b(u).
$$

当一个请求 $q$ 在缓存中成功复用了前缀 $p \preceq q$ 时，它**节省的计算量**是 $C(p)$，**剩余需要现算的工作量**是 $C(q) - C(p)$。

在后续大部分演示中，我们先采用最简明的**单位成本模型**：空前缀 $\varepsilon$ 始终免费可用，其余每一步都满足 $c(p) = 1$、$b(p) = 1$。此时累计量退化为序列长度，即 $C(p) = B(p) = |p|$；命中长度为 $h = |p|$ 的前缀，就意味着节省 $h$ 步计算，只需补算 $|q| - h$ 步。等把原理跑通后，我们再把不等成本 $c(p) \ne b(p)$ 请回来看淘汰权衡。

---

## 基础铺垫：普通前缀树（Trie）

### 为什么哈希表和有序数组不够用

如果需求只是“判断一个完整的键是否出现过”，哈希表能以 $O(|q|)$ 的期望时间给出“在”或“不在”的精确回答。但放到前缀缓存场景里，哈希表就会显得很笨拙：假设缓存里存着 `abcd`，新来了查询 `abce`。哈希表只会告诉你 `abce` 没命中，并不会主动告诉你“其实前三位 `abc` 是对得上的”。想用哈希表找出最长前缀，只能把 `abce`、`abc`、`ab`、`a` 截断成好几份反复查表（或做二分），非常拖沓。

如果我们改用一棵按前缀逐层生长的树，把所有序列的公共开头折叠在一起，查找过程就会变成一次顺着字符自然向下走的漫步——这就是**前缀树（Trie，源于 retrieval）**。

### Trie 的结构定义

给定一组非空键集合 $\mathcal{K} \subset \Sigma^+$，一棵标准的普通前缀树 $T = (V, E)$ 由以下规则唯一确定：

- **节点即前缀**：根节点对应空前缀 $\varepsilon$；树中每个节点 $v \in V$ 都对应集合 $\mathcal{K}$ 中某个键的前缀，即

$$
V_{\text{Trie}} = \bigcup_{k \in \mathcal{K}} \operatorname{Pref}(k), \qquad |E_{\text{Trie}}| = |V_{\text{Trie}}| - 1.
$$

- **边即单步转移**：每条有向边 $(u, v) \in E$ 上恰好标有**一个符号** $x \in \Sigma$。若父节点 $u$ 代表前缀 $p$，则子节点 $v$ 就代表 $px$。
- **孩子映射与终点标记**：每个节点 $u$ 维护一张从首符号到子节点的映射 $\delta(u, x)$（常用哈希表或定长数组），并用布尔标志 $\operatorname{is\_key}(v)$ 记录“节点 $v$ 对应的前缀本身是不是一个完整插入过的键”。

### 逐步演示：向空 Trie 中依次插入 `abcd`、`abce`、`a`

让我们从一棵只有一个根节点的空树出发，看看每次插入是如何一步步长出分支的。

1. **插入 `abcd`**：根节点没有任何出边，于是按 `a`、`b`、`c`、`d` 的顺序连续新建 4 条边和 4 个节点，把终点标记 $\operatorname{is\_key}$ 贴在最末端的节点 `abcd` 上。中间的 `a`、`ab`、`abc` 只是路径上的过渡点，它们的 $\operatorname{is\_key}$ 为假。
2. **插入 `abce`**：从根出发先读 `a`、`b`、`c`，这三步都能直接沿已有边走到节点 `abc`。读到第 4 个符号 `e` 时，`abc` 只有一条标签为 `d` 的出边，没有 `e`。于是从 `abc` 新挂出一条标签为 `e` 的边，通向新节点 `abce` 并标记为键终点。
3. **插入 `a`**：从根沿边 `a` 走一步，落在了早就存在的节点 `a` 上。此时字符串已经用尽，不需要新建任何节点或边，只需把节点 `a` 的 $\operatorname{is\_key}$ 改成真即可。

```mermaid
flowchart LR
    R["根 ε"] -->|a| A["a（终点）"]
    A -->|b| AB["ab"]
    AB -->|c| ABC["abc"]
    ABC -->|d| ABCD["abcd（终点）"]
    ABC -->|e| ABCE["abce（终点）"]
```

这一步揭示了前缀树一个非常基本、但初学时容易忽略的性质：**一个节点可以同时既是键终点，又是其他更长键的祖先。** 图中节点 `a` 自己就是一个完整键，同时还要靠它的出边继续向下延伸出 `abcd` 和 `abce`。

### 普通 Trie 的痛点：长链上的空间与指针浪费

普通 Trie 的逻辑极其简单，但在工程上有一个明显的短板：**只要键很长且彼此分化较晚，树里就会充斥大量“既不是终点、也没有分叉”的独苗节点。**

想象一下，如果系统只插入一条长度为 $1000$ 的全新提示词 $x_1 x_2 \cdots x_{1000}$，普通 Trie 会老老实实创建 $1000$ 个节点和 $1000$ 张子节点映射表，其中前 $999$ 个节点全都是出度 $\deg^+(v) = 1$ 且 $\operatorname{is\_key}(v) = \text{false}$ 的过路站点。每次顺着它往下查找，都要做 $1000$ 次指针跳转和哈希表查表，对内存占用和 CPU 缓存局部性都很不友好。

有没有办法保留前缀树的查找逻辑，却把这些毫无信息的“独木桥”直接压平？答案正是下面要登场的压缩前缀树。

---

## 路径压缩：压缩前缀树（Radix Tree）

### 从 Trie 到 Radix Tree 的压缩规则

观察上面普通 Trie 的图示，节点 `ab` 既不是终点，又只有一个孩子 `abc`。在从根往下走的过程中，一旦踏上这条路径，在抵达 `abc` 之前根本没有任何岔路可走、也不可能停下来命中任何键。

**压缩前缀树（Compressed Trie，工程中常称基数树 Radix Tree）** 的做法十分干脆：**把所有“非终点且出度为 $1$”的中间节点统统删掉，把连续的单行道合并成一条边，用整个子串作为边标签。**

换句话说，一棵 Radix Tree 中只保留三类有明确结构意义的节点：

1. 根节点 $\varepsilon$；
2. 发生分支的节点，即出度 $\deg^+(v) \ge 2$；
3. 某个完整键的终点，即 $\operatorname{is\_key}(v) = \text{true}$（在缓存树中，也可以是元数据或引用状态发生变化的位置）。

由于合并前后的总字符路径没有少，两条结构性质很容易从直观上看出来：

- **显式节点数只取决于键的个数，而不再取决于键有多长**：设有 $|\mathcal{K}|$ 个互不相同的非空键。即使每条键都长 $10^5$ 个字符，叶子最多只有 $|\mathcal{K}|$ 个；而在任何树里，最多 $|\mathcal{K}|$ 个叶子顶多只能制造出 $|\mathcal{K}| - 1$ 次二分叉，再算上可能存在的根和内部键终点，显式节点总数始终满足 $|V_{\text{Radix}}| \le 2|\mathcal{K}|$。
- **边标签总长度守恒**：虽然边变少了，但每条压缩边替我们背上了原来的单字符标签，因此所有边标签的长度之和依然等于普通 Trie 的边数：

$$
\sum_{e \in E_{\text{Radix}}} |\ell(e)| = |E_{\text{Trie}}|.
$$

这样一来，前面那条 $1000$ 个字符的独条提示词，在 Radix Tree 里只需要 **2 个节点、1 条边**就能存下。

### 逐步演示：Radix Tree 中的插入与拆边

路径压缩省下了大量节点，代价是插入新键时，我们可能会在某条长边的**半腰**遇到分歧或用尽字符，这时就需要把旧边“一分为二”。下面按顺序插入 `abcd`、`abce`、`a`、`abc`，完整走一遍插入的四种典型情形。

1. **情形一：直接挂上新边（插入 `abcd`）**
   初始树只有根 $\varepsilon$，查不到以 `a` 开头的出边，直接在根下挂一条标签为 `abcd` 的边，连到终点节点 `abcd`。
2. **情形二：在边中途失配并拆边（插入 `abce`）**
   从根出发，按首符号 `a` 找到边 `abcd`。逐个比对字符，发现两者的最长公共前缀是 $\operatorname{lcp}(\text{abcd}, \text{abce}) = \text{abc}$（匹配长度 $k = 3 < 4$）。
   注意，根下绝不允许同时挂两条都以 `a` 开头的边（否则读到 `a` 时就不知道该走哪条了）。因此必须在第 $3$ 个符号后把旧边拆开：
   - 保留公共前缀 `abc` 作为上段边，连向新建的分支节点 `abc`；
   - 旧边剩下的后缀 `d` 接回原来的终点 `abcd`；
   - 新键剩下的后缀 `e` 从 `abc` 引出新边，连向新终点 `abce`。
3. **情形三：新键在边中途用尽并拆边（插入 `a`）**
   从根沿首符号 `a` 进入边 `abc`，比对得到 $\operatorname{lcp}(\text{abc}, \text{a}) = \text{a}$（长度 $k = 1 < 3$），因为新键已经用尽而停在半腰。同样把边 `abc` 拆成 `a` 和 `bc` 两段，在中间生成新节点 `a`，并把它的 $\operatorname{is\_key}$ 设为真。
4. **情形四：恰好落在已有节点上（插入 `abc`）**
   从根依次完整走过 `a` 和 `bc`，正好停在已有的分支节点 `abc` 上。不拆边也不建新节点，直接给 `abc` 补上终点标记即可。

```mermaid
flowchart LR
    subgraph S1["1. 插入 abcd"]
        direction TB
        R0["根 ε"] -->|abcd| D0["abcd（终点）"]
    end
    subgraph S2["2. 插入 abce（按 LCP 拆边）"]
        direction TB
        R1["根 ε"] -->|abc| P1["abc"]
        P1 -->|d| D1["abcd（终点）"]
        P1 -->|e| E1["abce（终点）"]
    end
    subgraph S3["3. 插入 a（前缀用尽拆边）"]
        direction TB
        R2["根 ε"] -->|a| A2["a（终点）"]
        A2 -->|bc| P2["abc"]
        P2 -->|d| D2["abcd（终点）"]
        P2 -->|e| E2["abce（终点）"]
    end
```

实现上，如果每条边的标签不是独立拷贝字符串，而是直接存成某条原序列里的偏移切片 $(\text{seq\_id}, l, r)$，那么拆边时只需改写几个起止下标和指针，连复制旧标签的成本都能省去。相对地，未来做删除或淘汰时，如果一个非终点内部节点 $v$ 失去了一个孩子后只剩唯一一条出边，也可以把它的入边 $\ell_{\text{in}}$ 与出边 $\ell_{\text{out}}$ 重新拼回 $\ell_{\text{in}}\ell_{\text{out}}$，让树保持最紧凑的压缩状态。

### 一棵树同时回答三种查询

现在树里已经存有 `a`、`abc`、`abcd`、`abce` 四个键（或者先按只有 `a`、`abcd`、`abce` 来看）。当外界拿一个序列来询问这棵树时，根据业务目的不同，往往会问出三种截然不同的问题。

假设树中已插入 `a`、`abcd`、`abce`（对应上面图 3），我们分别拿 `abcd`、`abx`、`ab`、`w` 来查询：

- **精确查找（Exact Match）**：要求查询串完全消耗完，且最终恰好停在一个标记了 $\operatorname{is\_key} = \text{true}$ 的节点上。`abcd` 成功，`abx`、`ab`、`w` 全部失败。
- **最长已存键前缀（Longest Key Prefix）**：沿途可以经过普通分支节点，但只记录最近一次踩中的键终点。查询 `abx` 时，先踩中 `a`（是终点），再进入边 `bc`，读完 `b` 后遇到 `x` 与 `c` 失配；因为沿途最后经过的终点是 `a`，所以返回 `a`。同理，`ab` 在 `bc` 半路用尽，返回的也是 `a`。
- **最长可复用状态前缀（Longest Reusable Prefix）**：在前缀缓存系统里，我们真正关心的是“沿途**实际留有可恢复状态**的最深位置”。这里取决于状态保存的粒度：
  - **细粒度（按每步/每块保存状态）**：哪怕压缩边把 `b` 和 `c` 折叠在一起，只要这条边上挂着对应每一步的状态列表（比如每个 token 块的索引槽位），查询 `abx` 就能复用到 `ab`（$h = 2$），接下来只算 `x`；
  - **粗粒度（仅在显式节点保存状态）**：没有显式节点的边中途无法恢复状态，此时 `abx` 只能退回到显式节点 `a`（$h = 1$）。

| 查询序列 | 精确查找 | 最长已存键前缀 | 最长可复用前缀（细粒度） | 最长可复用前缀（仅节点存状态） |
| --- | --- | --- | --- | --- |
| `abcd` | 命中 `abcd` | `abcd` | `abcd`（$h=4$） | `abcd`（$h=4$） |
| `abx` | 失败 | `a` | `ab`（$h=2$） | `a`（$h=1$） |
| `ab` | 失败 | `a` | `ab`（$h=2$） | `a`（$h=1$） |
| `w` | 失败 | $\varepsilon$（若根非键则无） | $\varepsilon$（$h=0$） | $\varepsilon$（$h=0$） |

下面这段统一的前缀匹配流程同时追踪已匹配长度 `i` 和最近经过的键终点 `last_key`，一次遍历就能服务上述三种查询：

```text
match(query):
    node, i = root, 0
    last_key = root if root.is_key else null
    while i < len(query):
        edge = node.children.get(query[i])
        if edge is null:
            break
        k = lcp_len(edge.label, query, i)   # 从 query[i] 起逐符号比对 edge.label
        i += k
        if k < len(edge.label):             # 失配或 query 用尽，停在边中途
            break
        node = edge.child
        if node.is_key:
            last_key = node
    return i, last_key
```

来算一下这趟查询的开销。设查询长度为 $m = |\text{query}|$，过程中完整跨过了 $d$ 条压缩边（最后可能还试探了 1 条半途而废的边）：

- 在显式节点处按首符号 `query[i]` 查哈希表选边，每次期望耗时 $O(1)$，总共访问 $d+1$ 个节点；
- 进入边内做 `lcp_len` 时仍要逐符号比对，但下标 `i` 只向前走不回头，一旦失配立刻 `break`，所以所有边合计最多比较 $m$ 个符号；
- 因为每条边至少有 $1$ 个字符，必有 $d \le m$。

所以整次查询的期望时间复杂度是 $O(m + 1)$。注意，路径压缩并不能让最坏情况突破必须读完查询本身的 $\Omega(m)$ 界限，它真正省掉的是中间节点的内存分配、哈希查找以及指针跳转的开销。

---

## 缓存满了，哪些状态可以淘汰

搞定了“怎么找”之后，我们进入第二个问题：缓存容量 $M$ 有限，新请求不断计算新状态并试图写入缓存，老状态必须腾出地方——**到底哪些节点可以被安全地删掉？**

### 普通缓存依靠哪些访问信息

在加上“前缀依赖”这副手铐之前，我们先快速回顾一下扁平键值缓存（每个对象彼此独立）的三种经典淘汰策略。

它们背后的共同假设是**时间局部性（Temporal Locality）**：刚刚用过的对象，在不久的将来往往还会再用。如果在一段窗口期内反复出现的对象集合（称为**工作集**）能整个塞进缓存，装入一次之后就能连连命中。三种经典策略对“历史访问信息”的取舍各不相同：

- **先进先出（FIFO）**：只记住“谁最早进缓存”，像排队一样最早入队的先走。哪怕某个老对象刚刚又被高频命中了一次，它的队列位置也不会往前挪。
- **最近最少使用（LRU）**：记住每个对象“最后一次被访问的时间”，淘汰最久没被碰过的那个。每次命中都会把对象刷新到队尾（最新端）。
- **最不经常使用（LFU）**：累计每个对象的访问次数，计数最小的先走。工程上通常要约定统计周期和平局规则（比如只算本次驻留期间的次数、同频时按 LRU 决胜），否则早期积累了超高计数的“过气热点”会霸占缓存很久。

来看一个容量 $M = 2$、依次访问 `A B A C A` 的小例子。第 3 步访问 `A` 时虽然两边都命中了，但这一步在两种策略里埋下了完全不同的伏笔：

| 访问对象 | FIFO 缓存内容（左旧右新） | FIFO 结果 | LRU 缓存内容（左旧右新） | LRU 结果 |
| --- | --- | --- | --- | --- |
| `A` | `[A]` | 落空 | `[A]` | 落空 |
| `B` | `[A, B]` | 落空 | `[A, B]` | 落空 |
| `A` | `[A, B]`（`A` 仍在队首） | 命中 | `[B, A]`（`A` 移至最新） | 命中 |
| `C` | `[B, C]`（淘汰最先入队的 `A`） | 落空 | `[A, C]`（淘汰最久未用的 `B`） | 落空 |
| `A` | `[C, A]` | **落空** | `[C, A]` | **命中** |

不过 LRU 也不是万能的。如果把访问序列换成 `A B C A B C`，工作集大小是 $3$ 而容量只有 $2$，那么每次对象再次出现之前，中间都恰好隔了另外两个不同对象——同一个 LRU 会连续 **6 次全部落空**（缓存颠簸）。

### 前缀依赖怎样限定候选叶子

现在回到我们的前缀树缓存。如果把普通 LRU 直接套在树节点上会发生什么？假如节点 `a` 很久没被单独当终点访问了（最近一直在用 `abcd`），普通 LRU 可能会一刀把 `a` 砍掉——可一旦删了 `a`，整棵 `a -> ab -> abc -> abcd` 的状态链条瞬间就断了！

因此，树缓存必须严守两条铁律：

1. **前缀闭合不变式（Prefix-Closed Invariant）**：只要状态 $v$ 还留在缓存 $\mathcal{C}$ 中，它的父状态也必须在缓存里：

$$
v \in \mathcal{C} \setminus \{\varepsilon\} \implies \operatorname{parent}(v) \in \mathcal{C}.
$$

2. **活跃路径引用保护**：正在执行中的请求，会给从根到当前位置的整条路径上的所有节点加锁，使它们的引用计数 $\operatorname{ref}(v)$ 加 $1$，直到请求结束才逐一释放。如果多个并发请求共用同一段祖先路径，这段祖先的 $\operatorname{ref}(v)$ 就是它们引用次数之和。

这两条规则立刻把“谁有资格被淘汰”框死在一个非常清晰的集合里——**引用计数为 $0$ 的非根叶子节点**：

$$
\mathcal{L}_{\text{free}} = \{ v \in \mathcal{C} \setminus \{\varepsilon\} \mid \operatorname{children}(v) = \emptyset,\; \operatorname{ref}(v) = 0 \}.
$$

只有从这个集合里挑节点下手，才既不会打断正在运行的请求，也不会在树中间撕出空洞。而在候选集合 $\mathcal{L}_{\text{free}}$ 内部该按什么先后顺序淘汰，则可以套用熟悉的策略——例如 **Tree-LRU**：以最后访问时间 `last_used` 为键，在 $\mathcal{L}_{\text{free}}$ 上维护一个最小堆。

### 逐步演示：级联释放与叶子淘汰

假设缓存中存有 `a`、`ab`、`abc`、`abcd`、`abce` 五个状态，此时一个正在执行的请求持有了 `abcd` 的整条路径（于是 `a`、`ab`、`abc`、`abcd` 的引用计数都为 $1$，只有 `abce` 为 $0$）：

1. **当下谁能删**：`a`、`ab`、`abc` 既有孩子又有引用，绝对不能动；`abcd` 虽然是叶子，但正在被请求占用（$\operatorname{ref} = 1$）；于是 $\mathcal{L}_{\text{free}} = \{\text{abce}\}$。如果此刻空间不够，只能淘汰 `abce`。
2. **删完之后呢**：删掉 `abce` 后，它的父节点 `abc` 依然带着孩子 `abcd`，且 $\operatorname{ref}(\text{abc}) = 1$，所以 `abc` 不会进入候选堆。
3. **请求结束，级联解锁**：等请求释放路径引用，节点 `abcd` 既没有孩子、$\operatorname{ref}$ 也归零，于是 `abcd` 跨入 $\mathcal{L}_{\text{free}}$。假如后续需要腾空间而把 `abcd` 也删掉，它的父节点 `abc` 瞬间变成既无孩子又无引用的孤零零节点，就会紧跟着被塞进候选堆 $\mathcal{L}_{\text{free}}$——这正是前缀树的**由叶向根级联回收**。

在压缩树（Radix Tree）上，逐个单位释放叶子状态相当于把最末端的叶边从右往左一格格缩短；直到整条叶边缩成空串时，才彻底摘掉这条边，并检查父节点是否需要向上合并或加入候选堆。下面给出标准 Trie 口径下简洁的 `reserve` 分配逻辑：

```text
reserve(need):
    while free_space < need:
        if candidates.empty():
            return 空间不足                  # 所有驻留状态都在被活跃路径引用
        leaf = candidates.pop_min()         # 从 L_free 取出最久未访问的叶子
        parent = leaf.parent
        detach_and_free(leaf)               # 摘下叶子，free_space += b(leaf)
        if parent != root and parent.refs == 0 and parent.children.empty():
            candidates.insert(parent, parent.last_used)
    return 可以分配
```

### 占用和重算成本不等时怎样记账

前面的单位成本模型假设所有步骤都占 $1$ 格、重算花 $1$ 个单位。但现实系统里，不同步骤的“占地大小”和“重算代价”常常并不成比例。回到一般的符号模型，设节点 $v$ 的增量计算成本为 $c(v)$、空间占用为 $b(v)$：

- **释放空间**：删掉节点集合 $D$ 腾出的总空间为 $\sum_{v \in D} b(v)$；
- **重算代价**：如果节点 $v$ 未来还会被重新用到一次，删掉它带来的单次补算损失就是 $c(v)$。

假设 `abc` 确定保留，下面挂着两个空闲叶子 `abcd` 和 `abce`，未来各自还会被用到一次，它们的参数截然不同：

| 候选叶子 | 空间占用 $b(v)$ | 重算代价 $c(v)$ | 性价比（重算代价 / 释放空间） |
| --- | ---: | ---: | ---: |
| `abcd` | $4$ | $1$ | $1 / 4 = 0.25$ |
| `abce` | $1$ | $8$ | $8 / 1 = 8.00$ |

如果此刻正好缺 $1$ 格空间，删掉哪一个都足够分配成功，且未来也都是少命中一次叶子。但一算账差距就出来了：

- 淘汰 `abcd`：一次释放 $4$ 格空间，未来重算只需花 $1$ 个计算单位；
- 淘汰 `abce`：只释放了可怜的 $1$ 格空间，未来却要付出 $8$ 倍的代价去重算。

因此在一般成本下，按单位空间的重算惩罚 $c(v) / b(v)$（或结合预测访问频次的期望代价）来给候选叶子排序，往往比单纯看访问时间更划算。

---

## 请求调度怎样改变缓存命中

现在把前面所有部件拼在一起，来看最令人拍案叫绝的一环：**即使索引结构完全一样、淘汰策略完全一样，仅仅调整等待队列中请求的执行顺序，缓存命中率也会天差地别。**

### 三种排队选择思路

当系统串行（或分批）从等待队列 $\mathcal{Q}$ 中挑选下一个要执行的请求时，手里通常有三种不同的决策信息：

1. **先来先服务（FCFS）**：完全不管前缀关系，谁先到就先做谁。实现零开销，但在多分支请求交错到达时最容易发生“互相把对方的公共祖先踢出缓存”的踩踏。
2. **在线最长前缀匹配优先（Longest-Prefix-Match First，简称 LPM）**：每轮开始前，拿着所有等待请求去查当前驻留的缓存树，算出各自的命中长度 $h(q)$（一般成本下为可复用计算量 $C(p_q)$），优先挑 $h(q)$ 最大的执行（平局按到达先后）。这是一种纯粹看“当下缓存里有什么”的在线贪心启发式。
   - 顺便区分一个细节：**命中最多**（最大化 $h(q)$）和**剩余工作最少**（最小化 $|q| - h(q)$）并不总是一回事。比如缓存里只有 `a` 和 `ab` 时，等待队列里有 `abcd` 和 `ax`：`abcd` 命中 $2$ 步、还剩 $2$ 步；`ax` 只命中 $1$ 步、但只剩 $1$ 步就做完。按最长命中会先选 `abcd`，按最少剩余工作（类似短作业优先）则会先选 `ax`。
3. **基于请求树的深度优先遍历（DFS Scheduling）**：如果一批等待请求 $\mathcal{Q}$ 已经放在队列里了，即使此刻缓存还是空的，我们也可以先把 $\mathcal{Q}$ 里的所有待办请求插进另一棵“待办请求 Radix Tree”，然后按**深度优先遍历（DFS）** 的顺序去出队执行——一旦走进某个公共前缀子树，就把里面所有共享这段前缀的请求一口气全部做完，才回溯去碰兄弟分支。

### 四个请求的逐步演算

为了直观感受不同调度顺序在缓存里掀起的波澜，我们用一组完整手算把过程摊开在桌面上。

**实验设定**：

- 等待队列中有四个请求，到达顺序依次为：`abcd`、`wxyz`、`abce`、`wxyq`。
- 回到单位成本模型（每步 $c = 1, b = 1$），**缓存总容量 $M = 4$ 格**，初始缓存为空（只有免费根 $\varepsilon$）。
- 每次只运行一个请求。执行请求 $q$ 的规则严格按前面设计：
  1. **加锁**：在缓存树中查出最长命中前缀 $p$，为路径 $p$ 上的所有节点加引用保护；
  2. **逐字推进**：每计算一个新符号前，若已用空间达到上限 $4$，调用 `reserve(1)` 从 $\mathcal{L}_{\text{free}}$ 中淘汰最久未访问的叶子腾出 $1$ 格，随后写入新状态并加入受保护路径；
  3. **解锁**：请求完成后释放整条路径的引用，状态继续留在缓存里直到被别人挤掉。

| 执行顺序 | 请求 | 命中前缀 $p$ ($h$) | 依次淘汰的状态 | 执行完后缓存中的驻留状态 | 新增计算量 |
| --- | --- | --- | --- | --- | ---: |
| FCFS 第 1 个 | `abcd` | `ε` ($0$) | 无 | `{a, ab, abc, abcd}` | 4 |
| FCFS 第 2 个 | `wxyz` | `ε` ($0$) | `abcd → abc → ab → a` | `{w, wx, wxy, wxyz}` | 4 |
| FCFS 第 3 个 | `abce` | `ε` ($0$) | `wxyz → wxy → wx → w` | `{a, ab, abc, abce}` | 4 |
| FCFS 第 4 个 | `wxyq` | `ε` ($0$) | `abce → abc → ab → a` | `{w, wx, wxy, wxyq}` | 4 |
| DFS 第 1 个 | `abcd` | `ε` ($0$) | 无 | `{a, ab, abc, abcd}` | 4 |
| DFS 第 2 个 | `abce` | `abc` ($3$) | `abcd` | `{a, ab, abc, abce}` | 1 |
| DFS 第 3 个 | `wxyz` | `ε` ($0$) | `abce → abc → ab → a` | `{w, wx, wxy, wxyz}` | 4 |
| DFS 第 4 个 | `wxyq` | `wxy` ($3$) | `wxyz` | `{w, wx, wxy, wxyq}` | 1 |

仔细对比两组的第 2 步和第 3 步，就能明白差距到底出在哪里：

- **FCFS 的踩踏**：`abcd` 刚把 $4$ 格缓存塞满，第 2 个硬插进来的 `wxyz` 需要 $4$ 格新空间，于是依次把刚算热的 `abcd`、`abc`、`ab`、`a` 全部清空。等到第 3 个 `abce` 上场时，它本来有 3 个符号和 `abcd` 一模一样，却连一个 `a` 都找不到了。最终每个请求各算 $4$ 步，总计 $16$ 步，**复用率为 $0\%$**。
- **DFS 的顺水推舟**：第 2 步提前把 `abce` 调上来，它一进门就命中并**锁住**了 `a -> ab -> abc` 整条共享路径；写第 4 个字符 `e` 缺 $1$ 格空间时，候选池里只有孤立的旧叶子 `abcd`，于是轻巧地删掉 `abcd`、只算 $1$ 步就大功告成。
- 等到第 3 步换去执行毫无共同点的 `wxyz` 时，虽然前面那条分支被级联淘汰了个精光（算 `w` 删 `abce`，算 `wx` 删 `abc`，算 `wxy` 删 `ab`，算 `wxyz` 删 `a`），但这批前缀本来就再也没人用了！紧接着第 4 步 `wxyq` 顺手复用 `wxy`，又是 $1$ 步收工。

算一笔总账：四个请求一共包含 $4 \times 4 = 16$ 个输入符号。按符号命中率 $\operatorname{HitRate} = \frac{\sum h(q_i)}{\sum |q_i|}$ 计算：

- **FCFS**：总计算量为 $4 + 4 + 4 + 4 = 16$，符号命中率 $\operatorname{HitRate}_{\text{FCFS}} = \frac{0}{16} = 0\%$；
- **DFS**：总计算量为 $4 + 1 + 4 + 1 = 10$，符号命中率 $\operatorname{HitRate}_{\text{DFS}} = \frac{6}{16} = 37.5\%$。

如果按“至少复用了一个符号的请求占比”来算，请求命中率也从 $0/4$ 提升到了 $2/4$。有趣的是，在这个例子里**在线 LPM 启发式**也会排出和 DFS 完全一样的序列：第 1 轮四个请求在冷缓存里都命中 $0$，按到达先后选 `abcd`；第 2 轮只有 `abce` 能命中 $3$ 个符号，自然抢到 `wxyz` 前面去了。

### 离线 DFS 为什么能把计算量压到下界

上面的 $10$ 步是巧合，还是已经达到了理论极限？我们来做个非常直观的核对。

把队列里的全部请求 $\mathcal{Q}$ 展开成一棵普通的单符号前缀树 $T(\mathcal{Q})$。从空缓存出发，树里的**每一个非根节点**（或者等价地，每一条单符号边 $e \in E(T(\mathcal{Q}))$）都对应至少一个请求必须经过的独一无二的前缀。不管你用什么神仙顺序去跑，每个不同的前缀首次被算出来时，总得实打实计算至少一次。因此，**任意合法调度方案的总计算量都绝不可能低于**：

$$
W_{\min}(\mathcal{Q}) = \sum_{v \in V(T(\mathcal{Q})) \setminus \{\varepsilon\}} c(v).
$$

在单位成本模型下，这个下界就是 $T(\mathcal{Q})$ 的边数 $|E(T(\mathcal{Q}))|$（在对应的 Radix Tree 上，就是所有边标签长度之和）。在我们的例子里，`abc` 支路（$3+1+1=5$）加上 `wxy` 支路（$3+1+1=5$）一共恰好有 $10$ 条单符号边——DFS 的 $10$ 步已经一分不差地撞上了下界。

那离线 DFS 凭什么总能追平这个下界？其实不需要复杂的数学证明，只要想象一个指针在树上走迷宫就够了：

- **容量前提**：只要缓存装得下任意一条最长的单个请求路径（在单位成本模型下即 $M \ge \max_{q \in \mathcal{Q}} |q|$）：

$$
M \ge \max_{q \in \mathcal{Q}} B(q),
$$

缓存就绝不会因为“连当前正在跑的这一条路都放不下”而被迫溢出。
- **子树内的路径护航**：当 DFS 走进一个分叉口并向某个分支深入时，分支里面的所有待办请求都会在离开这棵子树之前连续执行完。整个期间，从根到分叉口的公共路径要么正被当前请求锁住，要么刚被访问过、在时间顺序上比早就走完的旧兄弟分支更加“新鲜”，因此根本轮不到它被淘汰。
- **回溯时只丢弃用完的尾巴**：等这一支最后一个请求跑完、退回分叉口时，刚才那支独占的后缀里面已经没有待办请求了，后续再切换去别的分支时，这些旧叶子会被安安静静地从外往内收回，腾出空间给新分支，而分叉口依然好端端地留在原地等着兄弟请求。于是，整棵树上的每一条边自始至终只被向下计算过**恰好一次**。

反过来，如果某个单条请求本身需要的累计空间就超过了容量 $M$，连一条活动路径都装不下，那么哪怕单独跑它一个请求也会在半途遇到“无叶子可删”的死局（此时就只能把部分冷状态换出到外部存储，并额外计入换出与取回的开销）。

### 在线到达、饥饿与有限窗口重排

离线分析很美，但真实系统里的请求往往是**流式在线到达**的，这里会冒出两个新麻烦：

1. **信息滞后**：假如 `abce` 是在 `wxyz` 跑完之后才姗姗来迟，调度器之前根本不知道有它，等它到场时 `abc` 早被淘汰了；而如果为了等潜在的兄弟请求而故意把已经到场的 `wxyz` 按住不跑，又会白白拉高排队等待时间。
2. **饥饿（Starvation）**：如果热门前缀 `abc*` 的新请求源源不断地涌来，纯粹按 LPM（谁命中最长先跑谁）调度，处于冷门分支的 `wxyz` 就会一次又一次被新来的热门请求插队，永远轮不到自己。

工程上常用的折中方案是**有限窗口重排（Bounded Reordering Window）**：设置一个固定的窗口大小 $W$（比如 $W = 4$）。每轮从队首直接捞出当前已经到达的最多 $W$ 个请求（不需要凑满 $W$ 个才发车），只在这个小批次内部用请求树做 DFS 执行；只有等这一批全部跑完，才去队列里捞下一批。

这样一来，像开篇例子里同一批到达的 `abce` 就能顺利越过 `wxyz` 实现复用，而后来才挤进来的新热门请求最多只能排进下一批——任何请求被后来者插队的次数被严格限制在至多 $W - 1$ 次以内，既拿到了可观的前缀共享收益，又守住了公平性与尾延迟的底线。

---

## 全局视角与手算练习

### 索引、淘汰与顺序怎样拧成一股绳

回顾整套链条，三个组件其实是严丝合缝咬合在一起的：

- **索引（Radix Tree）** 决定了给定一个新请求时，系统能不能以 $O(m)$ 的低成本、精准定位到当前可复用的前缀；
- **淘汰（Prefix-Closed Tree-LRU）** 决定了在容量 $M$ 吃紧时，如何在不破坏父子依赖的前提下，优先清理掉已经失去利用价值的旧叶子；
- **调度（LPM / DFS / 有限窗口）** 则主动引导下一个请求的落点，让那些本来会互相踩踏的分支错峰执行，把公共前缀的复用窗口拉到最长。

当然，优化总有代价。在上面的 4 请求演算里，把 `abce` 提前虽然省掉了 $6$ 步总计算量，但如果调度器本身挑选和建树的时间超过了省下这 $6$ 步的时间，整批吞吐反而会倒退；此外，即便是免费重排，`wxyz` 在 FCFS 下第 $8$ 步就能跑完，在 DFS 下却要拖到第 $9$ 步才完成——端到端延迟包含“排队等待 + 实际执行”，如何平衡吞吐率、平均延迟与冷门请求的尾延迟，正是实际调度器调参的核心所在。

### 动手验算：当短请求遇上不等权重

光看还不够，建议亲手算一遍下面这个小变体，能帮你把“引用解锁”“部分残余路径”和“加权成本”彻底捏熟：

> **练习题**：把前面四个请求中的第三个从 `abce` 缩短成 `ab`，到达顺序变为 **`abcd`、`wxyz`、`ab`、`wxyq`**。依然沿用容量 $M = 4$ 格以及前文的加锁与淘汰规则。
>
> 1. 分别按 **FCFS**（`abcd` $\to$ `wxyz` $\to$ `ab` $\to$ `wxyq`）和 **分组 DFS**（`abcd` $\to$ `ab` $\to$ `wxyz` $\to$ `wxyq`）两种顺序，写出每一步命中的前缀 $p$ 和依次淘汰的叶子；
> 2. 重点观察：**FCFS 处理完只有 2 个字符的 `ab` 之后，原本的 `wxyz` 路径还剩哪一段留在缓存里？它对第 4 个请求 `wxyq` 产生了什么影响？**
> 3. 再试着打破单位成本假设：如果把从 `wx` 算到 `wxy` 这一步的计算成本从 $1$ 提高到 $c(\text{wxy}) = 4$（其余各步仍为 $1$，空间占用仍为每步 $1$），两种顺序的总计算代价各自变成多少？

**参考验算值**（算完再核对）：

- 单位成本下，两种顺序的总计算步数分别为 **$12$ 步** 和 **$9$ 步**；
- 调高 `wxy` 的计算成本后，总计算代价分别为 **$18$** 和 **$12$**。

## C++17 模拟示例

程序用单字节字符作为符号，每计算一步花 1 个单位，每份中间状态占 1 格。它用一条简单的整数递推代替实际业务计算，命中时从缓存中的中间值接着算。时间戳只用来比较访问先后。

- **压缩索引**。每个节点保存入边标签 `mLabel`。缓存树还在边上逐符号保存状态，所以探查停在边中间时也能返回可复用的状态。等待请求树复用同一套插入逻辑，终点的请求计数保留同键的重复请求。
- **路径保护和淘汰**。串行执行时，用当前请求已命中的前缀表示受保护路径。为缺失的后缀预留空间时，每次找出一个未受保护的叶端状态，按 LRU（最近最少使用）选最旧的一个。示例每次扫描树找候选，方便观察资格怎样随删边变化。
- **请求调度**。FCFS 取队首，LPM 每轮重新查驻留的缓存树，DFS 在开跑前遍历等待请求树。三个策略各自从空缓存开始。DFS 按子边首次出现的顺序遍历，因此示例中的 `wxyz` 排在 `wxyq` 前面。

```cpp
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/**
 * @brief 执行一步可复用的确定性计算。
 * @param previous 父前缀的状态，空前缀的初值为 0。
 * @param symbol 新读入的单字节符号。
 * @return 新前缀的状态，按无符号整数规则处理溢出。
 */
std::uint64_t next_state(std::uint64_t previous, char symbol) {
    return previous * 131 + static_cast<unsigned char>(symbol) + 1;
}

/**
 * @brief 压缩前缀树。根的入边始终为空，其他节点的入边至少有一个符号。
 *
 * 树可以索引等待请求，也可以保存缓存状态。等待请求树只记录标签和键终点，
 * 缓存树的每条边则额外保存与标签逐字符对齐的状态列表。
 */
class RadixTree {
public:
    /** @brief 选择节点只索引键，还是同时保存每一步的状态。 */
    enum class Mode { KeysOnly, Cache };

    /**
     * @brief 创建空树。
     * @param mode 指定整棵树使用的存储模式。
     */
    explicit RadixTree(Mode mode = Mode::KeysOnly) : mMode(mode) {}

    RadixTree(const RadixTree&) = delete;
    RadixTree& operator=(const RadixTree&) = delete;

    /** @brief 一次查找的匹配长度、最后一个键终点和可续算状态。 */
    struct Match {
        std::size_t mLength = 0;
        std::optional<std::size_t> mKeyLength;
        std::uint64_t mState = 0;
    };

    /**
     * @brief 查找能匹配到的最深位置，即使它在压缩边内部。
     * @param query 输入序列，函数调用期间有效。
     * @return 细粒度匹配长度、最长已存键的长度，以及缓存树中的状态值。
     *         若最长键的长度等于查询长度，则精确命中。
     */
    Match match(std::string_view query) const {
        Match result;
        const Node* node = &mRoot;
        if (node->mKeyCount != 0) {
            result.mKeyLength = 0;
        }

        while (result.mLength < query.size()) {
            const auto remaining = query.substr(result.mLength);
            const auto child_index = node->childIndex(remaining.front());
            if (child_index == node->mChildren.size()) {
                break;
            }

            node = node->mChildren[child_index].get();
            const auto shared = commonPrefix(node->mLabel, remaining);
            result.mLength += shared;
            // 按首字符选过边，shared 至少为 1。即使只走了半条边，
            // 也可以按 shared - 1 取出最后一个匹配字符对应的状态。
            if (!node->mStates.empty()) {
                result.mState = node->mStates[shared - 1].mValue;
            }
            if (shared < node->mLabel.size()) {
                break;
            }
            if (node->mKeyCount != 0) {
                result.mKeyLength = result.mLength;
            }
        }
        return result;
    }

    /**
     * @brief 插入一个完整键，必要时在最长公共前缀处拆边。
     * @param key 输入键，树会复制它需要保留的标签。
     * @param now 缓存访问的逻辑时间，只索引请求的树会忽略它。
     * @return 完整键对应的状态值，只索引请求时为 0。
     */
    std::uint64_t insert(std::string_view key, std::size_t now = 0) {
        Node* node = &mRoot;
        std::uint64_t state = 0;

        while (!key.empty()) {
            const auto child_index = node->childIndex(key.front());
            if (child_index == node->mChildren.size()) {
                auto child = std::make_unique<Node>(key);
                if (mMode == Mode::Cache) {
                    // 从上一段边留下的状态继续，只为缺失的后缀分配状态。
                    child->mStates.reserve(key.size());
                    for (char symbol : key) {
                        state = next_state(state, symbol);
                        child->mStates.push_back({state, now});
                    }
                }
                node->mChildren.push_back(std::move(child));
                node = node->mChildren.back().get();
                break;
            }

            auto& child = node->mChildren[child_index];
            const auto shared = commonPrefix(child->mLabel, key);
            if (mMode == Mode::Cache) {
                for (std::size_t i = 0; i < shared; ++i) {
                    child->mStates[i].mLastUsed = now;
                }
                state = child->mStates[shared - 1].mValue;
            }

            if (shared < child->mLabel.size()) {
                // 失配或新键用尽都可能停在边内。切开后，旧后缀仍带着
                // 原来的终点和子树，新后缀可以从切分点接出去。
                splitEdge(child, shared);
            }
            key.remove_prefix(shared);
            node = child.get();
        }

        ++node->mKeyCount;
        return state;
    }

    /**
     * @brief 删除最久未访问且未受保护的叶端状态。
     * @param protected_path 当前请求持有的完整前缀，从根开始。
     * @return 被淘汰状态的完整前缀。没有合格候选时返回空值。
     */
    std::optional<std::string> evictLeaf(std::string_view protected_path) {
        std::optional<Candidate> victim;
        std::string prefix;
        findOldestLeaf(mRoot, prefix, protected_path, victim);
        if (!victim) {
            return std::nullopt;
        }

        Node& parent = *victim->mParent;
        auto& children = parent.mChildren;
        Node& leaf = *children[victim->mChildIndex];
        if (leaf.mLabel.size() > 1) {
            // 一次只回收一格。叶边缩短后，新的边末端仍有一个驻留状态，
            // 原来在叶端的完整键则随最后一个符号失效。
            leaf.mLabel.pop_back();
            leaf.mStates.pop_back();
            leaf.mKeyCount = 0;
        } else if (&parent != &mRoot && parent.mKeyCount == 0 && children.size() == 2) {
            // 摘掉叶子后，父节点只剩一个孩子。把幸存的子边接到父边上。
            mergeSurvivingChild(parent, 1 - victim->mChildIndex);
        } else {
            children.erase(children.begin() +
                           static_cast<std::ptrdiff_t>(victim->mChildIndex));
        }

        // 下一次扫描根据新结构判断资格。父节点失去最后一个孩子后，
        // 父边末端就会作为新叶端参与比较。
        return std::move(victim->mPrefix);
    }

    /**
     * @brief 深度优先展开等待请求，先输出当前键，再依次访问各子树。
     * @return 执行顺序，包含相同键的重复请求。
     */
    std::vector<std::string> dfsOrder() const {
        std::vector<std::string> order;
        std::string prefix;
        collectKeys(mRoot, prefix, order);
        return order;
    }

private:
    /** @brief 边内一个符号所对应的中间值与最近访问时间。 */
    struct State {
        std::uint64_t mValue;
        std::size_t mLastUsed;
    };

    /** @brief 节点拥有入边标签和全部子边。 */
    struct Node {
        explicit Node(std::string_view label = {}) : mLabel(label) {}

        // 小规模示例线性查找。保留子边创建顺序也方便复现文章里的 DFS。
        std::size_t childIndex(char symbol) const {
            for (std::size_t i = 0; i < mChildren.size(); ++i) {
                if (mChildren[i]->mLabel.front() == symbol) {
                    return i;
                }
            }
            return mChildren.size();
        }

        std::string mLabel;
        std::vector<State> mStates;
        std::size_t mKeyCount = 0;
        std::vector<std::unique_ptr<Node>> mChildren;
    };

    /** @brief 本轮扫描中最旧的合格叶端，其父指针仅在本次回收期间借用。 */
    struct Candidate {
        Node* mParent;
        std::size_t mChildIndex;
        std::size_t mLastUsed;
        std::string mPrefix;
    };

    static std::size_t commonPrefix(std::string_view a, std::string_view b) {
        const auto limit = std::min(a.size(), b.size());
        std::size_t length = 0;
        while (length < limit && a[length] == b[length]) {
            ++length;
        }
        return length;
    }

    static void splitEdge(std::unique_ptr<Node>& edge, std::size_t length) {
        auto middle = std::make_unique<Node>(std::string_view(edge->mLabel).substr(0, length));
        middle->mChildren.reserve(1);
        if (!edge->mStates.empty()) {
            // 标签和状态向量必须在同一位置切分。命中旧后缀时，仍能
            // 在旧后缀的向量里找到原来已经计算出的中间值。
            const auto split = edge->mStates.begin() + static_cast<std::ptrdiff_t>(length);
            middle->mStates.assign(edge->mStates.begin(), split);
            edge->mStates.erase(edge->mStates.begin(), split);
        }
        edge->mLabel.erase(0, length);
        middle->mChildren.push_back(std::move(edge));
        edge = std::move(middle);
    }

    static void mergeSurvivingChild(Node& node, std::size_t child_index) {
        Node& child = *node.mChildren[child_index];
        // 先准备拼接需要的空间，再修改树，分配失败时原来的叶子仍然在树上。
        node.mLabel.reserve(node.mLabel.size() + child.mLabel.size());
        node.mStates.reserve(node.mStates.size() + child.mStates.size());
        node.mLabel.append(child.mLabel);
        node.mStates.insert(node.mStates.end(), child.mStates.begin(), child.mStates.end());
        node.mKeyCount = child.mKeyCount;
        auto grandchildren = std::move(child.mChildren);
        node.mChildren = std::move(grandchildren);
    }

    static void findOldestLeaf(Node& parent, std::string& prefix, std::string_view protected_path,
                               std::optional<Candidate>& best) {
        const auto parent_length = prefix.size();
        for (std::size_t i = 0; i < parent.mChildren.size(); ++i) {
            Node& child = *parent.mChildren[i];
            prefix.append(child.mLabel);
            if (!child.mChildren.empty()) {
                findOldestLeaf(child, prefix, protected_path, best);
            } else if (!child.mStates.empty() && protected_path.substr(0, prefix.size()) != prefix) {
                // 先判断叶资格，再比较时间。若保护路径停在叶边中途，
                // 只要末端还长于保护路径，就可以继续从末端回收。
                const auto last_used = child.mStates.back().mLastUsed;
                if (!best || last_used < best->mLastUsed) {
                    best = Candidate{&parent, i, last_used, prefix};
                }
            }
            prefix.resize(parent_length);
        }
    }

    static void collectKeys(const Node& node, std::string& prefix, std::vector<std::string>& order) {
        const auto parent_length = prefix.size();
        prefix.append(node.mLabel);
        order.insert(order.end(), node.mKeyCount, prefix);
        for (const auto& child : node.mChildren) {
            collectKeys(*child, prefix, order);
        }
        prefix.resize(parent_length);
    }

    const Mode mMode;
    Node mRoot;
};

/** @brief 一次请求的模拟结果。 */
struct Trace {
    std::string mRequest;
    std::size_t mHit;
    std::vector<std::string> mEvicted;
    std::size_t mComputed;
    std::uint64_t mState;
};

/** @brief 有固定容量的串行前缀缓存。 */
class PrefixCache {
public:
    /**
     * @brief 创建冷缓存，根状态占用为 0。
     * @param capacity 容量，以可驻留的符号状态数计。
     */
    explicit PrefixCache(std::size_t capacity) : mCapacity(capacity) {}

    /**
     * @brief 只探查当前状态，用于调度打分。
     * @param request 等待中的请求。
     * @return 最长可复用前缀的长度。本次探查不刷新 LRU。
     */
    std::size_t hitLength(std::string_view request) const {
        return mTree.match(request).mLength;
    }

    /**
     * @brief 执行一个请求，并保留其状态供下一轮复用。
     * @param request 本轮要执行的完整序列。
     * @return 命中长度、回收顺序、计算步数和最终状态。
     */
    Trace run(std::string_view request) {
        if (request.size() > mCapacity) {
            throw std::invalid_argument("容量装不下一个完整的请求路径");
        }

        const auto hit = hitLength(request);
        const auto protected_path = request.substr(0, hit);
        Trace trace{std::string(request), hit, {}, request.size() - hit, 0};

        // 同一时刻只运行一个请求。缺失后缀写入后也会一直受保护，
        // 所以可以一次为它预留全部空间，选出的叶端与逐符号分配相同。
        while (trace.mComputed > mCapacity - mUsed) {
            auto victim = mTree.evictLeaf(protected_path);
            if (!victim) {
                throw std::logic_error("找不到可回收的叶端");
            }
            --mUsed;
            trace.mEvicted.push_back(std::move(*victim));
        }

        trace.mState = mTree.insert(request, ++mClock);
        mUsed += trace.mComputed;
        // protected_path 只在本轮有效。请求返回后，叶端重新按资格参与回收。
        return trace;
    }

private:
    RadixTree mTree{RadixTree::Mode::Cache};
    const std::size_t mCapacity;
    std::size_t mUsed = 0;
    std::size_t mClock = 0;
};

/** @brief 从当前等待队列里选择下一个请求的规则。 */
enum class Schedule { Fcfs, LongestHit, Dfs };

/**
 * @brief 从空缓存运行一批已经到达的请求。
 * @param waiting 请求副本，初始按到达顺序排列，执行后逐个移出。
 * @param schedule 请求调度策略。
 * @param capacity 缓存可容纳的符号状态数。
 * @return 实际执行顺序中的全部请求记录。
 */
std::vector<Trace> simulate(std::vector<std::string> waiting, Schedule schedule,
                            std::size_t capacity) {
    if (schedule == Schedule::Dfs) {
        RadixTree request_tree;
        for (const auto& request : waiting) {
            request_tree.insert(request);
        }
        waiting = request_tree.dfsOrder();
    }

    PrefixCache cache(capacity);
    std::vector<Trace> traces;
    while (!waiting.empty()) {
        std::size_t selected = 0;
        if (schedule == Schedule::LongestHit) {
            auto best_hit = cache.hitLength(waiting.front());
            for (std::size_t i = 1; i < waiting.size(); ++i) {
                const auto hit = cache.hitLength(waiting[i]);
                // 严格大于才替换，平局时保留更早到达的请求。
                if (hit > best_hit) {
                    selected = i;
                    best_hit = hit;
                }
            }
        }
        traces.push_back(cache.run(waiting[selected]));
        waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(selected));
    }
    return traces;
}

/**
 * @brief 输出命中前缀、回收顺序和实际计算量。
 * @param name 本次调度方案的名称。
 * @param traces 按实际执行顺序排列的记录。
 * @return 本轮的总计算步数。
 */
std::size_t print_traces(std::string_view name, const std::vector<Trace>& traces) {
    std::cout << "\n" << name << "\n";
    std::size_t computed = 0;
    for (const auto& trace : traces) {
        const auto hit = std::string_view(trace.mRequest).substr(0, trace.mHit);
        std::cout << "  请求 " << trace.mRequest << "  命中 " << (hit.empty() ? "ε" : hit)
                  << "  淘汰";
        if (trace.mEvicted.empty()) {
            std::cout << " 无";
        }
        for (const auto& prefix : trace.mEvicted) {
            std::cout << ' ' << prefix;
        }
        std::cout << "  新算 " << trace.mComputed << '\n';
        computed += trace.mComputed;
    }
    std::cout << "  总计算步数 " << computed << '\n';
    return computed;
}

/** @brief 核对拆边、键终点语义和边内命中后的续算。 */
void check_tree() {
    RadixTree tree;
    tree.insert("abcd");
    tree.insert("abce");  // 在失配处拆边。
    tree.insert("a");     // 新键在边中途用尽。
    const auto partial = tree.match("abx");
    assert(partial.mLength == 2 && partial.mKeyLength == 1);
    assert(tree.match("abcd").mKeyLength == 4);
    assert(tree.match("abc").mKeyLength == 1);
    tree.insert("abc");  // 终点恰好落在已有分叉上。
    assert(tree.match("abc").mKeyLength == 3);

    RadixTree state_tree(RadixTree::Mode::Cache);
    state_tree.insert("abcd", 1);
    const auto state_hit = state_tree.match("abx");
    assert(state_hit.mLength == 2 && !state_hit.mKeyLength);
    assert(state_hit.mState == next_state(next_state(0, 'a'), 'b'));

    PrefixCache warm(4);
    warm.run("abcd");
    const auto reused = warm.run("abce");
    PrefixCache cold(4);
    const auto recomputed = cold.run("abce");
    assert(reused.mHit == 3 && reused.mComputed == 1);
    assert(reused.mEvicted == std::vector<std::string>{"abcd"});
    assert(reused.mState == recomputed.mState);

    PrefixCache shared(5);
    shared.run("abcd");
    shared.run("abce");
    shared.run("abcd");  // 刷新 d，使得两个合格叶子中 e 更旧。
    const auto after_refresh = shared.run("abcx");
    assert(after_refresh.mEvicted == std::vector<std::string>{"abce"});
}

int main() {
    check_tree();
    const std::vector<std::string> requests{"abcd", "wxyz", "abce", "wxyq"};
    constexpr std::size_t capacity = 4;
    const auto fcfs = print_traces("FCFS", simulate(requests, Schedule::Fcfs, capacity));
    const auto lpm = print_traces("最长命中优先", simulate(requests, Schedule::LongestHit, capacity));
    const auto dfs = print_traces("DFS", simulate(requests, Schedule::Dfs, capacity));
    if (fcfs != 16 || lpm != 10 || dfs != 10) {
        throw std::logic_error("模拟结果与手算结果不一致");
    }
    return 0;
}
```

### 编译与验算

把完整代码块保存为 `radix_tree_demo.cpp`，用 C++17 编译运行。

```shell
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic radix_tree_demo.cpp -o radix_tree_demo
./radix_tree_demo
```

| 调度方式 | 实际执行顺序 | 命中的非空前缀 | 总计算步数 |
| --- | --- | --- | ---: |
| FCFS | `abcd` → `wxyz` → `abce` → `wxyq` | 无 | 16 |
| 最长命中优先 | `abcd` → `abce` → `wxyz` → `wxyq` | `abc`、`wxy` | 10 |
| DFS | `abcd` → `abce` → `wxyz` → `wxyq` | `abc`、`wxy` | 10 |

观察 DFS 运行 `abce` 的那一行。探查命中 `abc` 时仍在标签 `abcd` 的内部。为了腾出一格，`evictLeaf` 把叶边 `abcd` 缩成 `abc`，同时保留了边上前三份状态。随后 `insert` 直接从第三份状态续算 `e`。程序还核对了这一结果与从空缓存依次算完四个符号所得的状态值一致。

## 延伸阅读

这套“Radix Tree 管状态索引 + 引用计数保护前缀路径 + Tree-LRU 淘汰叶子 + 调度重排提升命中”的组合拳，正是大语言模型推理引擎 **SGLang** 中 **RadixAttention** 的核心机制。如果你想看它在真实 GPU KV Cache 场景下的系统设计、吞吐基准测试以及离线 DFS 达到下界的严谨证明，推荐阅读原论文第 3 节与附录 A.3：

- [SGLang: Efficient Execution of Structured Language Model Programs (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf)
