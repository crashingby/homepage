---
title: NVSHMEM（五）：通信顺序、执行模型与 Signal/Wait
date: 2026-11-21
tags: [NVSHMEM, RMA, CUDA, 同步, Signal/Wait]
summary: 从单边 RMA 数据搬运出发，建立顺序、完成、可见性与同步的直觉；逐段精读 fence_quiet.cu 源码与注释，理解线程组作用域；再把 CUDA 执行模型与 Signal/Wait 组合成多轮双缓冲通信。
---

# NVSHMEM（五）：通信顺序、执行模型与 Signal/Wait

[[nvshmem-ring-shift|上一篇：Ring Shift]] 里，每个 PE 用 `nvshmem_int_p` 把自己的编号写给后继，再靠一次全局 `barrier` 让所有人同时越过读写边界。这种写法简单，但代价也大——只要有一对 PE 需要交接数据，全体 PE 都得陪跑一次屏障；如果同一块接收槽还要反复复用，全局屏障很快就会变成瓶颈。

更精细的做法是**按需建立点对点依赖**：发送方写完数据后只通知对应的接收方，接收方读完后再给发送方发一个确认。要写出这种不靠全局屏障、也不会撞车的多轮通信，需要先把三件事串起来：

1. **搬运（RMA）**：有哪些接口可以把数据发过去、拉回来，返回时到底保证了什么。
2. **定序与收尾（Order / Completion / Sync）**：`fence`、`quiet`、`barrier`、`sync` 各自卡在流水线的哪一个位置，线程组作用域（warp / block）在做什么。
3. **执行与通知（CUDA Model & Signal/Wait）**：GPU kernel、CUDA stream、协作发射（collective launch）如何配合，最后落地成一个双缓冲生产者-消费者协议。

---

## 一、RMA 接口全景：如何把数据搬过去、拉回来

RMA（Remote Memory Access，远端内存访问）是典型的**单边通信**：只由发起方（下面统一设 **PE 0**）主动调用接口，目标方（设 `pe = 1`，即 **PE 1**）不需要提前配对接收调用。

延续 [[nvshmem-symmetric-memory|第三篇：对称内存与远端地址]] 的约定：凡是用来描述**远端位置**的指针，传入的都是发起方自己的对称地址，运行时再结合 `pe` 定位对端副本。

所有的 RMA 接口可以按**传输粒度**和**完成时机**分成一张二维地图：

| 维度 | Put（我写远端） | Get（我读远端） | 返回时的保证 |
| --- | --- | --- | --- |
| **单元素值传递** | `nvshmem_<T>_p` | `nvshmem_<T>_g` | `p` 返回时仅保证已发起；`g` 返回时本地返回值立即可用 |
| **连续数组（阻塞）** | `nvshmem_<T>_put` | `nvshmem_<T>_get` | `put` 返回时**本地源**可读完复用；`get` 返回时**本地目标**已写好 |
| **连续数组（非阻塞 `_nbi`）** | `nvshmem_<T>_put_nbi` | `nvshmem_<T>_get_nbi` | 仅保证请求已发起；须等 `quiet` 后才可复用 `put` 源或消费 `get` 目标 |
| **原始字节流** | `nvshmem_putmem[_nbi]` | `nvshmem_getmem[_nbi]` | 与上面对应，按字节数 `bytes` 搬运，不绑定数据类型 |
| **带步长（Strided）** | `nvshmem_<T>_iput` | `nvshmem_<T>_iget` | 语义同阻塞 `put/get`，两端分别按元素步长 `dst`/`sst` 跳跃访问 |

### 1. `p / g`：单值轻骑兵

```cpp
__host__ __device__ void nvshmem_int_p(int *dest, const int value, int pe);
__host__ __device__ int nvshmem_int_g(const int *src, int pe);

__host__ __device__ void nvshmem_float_p(float *dest, const float value, int pe);
__host__ __device__ float nvshmem_float_g(const float *src, int pe);

__host__ __device__ void nvshmem_uint64_p(uint64_t *dest, const uint64_t value, int pe);
__host__ __device__ uint64_t nvshmem_uint64_g(const uint64_t *src, int pe);
```

这组接口专门搬运**单个标量**：

- **`p(dest, value, pe)`（Put a value）**：把按值传入的 `value` 写到 `pe` 上的 `dest` 对应位置。例如 PE 0 调用 `nvshmem_int_p(inbox + 2, 17, 1)`，就是把 `17` 写进 PE 1 的 `inbox[2]`。注意它返回 `void`，返回时远端可能还没落地，适合高频写标志位或小标量。
- **`g(src, pe)`（Get a value）**：去 `pe` 上读取 `src` 对应位置的值并直接返回。例如 `nvshmem_int_g(inbox + 2, 1)` 读取 PE 1 的 `inbox[2]`。调用前必须确保远端源数据已经就绪；函数一返回，拿到的标量就能直接参与本地算术运算。

函数名中的类型前缀（`int`、`float`、`uint64`）同时决定了单元素宽度、指针的解引用类型以及 `g` 的返回值类型。详见 [单元素写入](https://docs.nvidia.com/nvshmem/api/latest/gen/api/rma.html#nvshmem-p) · [单元素读取](https://docs.nvidia.com/nvshmem/api/latest/gen/api/rma.html#nvshmem-g)。

### 2. `put / get` 与 `_nbi`：连续块搬运与异步流水

```cpp
__host__ __device__ void nvshmem_int_put(int *dest, const int *source, size_t nelems, int pe);
__host__ __device__ void nvshmem_int_get(int *dest, const int *source, size_t nelems, int pe);
__host__ __device__ void nvshmem_int_put_nbi(int *dest, const int *source, size_t nelems, int pe);
__host__ __device__ void nvshmem_int_get_nbi(int *dest, const int *source, size_t nelems, int pe);
```

参数永远遵循 `memcpy` 习惯——**先写目标 `dest`，再写源 `source`**，最后是元素个数 `nelems` 和 `pe`。核心区别在于**哪一个指针配合 `pe` 做远端寻址**：

- **Put（本地 → 远端）**：`nvshmem_int_put(inbox + 3, source, 4, 1)` 从 PE 0 的本地 `source[0..3]` 取数，写到 **PE 1** 的 `inbox[3..6]`。这里 `dest`（`inbox + 3`）是对称指针，指向远端。
- **Get（远端 → 本地）**：`nvshmem_int_get(out, inbox + 3, 4, 1)` 从 **PE 1** 的 `inbox[3..6]` 拉数，写回 PE 0 的本地 `out[0..3]`。这里 `source`（`inbox + 3`）是对称指针，指向远端。

> 远端寻址那一侧的地址必须来自对称分配；本地那一侧在本例中同样使用对称内存，接口也允许使用符合要求的已注册本地缓冲区。

阻塞版本与非阻塞版本（`_nbi`，Non-blocking Implicit）的本质差异，在于**函数返回时“本地资源何时安全”**：

- **阻塞 `put` 返回**：不代表 PE 1 已经看见数据，但保证**发起方 PE 0 的本地 `source` 已经读完**，PE 0 可以立刻改写 `source` 进行下一轮计算。至于 PE 1 何时能读远端 `dest`，还得靠后续的顺序或同步手段来保证。
- **阻塞 `get` 返回**：数据已经落进本地 `dest`，PE 0 可以直接读取结果。
- **`_nbi` 版本返回**：通信可能还在路上！在调用完成等待（如 `nvshmem_quiet()`）之前，发起方**既不能覆盖 `put_nbi` 的 `source`，也不能读取 `get_nbi` 的 `dest`**。换来的好处是，你可以一口气连发十笔 `_nbi` 让硬件流水线并行搬运，最后只做一次 `quiet` 统一验收。

详见 [连续 put](https://docs.nvidia.com/nvshmem/api/latest/gen/api/rma.html#nvshmem-put) · [连续 get](https://docs.nvidia.com/nvshmem/api/latest/gen/api/rma.html#nvshmem-get) · [非阻塞 get](https://docs.nvidia.com/nvshmem/api/latest/gen/api/rma.html#nvshmem-get-nbi)。

### 3. `putmem / getmem` 与 `iput / iget`：按字节与按步长

当数据是打包结构体、混合类型或非对齐原始内存时，用按字节搬运的 `putmem/getmem`：

```cpp
__host__ __device__ void nvshmem_putmem(void *dest, const void *source, size_t bytes, int pe);
__host__ __device__ void nvshmem_getmem(void *dest, const void *source, size_t bytes, int pe);
__host__ __device__ void nvshmem_putmem_nbi(void *dest, const void *source, size_t bytes, int pe);
__host__ __device__ void nvshmem_getmem_nbi(void *dest, const void *source, size_t bytes, int pe);
```

例如上面的 4 个 `int` 传输，等价于 `nvshmem_putmem(inbox + 3, source, 4 * sizeof(int), 1)`。阻塞与 `_nbi` 的返回语义完全不变。

如果数据在内存中不是紧密排布（例如提取矩阵的一列），则用步长接口 `iput / iget`：

```cpp
__host__ __device__ void nvshmem_int_iput(int *dest, const int *source, ptrdiff_t dst,
                                          ptrdiff_t sst, size_t nelems, int pe);
__host__ __device__ void nvshmem_int_iget(int *dest, const int *source, ptrdiff_t dst,
                                          ptrdiff_t sst, size_t nelems, int pe);
```

这里 `dst`（dest stride）和 `sst`（source stride）都以**元素个数**为单位（而非字节）：对第 `i` 个元素（$0 \le i < \text{nelems}$），就是把 `source[i * sst]` 搬到 `dest[i * dst]`。

- 示例：`nvshmem_int_iput(inbox, source, 2, 1, 3, 1)` 会把 PE 0 连续的 `source[0], source[1], source[2]` 间隔写入 PE 1 的 `inbox[0], inbox[2], inbox[4]`。
- 约束：`iput` 要求 `dst >= 1`、`sst >= 1`；返回保证与阻塞 `put/get` 一致。另外，当前源码中设备侧步长版本要求目标 PE 的对称堆可直接映射。详见 [步长 put](https://docs.nvidia.com/nvshmem/api/latest/gen/api/rma.html#nvshmem-iput) · [步长 get](https://docs.nvidia.com/nvshmem/api/latest/gen/api/rma.html#nvshmem-iget)。

---

## 二、顺序、完成、可见性与同步：四个常被混为一谈的概念

很多同步 Bug 的根源，在于把下面四个概念混成了一件事。假设 **PE 0** 要把 `17` 写到 **PE 1** 的 `inbox[0]`，然后让 PE 1 读出来：

- **顺序（Ordering）**：前后两笔写操作**以什么先后次序抵达同一个目标 PE**。比如“先写数据，再写通知信号”。保证顺序**不代表**前一件已经做完。
- **完成（Completion）**：一笔传输**是否已经彻底结束**（本地源已读完、本地结果已写好，或远端内存已实际更新）。
- **可见性（Visibility）**：更新落到目标内存后，**另一侧的消费者通过读操作能否观察到新值**（涉及缓存、内存一致性域）。
- **同步（Synchronization）**：**协调两个以上执行流的时间点**，让“写完”和“开始读”在逻辑时间上严格错开。

NVSHMEM 提供了四个核心原语来分别卡住流水线的不同环节：

| 原语 | 调用者 | 管谁的先后 | 返回时保证了什么 | 适用场景 |
| --- | --- | --- | --- | --- |
| `nvshmem_fence()` | 仅发起方 | 发往**同一个目标 PE** 的先后两批操作 | 仅保顺序，**不等待完成**；返回时前批数据仍在途 | 把“数据写入”排在“信号通知”前面 |
| `nvshmem_quiet()` | 仅发起方 | 发起方此前提交的所有 RMA/AMO | **等待完成**：发起方自己的写已落地远端，自己的读已写回本地 | 复用 `_nbi` 源缓冲、消费 `get_nbi` 结果、或发信号前兜底 |
| `nvshmem_barrier[_all]` | 全体/Team | 全体参与者 + 前序所有远程写入 | **完成 + 汇合**：所有人都到达且前序传输全部完成并可见 | 阶段切换、无点对点信号的批量读写交接 |
| `nvshmem_[team_]sync[_all]` | 全体/Team | 全体参与者 + 本地普通 store | **仅汇合 + 本地 store 可见**，不管在途 RMA | 已经各自调过 `quiet`，或只做本地写之后再对齐阶段 |

### 1. `fence`：只定顺序，不等落地

```cpp
__host__ __device__ void nvshmem_fence(void);
```

最经典的使用方式是**数据 + 通知双写协议**。假设 PE 1 有一个初值为 0 的对称信号 `ready`：

1. PE 0 发起数据写入：`nvshmem_int_p(inbox, 17, 1)`。
2. PE 0 调用 `nvshmem_fence()`。
3. PE 0 发起信号写入：`nvshmem_int_p(ready, 1, 1)`（目标同样是 PE 1）。
4. PE 1 死等自己的 `ready == 1`，满足后再读 `inbox[0]`，必定读到 `17`。

为什么中间不放 `quiet` 也能对？因为网络或硬件通道可能乱序交付“数据”和“信号”；`fence` 的作用是**在发往同一个目标 PE 的请求流中插一道栅栏**——前方的写入一定先于后方的信号交付给 PE 1。`fence` 返回时 PE 0 不必傻等数据飞到 PE 1，可以立刻发射信号，吞吐更好；而 PE 1 只要观察到信号变 1，就已经间接确认前面的数据早已交付。

> 牢记边界：`fence` **按目标 PE 约束**。如果前一批写给 PE 1，后一批写给 PE 2，`fence` 管不着 PE 1 和 PE 2 之间的相对到达顺序。详见 [fence 的作用范围](https://docs.nvidia.com/nvshmem/api/latest/gen/api/ordering.html#nvshmem-fence)。

### 2. `quiet`：让发起方自己的帐清零

```cpp
__host__ __device__ void nvshmem_quiet(void);
```

`quiet` 只管调用者（发起方）自己发出过的请求：

- **对 `get_nbi`**：PE 0 连发两笔 `get_nbi` 到 `out[0]` 和 `out[1]`，中间可以做别的计算；要读取 `out` 之前调一次 `nvshmem_quiet()`，返回时两笔读都已经把数据填进 PE 0 的 `out`。这是**发起 → quiet → 本地消费**的单侧闭环。
- **对 `put` / `put_nbi`**：`quiet` 返回时，保证 PE 0 之前向所有目标 PE 发起的写操作都已经到达并更新对端显存。但注意：**PE 1 这边还在跑自己的代码，它并不知道你已经 `quiet` 了**！所以如果要让 PE 1 读这轮数据，PE 0 往往要在 `quiet` 之后发个通知信号（或者双方进 `sync`），PE 1 等到通知再读。

详见 [quiet 的完成与可见性](https://docs.nvidia.com/nvshmem/api/latest/gen/api/ordering.html#nvshmem-quiet)。

### 3. `barrier` vs `sync`：一个全包，一个只管汇合

```cpp
__host__ __device__ void nvshmem_barrier_all(void);
__host__ __device__ int nvshmem_barrier(nvshmem_team_t team);

__host__ __device__ void nvshmem_sync_all(void);
__host__ __device__ int nvshmem_team_sync(nvshmem_team_t team);
```

很多初学者分不清 `barrier` 和 `sync`。其实一句话就能记住：**`barrier = quiet + sync`**。

```mermaid
flowchart TB
    subgraph "模式 A：用 barrier 兜底"
        P1["PE 0 发起写入 17"] --> B1["PE 0 进入 barrier<br>等先前发起的写入全部完成"]
        Q1["PE 1 先到 barrier<br>原地等待"] --> B2["全体到达且写入完成"]
        B1 --> B2
        B2 --> C1["PE 1 读取 inbox[0] = 17"]
    end

    subgraph "模式 B：自己 quiet + 用 sync 汇合"
        P2["PE 0 发起写入 17"] --> Q2["PE 0 自己调用 quiet<br>确保写入完成"]
        Q2 --> S1["PE 0 进入 sync"]
        R2["PE 1 先到 sync<br>等待其他成员到达"] --> S2["全体到达 sync"]
        S1 --> S2
        S2 --> C2["PE 1 读取 inbox[0] = 17"]
    end
```

- **`barrier`（集合屏障）**：不仅让所有参与者（全体 PE 或指定 `team`）在执行流上互相等待，还会**隐式确保进入屏障前所有参与者发起的 NVSHMEM 远程通信全部完成并可见**。即使 PE 1 在这一轮自己一笔数据都没发，它也必须进入同一次 `barrier`，否则 PE 0 永远出不来。
- **`sync`（纯集合汇合）**：只负责让所有参与者互相等待对齐，并保证此前普通的**本地内存 store** 完成且可见，**不负责等待在途的 NVSHMEM RMA 传输**。
  - 如果上一轮只做了本地初始化（比如各 PE 用普通 CUDA 赋值填好各自对称数组），用 `sync` 就够了，比 `barrier` 轻量。
  - 如果上一轮发了 RMA，但发送方自己已经调过 `quiet`（或者根本没发完就先调 `quiet`），之后再进 `sync`，也能达到同样的交接效果。

> `nvshmem_barrier(team)` 和 `nvshmem_team_sync(team)`（本地头文件把 `nvshmem_sync` 宏定义为 `nvshmem_team_sync`）成功返回 `0`；所有成员必须以一致的集合操作顺序进入。详见 [集合屏障](https://docs.nvidia.com/nvshmem/api/latest/gen/api/collectives.html#nvshmem-barrier) · [团队同步与 quiet](https://docs.nvidia.com/nvshmem/api/latest/gen/api/collectives.html#nvshmem-sync)。

### 4. 铁律：从哪一侧发起，就在哪一侧收尾

- **CPU（Host）侧发起的 NVSHMEM 通信** → 用 Host 侧 `nvshmem_quiet` / `nvshmem_fence` / `nvshmem_barrier` 收尾。
- **GPU（Device）侧 kernel 内发起的通信** → 在 kernel 内部用 Device 侧 `fence` / `quiet` 收尾，或在 kernel 之后紧跟一条 **on-stream** 完成原语（如 `nvshmemx_quiet_on_stream`）。
- **多线程协作发起的通信** → 多个线程同时发 `put`/`get` 后，必须先把这一组线程都在 `fence` / `quiet` 之前汇齐，再一起做 `fence` / `quiet`，最后才允许组内任何线程读取结果。这正是下一节线程组作用域（warp / block）接口存在的意义。

---

## 三、精读源码：`test/device/pt-to-pt/fence_quiet.cu`

在 GPU kernel 里，往往是一个 warp（32 线程）或整个 thread block 一起协作搬运一段数组。如果只有线程 33 发起了 `get_nbi`，然后线程 0 在后面想直接读取线程 33 拉回来的那个元素，**单线程的 `nvshmem_quiet()` 是不够的**——线程 0 跑得快，调完 `nvshmem_quiet()` 时，线程 33 可能甚至还没执行到 `get_nbi`！

为此 NVSHMEM 提供了带作用域的线程组接口：

```cpp
__device__ void nvshmemx_fence_warp(void);
__device__ void nvshmemx_fence_block(void);
__device__ void nvshmemx_quiet_warp(void);
__device__ void nvshmemx_quiet_block(void);
```

翻开 `src/include/device/nvshmemx_defines.h`（838–860 行），它们的实现非常干净，核心就是一个 **“夹心三明治”结构**：

```cpp
// 以 block 版为例；warp 版把 THREADGROUP_BLOCK 换成 THREADGROUP_WARP
NVSHMEMI_DEVICE_PREFIX NVSHMEMI_DEVICE_ALWAYS_INLINE void nvshmemx_quiet_warp(void) {
    nvshmemi_threadgroup_sync<NVSHMEMI_THREADGROUP_WARP>();   // 1. 入口同步：等组内所有线程都把请求发出来
    nvshmemi_quiet<NVSHMEMI_THREADGROUP_WARP>();              // 2. 执行组内 quiet：确保这批请求全部完成
    nvshmemi_threadgroup_sync<NVSHMEMI_THREADGROUP_WARP>();   // 3. 出口同步：确保大家都拿到了完成保证再往下走
}

NVSHMEMI_DEVICE_PREFIX NVSHMEMI_DEVICE_ALWAYS_INLINE void nvshmemx_quiet_block(void) {
    nvshmemi_threadgroup_sync<NVSHMEMI_THREADGROUP_BLOCK>();
    nvshmemi_quiet<NVSHMEMI_THREADGROUP_BLOCK>();
    nvshmemi_threadgroup_sync<NVSHMEMI_THREADGROUP_BLOCK>();
}

NVSHMEMI_DEVICE_PREFIX NVSHMEMI_DEVICE_ALWAYS_INLINE void nvshmemx_fence_warp(void) {
    nvshmemi_threadgroup_sync<NVSHMEMI_THREADGROUP_WARP>();
    nvshmemi_fence<NVSHMEMI_THREADGROUP_WARP>();
    nvshmemi_threadgroup_sync<NVSHMEMI_THREADGROUP_WARP>();
}

NVSHMEMI_DEVICE_PREFIX NVSHMEMI_DEVICE_ALWAYS_INLINE void nvshmemx_fence_block(void) {
    nvshmemi_threadgroup_sync<NVSHMEMI_THREADGROUP_BLOCK>();
    nvshmemi_fence<NVSHMEMI_THREADGROUP_BLOCK>();
    nvshmemi_threadgroup_sync<NVSHMEMI_THREADGROUP_BLOCK>();
}
```

仓库的 `test/device/pt-to-pt/fence_quiet.cu` 专门用来验证这套机制是否严丝合缝。下面我们把这份 261 行的测试文件拆成四个部分，直接在源码上加注释来读。

### 1. 基础辅助：把线程划分成 block 组或 warp 组，并故意拖慢非首 warp

```cpp
constexpr int NUM_ELEMS = 1024;
constexpr int MAX_WARPS = 4;

// 将一维/二维/三维 block 内的线程展平为一维编号 tid
__device__ int flat_thread_id() {
    return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}

// 模板开关：WARP=true 走 warp 粒度，WARP=false 走 block 粒度
template <bool WARP>
__device__ void quiet_scope() {
    if constexpr (WARP) { nvshmemx_quiet_warp(); }
    else                { nvshmemx_quiet_block(); }
}

template <bool WARP>
__device__ void fence_scope() {
    if constexpr (WARP) { nvshmemx_fence_warp(); }
    else                { nvshmemx_fence_block(); }
}

/*
 * 根据 WARP 开关计算当前线程在所属组内的分工：
 *   lane   : 组内线程编号（0 .. size-1）
 *   size   : 本组实际参与的线程数（注意最后一个 warp 可能不满 32 线程，如 48 线程时第 2 个 warp 只有 16 人）
 *   group  : 第几组（WARP=false 时恒为 0；WARP=true 时等于 warp 编号）
 *   nelems : 本组总共要处理的数组元素个数
 *
 * 例：以 dim3(48) 共 48 个线程为例
 *   - WARP=false：1 个组，group=0, size=48, nelems=1024，线程 33 的 lane=33，负责下标 33, 81, 129 ...
 *   - WARP=true ：2 个组，每组负责 nelems=512 个元素：
 *       group=0（线程 0..31 ）：base=0,   size=32，负责 0..511
 *       group=1（线程 32..47）：base=512, size=16, 线程 33 的 lane=1，负责 513, 529, 545 ...
 */
template <bool WARP>
__device__ void group_layout(int &lane, int &size, int &group, int &nelems) {
    int tid = flat_thread_id();
    int nthreads = blockDim.x * blockDim.y * blockDim.z;
    lane = WARP ? tid % warpSize : tid;
    group = WARP ? tid / warpSize : 0;
    size = WARP ? min(warpSize, nthreads - group * warpSize) : nthreads;
    int ngroups = WARP ? (nthreads + warpSize - 1) / warpSize : 1;
    nelems = NUM_ELEMS / ngroups;
}

// 故意让非 0 号 warp 空转 10000 个时钟周期！
// 目的：迫使 warp 0 先到达 quiet/fence。如果入口同步漏掉了晚到的 warp，测试就会立刻抓出错误。
__device__ void delay_nonleader_warps() {
    if (flat_thread_id() >= warpSize) {
        unsigned long long start = clock64();
        while (clock64() - start < 10000) {
        }
    }
}
```

### 2. 核心测试 A：`test_quiet_scope`（交叉读取邻居线程拉回来的数据）

```cpp
template <bool WARP>
__global__ void test_quiet_scope(int *source, int *received, int *errors) {
    int lane, size, group, nelems;
    group_layout<WARP>(lane, size, group, nelems);
    int base = group * nelems;
    // 环形访问后继 PE：例如 4 个 PE 中的 PE 2，peer = 3
    int peer = (nvshmem_my_pe() + 1) % nvshmem_n_pes();

    // 第 1 步：故意拖慢第 1, 2, ... 号 warp，制造线程间进度差
    delay_nonleader_warps();

    // 第 2 步：组内所有线程并行发起非阻塞 get，从 peer 的 source 拉到本 PE 的 received
    // 以 48 线程 block 版为例：线程 0 负责 i=0, 48...；线程 33 负责 i=33, 81...
    for (int i = lane; i < nelems; i += size) {
        nvshmem_int_get_nbi(received + base + i, source + base + i, 1, peer);
    }

    // 第 3 步：组级 quiet！
    // 入口同步卡住早已跑完的 warp 0（包括线程 0），直到被拖慢的 warp 1（包括线程 33）也发完 get_nbi；
    // 然后执行 quiet 等待所有请求落地本地 received；最后出口同步放行全组。
    quiet_scope<WARP>();

    // 第 4 步：故意错位消费！每个线程检查「别人」负责拉取的元素
    // 线程 0（lane=0）算出的 j = base + 33，去读线程 33 拉回来的 received[base + 33]。
    // 只要 quiet 返回后全组写入都已对组内可见，就能读到 peer * 1024 + j + 1。
    for (int i = lane; i < nelems; i += size) {
        int j = base + (i + 33) % nelems;
        if (received[j] != peer * NUM_ELEMS + j + 1) {
            atomicAdd(errors, 1);
        }
    }
}
```

这个 kernel 妙在**故意错位（`+ 33`）+ 故意延迟（`delay_nonleader_warps`）**：线程 0 在 `WARP=false` 48 线程模式下，读的是**不同 warp 的线程 33** 发起的 `get_nbi`。只有当 `nvshmemx_quiet_block` 真正完成了“入口等全组发完 → quiet 落地 → 出口释放全组”这三步，线程 0 才不会读到清零后的旧值 `0`。

### 3. 核心测试 B：`test_fence_scope`（让一个线程替全组发“到达通知”）

```cpp
template <bool WARP>
__global__ void test_fence_scope(int *received, int *ready, int *errors) {
    int lane, size, group, nelems;
    group_layout<WARP>(lane, size, group, nelems);
    int base = group * nelems;
    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    int peer = (mype + 1) % npes;            // 我要发送给谁（如 PE 2 -> PE 3）
    int sender = (mype + npes - 1) % npes;   // 谁在给我发送（如 PE 1 -> PE 2）

    // 第 1 步：同样先拖慢非首 warp
    delay_nonleader_warps();

    // 第 2 步：组内所有线程并行用 nvshmem_int_p 把编码值写给后继 peer 的 received
    // 写入值为 mype * 1024 + 下标 + 1，方便接收方一眼验证“是不是 sender 写来的、位置对不对”
    for (int i = lane; i < nelems; i += size) {
        nvshmem_int_p(received + base + i, mype * NUM_ELEMS + base + i + 1, peer);
    }

    // 第 3 步：组级 fence！
    // 入口同步保证：上面“所有线程”（包括被拖慢的线程）的 put 都已经提交，之后才下发 fence。
    fence_scope<WARP>();

    // 第 4 步：只挑每组的最后一个有效线程（如 48 线程 block 版里的线程 47）给 peer 发“就绪信号”
    // 注意这里故意挑 lane == size - 1（它在被延迟的最后一个 warp 里），
    // 并写到 peer 的 ready[group]。因为 fence 在前面卡住了，所以 peer 看到 ready[group]==1 时，
    // 组内所有线程（包括 warp 0 和 warp 1）对 received 同一段数据的 put 必须全部已经交付！
    if (lane == size - 1) {
        nvshmem_int_p(ready + group, 1, peer);
    }

    // 第 5 步：当前 PE 角色切换为消费者，等待前驱 sender 写给自己的 ready[group] 变成 1
    // 注意：这里用到了跨 PE 的阻塞等待，所以 host 必须用 nvshmemx_collective_launch 发射这个 kernel
    nvshmem_int_wait_until(ready + group, NVSHMEM_CMP_EQ, 1);

    // 第 6 步：不等 quiet，收到信号立刻读 received，检验 fence 是否真的把数据排在了信号前面
    for (int i = lane; i < nelems; i += size) {
        if (received[base + i] != sender * NUM_ELEMS + base + i + 1) {
            atomicAdd(errors, 1);
        }
    }

    // 第 7 步：收尾，确保本 PE 发往 peer 的请求在 kernel 结束和下轮复用前全部完成
    quiet_scope<WARP>();
}
```

把相邻两个 PE 的执行连起来看（例如 **PE 1 → PE 2**）：

```text
PE 1（全组线程写 received[base..]）
  ──▶ PE 1（fence_scope 入口等全组写完并排序）
  ──▶ PE 1（lane == size-1 写 PE 2 的 ready[group] = 1）
  ──▶ PE 2（wait_until 本地 ready[group] == 1 返回）
  ──▶ PE 2（全组线程校验本地 received[base..]）
```

在 `WARP=true` 模式下，两个 warp 各自独立走这条链：warp 0 用 `ready[0]` 交接前半段 `0..511`，warp 1 用 `ready[1]` 交接后半段 `512..1023`。

### 4. 两个补充测试与 Host 调度框架

`fence_quiet.cu` 后半段还有两个很有意思的测试，外加 `run_scope_tests` 和 `main` 的调度代码：

```cpp
// 补充测试 1：TMA 批量异步拷贝（Hopper+ 架构下 shared memory -> 远端对称内存）
// 重点看注释：校验必须在 nvshmemx_release_smem() 之前完成，避免释放 smem 顺带把残留传输冲刷完，掩盖了 fence/quiet 缺失的问题。
template <bool WARP>
__global__ void test_tma_scope(int *received, int *ready, int *errors, int smem_size,
                               bool use_fence) {
    extern __shared__ char nvshmem_smem[];
    __shared__ __align__(16) int source[NUM_ELEMS];
    int tid = flat_thread_id();
    int nthreads = blockDim.x * blockDim.y * blockDim.z;
    int mype = nvshmem_my_pe();
    int lane, size, group, nelems;
    group_layout<WARP>(lane, size, group, nelems);
    int base = group * nelems;

    nvshmemx_give_smem(nvshmem_smem, smem_size);   // 借一块动态共享内存给 NVSHMEM 管理 TMA barrier
    for (int i = tid; i < NUM_ELEMS; i += nthreads) {
        source[i] = mype * NUM_ELEMS + i + 1;
    }
    __syncthreads();
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // 让共享内存写入对 async proxy (TMA) 可见
#endif
    // 自环测试（目标设为 mype 自身）：多个 warp 并发提交 16 字节（4 个 int）对齐的批量 put
    for (int i = lane * 4; i < nelems; i += size * 4) {
        nvshmem_putmem_nbi(received + base + i, source + base + i, 4 * sizeof(int), mype);
    }
    if (use_fence) {
        fence_scope<WARP>();
        if (lane == size - 1) {
            nvshmem_int_p(ready + group, 1, mype);
        }
        nvshmem_int_wait_until(ready + group, NVSHMEM_CMP_EQ, 1);
    } else {
        quiet_scope<WARP>();
    }
    // 错位 +33 校验，且必须在 release_smem 前做
    for (int i = lane; i < nelems; i += size) {
        int j = base + (i + 33) % nelems;
        if (received[j] != mype * NUM_ELEMS + j + 1) {
            atomicAdd(errors, 1);
        }
    }
    __syncthreads();
    nvshmemx_release_smem();
}

// 补充测试 2：证明 warp 版接口不会偷懒用 __syncthreads()（否则直接死锁！）
__global__ void test_warp_isolation(int *source, int *received, int *errors) {
    __shared__ int done;
    int tid = flat_thread_id();
    int peer = (nvshmem_my_pe() + 1) % nvshmem_n_pes();
    if (tid == 0) { done = 0; }
    __syncthreads();

    if (tid / warpSize == 1) {
        // 只有第 1 号 warp 进入这里调用 warp 版 quiet 和 fence
        int lane = tid % warpSize;
        nvshmem_int_get_nbi(received + lane, source + lane, 1, peer);
        nvshmemx_quiet_warp();
        int next = (lane + 1) % warpSize;
        if (received[next] != peer * NUM_ELEMS + next + 1) {
            atomicAdd(errors, 1);
        }
        nvshmemx_fence_warp();
        if (lane == 0) { atomicExch(&done, 1); }  // 只有走通到这里才会把 done 置 1
    } else {
        // 其余 warp 死等 done == 1！如果 warp 接口内部用了 block 级屏障，这里立刻互相卡死
        while (atomicAdd(&done, 0) == 0) {
            __nanosleep(64);
        }
    }
}
```

最后看 host 端怎么组织这几轮测试（`run_scope_tests` 和 `main`）：

```cpp
template <bool WARP>
void run_scope_tests(int *source, int *received, int *ready, int *errors) {
    // 覆盖单线程、非对齐局部 warp (17, 48)、满 warp (32)、多 warp (128) 和三维 block (8x4x4)
    const dim3 blocks[] = {dim3(1), dim3(17), dim3(32), dim3(48), dim3(128), dim3(8, 4, 4)};
    for (dim3 block : blocks) {
        // --- 1. 准备并运行 test_quiet_scope ---
        CUDA_CHECK(cudaMemset(received, 0, NUM_ELEMS * sizeof(int)));
        nvshmem_barrier_all();  // 保证所有人清零完毕再让任何 PE 发射（虽然 get 只读 source，仍是好习惯）
        test_quiet_scope<WARP><<<1, block>>>(source, received, errors);  // 只拉不通知，普通 <<<>>> 发射即可
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        nvshmem_barrier_all();  // 等所有 PE 跑完并校对完，再进入下一轮清零复用缓冲区

        // --- 2. 准备并运行 test_fence_scope ---
        CUDA_CHECK(cudaMemset(received, 0, NUM_ELEMS * sizeof(int)));
        CUDA_CHECK(cudaMemset(ready, 0, MAX_WARPS * sizeof(int)));
        // 关键屏障！保证 PE 2 把自己的 received/ready 清零完毕后，PE 1 才可能往里写数据/信号
        nvshmem_barrier_all();

        void *args[] = {&received, &ready, &errors};  // 注意：每一项是 host 上指针变量的地址
        int status =
            nvshmemx_collective_launch(reinterpret_cast<const void *>(test_fence_scope<WARP>),
                                       dim3(1), block, args, 0, nullptr);
        if (status != NVSHMEMX_SUCCESS) {
            fprintf(stderr, "[PE %d] FAIL: collective launch returned %d\n", nvshmem_my_pe(), status);
            nvshmem_global_exit(EXIT_FAILURE);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        nvshmem_barrier_all();  // 等所有 PE 的 fence kernel 全部完成，再进入下一种 block 配置
    }

    int smem_size = nvshmemx_ask_smem(NVSHMEMX_SMEM_BARRIERS_ONLY);
    for (bool use_fence : {false, true}) {
        CUDA_CHECK(cudaMemset(received, 0, NUM_ELEMS * sizeof(int)));
        CUDA_CHECK(cudaMemset(ready, 0, MAX_WARPS * sizeof(int)));
        test_tma_scope<WARP>
            <<<1, dim3(8, 4, 4), smem_size>>>(received, ready, errors, smem_size, use_fence);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    nvshmem_barrier_all();
}
```

`main` 函数非常直观：分配 `source[1024]`、`received[1024]`、`ready[4]` 三个对称数组与普通设备计数 `errors`；初始化 `source[i] = mype * 1024 + i + 1` 并拷到设备；先后跑 `run_scope_tests<false>`（block 版）、`run_scope_tests<true>`（warp 版）和 `test_warp_isolation`；最后把 `errors` 拷回 host 打印 `PASS/FAIL` 并集体释放退出。

> **一个容易踩的 CUDA 异步细节**：`cudaMemset` 对大块内存或某些情形可能是异步的，不过对设备内存本身在默认 stream（`nullptr`）上还是保证先于同一 stream 的后续任务；如果把清零放到非默认 stream 上并紧接 `nvshmem_barrier_all()`（host 屏障），就必须先 `cudaStreamSynchronize` 确认清零完成再进 host 屏障，或者直接改用 `nvshmemx_barrier_all_on_stream(stream)`，否则慢的 PE 还没清零完，快的 PE 就已经把新数据写进来了！详见 [CUDA 初始化与 NVSHMEM 操作的顺序](https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html#implicitly-asynchronous-cudamemcpy)。

---

## 四、CUDA 与 NVSHMEM 的执行模型：Stream、死锁与协作发射

### 1. 三种调用形态：Host、Device 与 On-Stream

| 调用形态 | 代表 API | 谁发起，排在哪里 | 什么时候算完成 |
| --- | --- | --- | --- |
| **Host API** | `nvshmem_quiet()`、`nvshmem_barrier_all()` | CPU 线程直接进库执行 | 函数返回时，CPU 侧发起的对应操作已经完成 |
| **Device API** | `nvshmem_int_p(...)`、`nvshmem_quiet()` | GPU 线程在 kernel 内执行 | 取决于具体原语；跨线程/跨 PE 通常还要结合 `fence`/`quiet`/`wait` |
| **On-Stream API** | `nvshmemx_quiet_on_stream(stream)`、`nvshmemx_barrier_all_on_stream(stream)`、`nvshmemx_sync_all_on_stream(stream)` | CPU 把完成/屏障任务**异步塞进指定 CUDA stream** | CPU 返回只代表“已入队”；轮到 stream 里那个节点执行完时，后续排在它后面的 kernel/memcpy 才动 |

```cpp
void nvshmemx_quiet_on_stream(cudaStream_t stream);
void nvshmemx_barrier_all_on_stream(cudaStream_t stream);
void nvshmemx_sync_all_on_stream(cudaStream_t stream);
```

Stream 的关键用法是**拼流水线**：

- **同一 stream 内**：顺次发射 `[发起 get_nbi 的 kernel] → nvshmemx_quiet_on_stream(s) → [消费结果的 kernel]`。Stream 的 FIFO 顺序保证了 `quiet` 看见所有已发射的请求，而消费者等到本地结果写好才启动。
- **跨 stream 协作**：如果消费者在 stream B，必须在 stream A 的 `quiet_on_stream`（或 `barrier_all_on_stream`）之后 `cudaEventRecord`，再让 stream B `cudaStreamWaitEvent`。如果把 event 录在只发起写操作的 kernel 后面，消费者继承到的只是“kernel 发完请求了”，而不是“数据到齐了”。
- **跨 PE 配合**：正如 [[nvshmem-ring-shift|Ring Shift]] 在发送 kernel 和 `cudaMemcpyAsync` 之间塞了一道 `nvshmemx_barrier_all_on_stream(stream)`，一条 stream 保证了本地顺序，barrier 保证了前驱已经写完。详见 [NVSHMEM 与 CUDA 的任务提交](https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html#work-submission-in-cuda)。

### 2. 双 stream 为什么会死锁？

假设你写了这样一段代码，想让“发送”和“接收”并发跑：

- **Stream A** 提交 `wait_kernel`：死等对面发来信号。
- **Stream B** 提交 `send_kernel`：给对面发数据和信号。

如果两个 PE 都**先调度了 `wait_kernel`**：
1. `wait_kernel` 在 GPU 上占满了 SM 资源（thread / register / shared memory）不肯退出。
2. `send_kernel` 排不上硬件队列，或者拿不到 SM 资源而无法启动。
3. 两边都在死等对方先发信号——**经典双向死锁**。更隐蔽的是，即使资源足够，CUDA 运行时在法律上是**允许**把不同 stream 的独立任务按任意顺序串行化的，它只认显式的 stream/event 依赖，看不见跨 PE 的 NVSHMEM 信号依赖！

**解法很简单**：保证**发出信号所需的工作一定排在等待前面**——要么把发送放在同一条 stream 的前面，要么用 event 强制让等待方晚于发送工作启动。详见 [CUDA 的执行模型](https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html#the-cuda-abstract-machine) · [等待中的 kernel 与循环依赖](https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html#nonlocal-operations-and-the-cuda-execution-model)。

### 3. 什么时候必须用 `nvshmemx_collective_launch`？

经验法则非常简单：

- 如果 kernel 里**只做单边读写**（如 `simple_shift` 只有 `nvshmem_int_p`，或者 `test_quiet_scope` 只有 `get_nbi + quiet`），且集合屏障放在 kernel 外面，用普通 `<<<grid, block, smem, stream>>>` 即可。
- 只要 kernel 内部**存在阻塞等待对端信号（`wait_until`）或调用了设备端集合操作（`nvshmem_barrier_all()` 等）**，就应该改用协作发射 `nvshmemx_collective_launch`。

```cpp
int nvshmemx_collective_launch(const void *func, dim3 gridDims, dim3 blockDims,
                               void **args, size_t sharedMem, cudaStream_t stream);
int nvshmemx_collective_launch_query_gridsize(const void *func, dim3 blockDims,
                                              void **args, size_t sharedMem, int *gridsize);
```

| 参数 | 含义 |
| --- | --- |
| `func` | 要发射的 GPU kernel 指针。 |
| `gridDims`、`blockDims` | 网格和线程块维度；`gridDims` 传 `dim3(0, 0, 0)` 时，库会自动按当前 GPU 上限配满网格。 |
| `args` | 实参地址数组——每一项是**host 上保存该实参的变量的指针**（如 `&received`）。 |
| `sharedMem` | 每个 block 申请的动态共享内存字节数。 |
| `stream` | 本次发射接入的本地 CUDA stream（库内部用事件把实际发射串进该 stream 的前后顺序，见 `src/device/launch/collective_launch.cpp`）。 |
| `gridsize` | 查询接口的输出参数，返回给定 `blockDims` 和 `sharedMem` 下当前 GPU 可同时驻留的最大 block 总数。 |

两个接口均在 host 调用，成功返回 `0`。[官方通信模型](https://docs.nvidia.com/nvshmem/api/latest/using.html#communication-model) 与 [协作发射契约](https://docs.nvidia.com/nvshmem/api/latest/api/launch.html#nvshmemx-collective-launch) 强调了**两层独立责任**：

1. **单卡内部同驻（`collective_launch` 负责）**：确保本卡上的所有 block 能同时驻留 SM，避免部分 block 没排上去而跟已经上去的 block 死锁；因此显式指定 `gridDims` 时不能超过 `query_gridsize` 查到的上限。
2. **跨 PE 协议不形成环（程序员负责）**：`collective_launch` 并不替你消除算法逻辑上的死锁。下表是最低限度的配对原则：

| Kernel 内的操作 | 必须满足的参与条件 |
| --- | --- |
| 等待某个对端信号 | 接收方启动等待代码的同时，发送方必须有不被阻塞、能推进到发送信号的执行路径。 |
| `nvshmem_barrier_all()` | 作业中**全部 PE** 都必须发射并执行到对应的屏障，且顺序一致。 |
| 指定 `team` 的集合操作 | 该 `team` 的所有成员都要参与；同一 PE 内需按接口要求（单线程 / warp / block）对齐调用粒度。 |

比如在前面的 `test_fence_scope` 中，每个 PE 都是**先发后等**，所以环路不会卡死；如果把所有 PE 都改成“先等前驱通知再给后继发送”，即便用了 `collective_launch` 照样全体死锁。

---

## 五、Signal/Wait：把“写数据 + 发通知”焊在一起

前面用 `put` + `fence` + `p` 手工拼出了“数据到了再通知”。这种模式太常用了，所以 NVSHMEM 直接把它合成了一个原子化的信号接口：**Put-with-Signal**。

### 1. 发送侧：`put_signal` 与 `put_signal_nbi`

```cpp
__device__ void nvshmem_int_put_signal(int *dest, const int *source, size_t nelems,
                                       uint64_t *sig_addr, uint64_t signal, int sig_op, int pe);
__device__ void nvshmem_int_put_signal_nbi(int *dest, const int *source, size_t nelems,
                                           uint64_t *sig_addr, uint64_t signal, int sig_op, int pe);
```

| 参数 | 含义 |
| --- | --- |
| `dest` | 发起方本地对称地址，定位接收方 `pe` 上的**数据缓冲区**。 |
| `source`、`nelems` | 发起方本地数据源及其 `int` 元素个数。 |
| `sig_addr` | 发起方本地对称地址，定位接收方 `pe` 上的 **`uint64_t` 信号字**（与数据区独立存放）。 |
| `signal`、`sig_op` | 信号值与更新方式：`NVSHMEM_SIGNAL_SET`（原子覆盖设为 `signal`）或 `NVSHMEM_SIGNAL_ADD`（原子加上 `signal`）。 |
| `pe` | 接收数据和信号的全局 PE 编号。 |

一次调用干两件事：**先保证 `dest[0..nelems-1]` 交付给目标 PE，再按 `sig_op` 更新目标 PE 的 `sig_addr`**。
- 阻塞版返回时，本地 `source` 已经读完可复用；`_nbi` 版同样把完成点留给 `quiet`。
- 注意保证范围：信号到达**只担保本次调用自己携带的那段 `dest` 数据**已经到位。如果在它之前还有别的独立 `put`，那些独立的写入仍需要你另外安排顺序或完成点。详见 [put-with-signal](https://docs.nvidia.com/nvshmem/api/latest/gen/api/signal.html#nvshmem-put-signal) · [非阻塞版本](https://docs.nvidia.com/nvshmem/api/latest/gen/api/signal.html#nvshmem-put-signal-nbi)。

### 2. 接收侧与单独发信号：`wait_until`、`test` 与 `signal_op`

```cpp
__device__ uint64_t nvshmem_signal_wait_until(uint64_t *sig_addr, int cmp, uint64_t cmp_val);
__device__ void nvshmem_uint64_wait_until(uint64_t *ivar, int cmp, uint64_t cmp_value);
__device__ int nvshmem_uint64_test(uint64_t *ivar, int cmp, uint64_t cmp_value);
__device__ void nvshmemx_signal_op(uint64_t *sig_addr, uint64_t signal, int sig_op, int pe);
```

前三个接口都只看**当前 PE 自己本地对称内存里的变量**（所以不需要 `pe` 参数），最后一个用来单独向远端发信号（所以带 `pe`）：

| 接口 | 行为与返回值 |
| --- | --- |
| `nvshmem_signal_wait_until` | 阻塞等待本地 `*sig_addr` 满足 `cmp` 比较条件（如 `NVSHMEM_CMP_EQ`、`NVSHMEM_CMP_GE`），**返回满足时的信号值**。 |
| `nvshmem_uint64_wait_until` | 通用的对称整数阻塞等待，返回 `void`（`put_signal.cu` 使用这一形式）。 |
| `nvshmem_uint64_test` | 非阻塞试探一次：条件成立返回 `1`（可进入消费逻辑），否则立刻返回 `0`（可先去干别的活）。 |
| `nvshmemx_signal_op` | 只更新远端信号字（不带数据），常用于消费者读完后向生产者回发 **ACK（消费确认）**。 |

详见 [点对点同步](https://docs.nvidia.com/nvshmem/api/latest/gen/api/sync.html) · [单独更新信号](https://docs.nvidia.com/nvshmem/api/latest/gen/api/signal.html#nvshmemx-signal-op)。

### 3. 对照仓库里的两个通知范例

仓库中正好有“手写顺序版”和“融合信号版”的对照：

- **手写顺序版（`examples/ring-bcast.cu`）**：
  PE 0 作为 `root` 先把自己的 `psync` 设为 `1`；其余 PE 阻塞在 `nvshmem_signal_wait_until(psync, NVSHMEM_CMP_NE, 0)`；收到后（除了最后一个 PE）用三连招向后继接力转发，最后重置 `*psync = 0`：
  ```cpp
  nvshmem_int_put(data, data, nelem, peer);
  nvshmem_fence();
  nvshmemx_signal_op(psync, 1, NVSHMEM_SIGNAL_SET, peer);
  ```
  Host 侧则用同一条 stream 上的 `barrier_all_on_stream → collective_launch → barrier_all_on_stream → cudaMemcpyAsync` 串起头尾。

- **融合信号版（`test/device/pt-to-pt/put_signal.cu`）**：
  在 `DEFINE_SIGNAL_PUT_SIZE` 宏生成的测试中，直接用一次 `put_signal` 替代上面的三行：PE 0 把 `source` 连同 `signal = 1` 发给 PE 1，其余 PE 等本地 `sig_addr == 1` 后接力把自己的 `target` 往下传，绕环一圈回到 PE 0。测试分别验证了 `NVSHMEM_SIGNAL_SET` 和 `NVSHMEM_SIGNAL_ADD`（每次跑之前都会清零信号，保证每个槽一轮只收一次更新）。

---

## 六、实战设计：从一轮通知升级到“多轮双缓冲”

单轮测试在结束前每个槽只写一次，信号从 `0` 变 `1` 就完了。一旦进入真实的多轮流水线，直接复用同一个 `0/1` 布尔 flag 会立刻翻车。

### 1. 为什么不能复用单个 `0/1` flag？

假设 PE 0 连续往同一个接收槽发数据，PE 1 每次读完后自己把 flag 清成 `0`：

| 时刻 | 发生的事 | 后果 |
| --- | --- | --- |
| 1 | 第 1 轮数据到达，PE 0 把 `flag` 设为 `1`。 | 正常 |
| 2 | PE 1 看到 `1`，读完第 1 轮数据，准备清零（还没写出 `0`）。 | 隐患出现 |
| 3 | PE 0 跑得快，把第 2 轮数据写进同一块槽，并再次把 `flag` 设为 `1`。 | 若 PE 1 此时还在读第 1 轮，数据直接写花！ |
| 4 | PE 1 终于执行完“为第 1 轮清零”，把 `flag` 覆写成 `0`。 | **第 2 轮的到达信号被吞掉了**，PE 1 下轮死等！ |

这个例子一次性暴露了两个问题：
1. **信号会被覆盖**：用布尔值 `0/1` 没法区分“第 1 轮的 1”和“第 2 轮的 1”，且两边同时写同一个变量必然竞态。→ **解药：改用单调递增的轮次号 `r = 1, 2, 3, ...`，只由生产者写 `ready`，绝不由消费者去清零。**
2. **槽位会被写花**：消费者还没读完第 1 轮，生产者不知道什么时候可以安全覆盖同一个槽。→ **解药：引入双缓冲（2 个槽交替使用）+ 独立的消费确认信号 `ack`。**

### 2. 双缓冲协议设计（`ready` 前向通知 + `ack` 反向归还）

在两侧以相同顺序分配三个对称数组（初始化全清零并 barrier 就绪）：

| 对称对象 | 谁实际读取/等待它 | 谁写入它 | 含义 |
| --- | --- | --- | --- |
| `inbox[2][N]` | PE 1（消费者）读取 | PE 0（生产者）用 `put_signal` 写入 | 两个等长接收槽，存放第 `r` 轮数据 |
| `ready[2]`（`uint64_t`） | PE 1 本地等待 `ready[s] >= r` | PE 0 用 `put_signal(..., SET)` 写入 `r` | 到达信号：PE 1 的槽 `s` 已收到第 `r` 轮数据 |
| `ack[2]`（`uint64_t`） | PE 0 本地等待 `ack[s] >= r - 2` | PE 1 读完后用 `signal_op(..., SET)` 写入 `r` | 归还确认：PE 1 已读完槽 `s` 上的第 `r` 轮，槽位可复用 |

令轮次 `r` 从 `1` 开始递增，槽号为 `s = (r - 1) % 2`（第 1 轮用槽 0，第 2 轮用槽 1，第 3 轮回到槽 0……）：

```mermaid
flowchart LR
    A["PE 0 取得空槽 s<br>(r ≥ 3 时等 ack[s] ≥ r-2)"] --> B["PE 0 调用 put_signal<br>写 PE 1 的 inbox[s] 与 ready[s] = r"]
    B --> C["PE 1 等本地 ready[s] ≥ r<br>随后读取 inbox[s]"]
    C --> D["PE 1 全部读完后<br>signal_op 更新 PE 0 的 ack[s] = r"]
    D -.->|"允许写第 r+2 轮"| A
```

把两个 PE 的核心执行流写成伪代码（在 `nvshmemx_collective_launch` 启动的 kernel 中分别运行）：

```cpp
// === 生产者（PE 0）===
for (uint64_t r = 1; r <= TOTAL_ROUNDS; r++) {
    int s = (r - 1) % 2;

    // 1. 取得接收槽使用权：前两轮（r=1, 2）直接用初始空槽；
    //    从第 3 轮起，同一个槽上一次装的是第 r-2 轮，必须确认 PE 1 已经读完它
    if (r > 2) {
        nvshmem_signal_wait_until(ack + s, NVSHMEM_CMP_GE, r - 2);
    }

    // 2. 准备本地发送源 src_buf（因为下面用阻塞 put_signal，返回后下轮即可复用 src_buf）
    prepare_data(src_buf, r);

    // 3. 数据 + 轮次号一次性发出（写入 PE 1 的 inbox[s] 和 ready[s]）
    nvshmem_int_put_signal(inbox + s * N, src_buf, N,
                           ready + s, r, NVSHMEM_SIGNAL_SET, /*pe=*/1);
}
// 结束收尾：等最后用过的槽收到消费确认（若需随后复用或校验）

// === 消费者（PE 1）===
for (uint64_t r = 1; r <= TOTAL_ROUNDS; r++) {
    int s = (r - 1) % 2;

    // 1. 等待 PE 0 把第 r 轮的数据与到达信号写进本 PE 的第 s 号槽
    nvshmem_signal_wait_until(ready + s, NVSHMEM_CMP_GE, r);

    // 2. 安全消费本地数据
    consume_data(inbox + s * N, r);

    // 3. 若是多核/多线程组消费，必须先组内同步，确保所有线程都读完了 inbox[s]！
    //    然后再由代表线程向 PE 0 的 ack[s] 写入轮次号 r，归还槽位
    nvshmemx_signal_op(ack + s, r, NVSHMEM_SIGNAL_SET, /*pe=*/0);
}
```

对照一下前几轮 PE 0 覆盖槽位前的等待条件：

| 即将发送的轮次 `r` | 使用槽 `s` | 覆盖前 PE 0 要等待的条件 | 为什么安全 |
| --- | --- | --- | --- |
| `1` | `0` | 无需等待 | 初始空槽 |
| `2` | `1` | 无需等待 | 初始空槽 |
| `3` | `0` | `ack[0] >= 1` | 证明 PE 1 已收到并**彻底读完**槽 0 上的第 1 轮 |
| `4` | `1` | `ack[1] >= 2` | 证明 PE 1 已收到并**彻底读完**槽 1 上的第 2 轮 |
| `5` | `0` | `ack[0] >= 3` | 证明 PE 1 已收到并**彻底读完**槽 0 上的第 3 轮 |

### 3. 总结验收：覆盖任意缓冲区前，检查哪两件事？

到这里，整个多轮双缓冲协议的两侧内存安全性可以浓缩成两条极简的检查准则：

1. **什么时候可以覆盖“我自己的发送源 `src_buf`”？**
   只需确认通信已经读完了我的本地源。使用阻塞版 `put_signal` 时，**函数返回即安全**；若换用 `_nbi` 版本 `put_signal_nbi`，则必须等发起侧调完 **`quiet`** 返回后才能改写 `src_buf`。
2. **什么时候可以覆盖“对端的接收槽 `inbox[s]`”？**
   必须确认接收方**不仅收到了旧数据，而且已经全部读完**。在本协议中，就是等对端在全部读取完成后回传的 **`ack[s] >= r - 2`**。

协议结束时，等待最后一两轮的 `ack` 收齐，各发起方用 `quiet` 完成在途 GPU 通信，Host 等 GPU 工作结束并通过集体屏障后再 `nvshmem_free` 释放所有对称对象。
