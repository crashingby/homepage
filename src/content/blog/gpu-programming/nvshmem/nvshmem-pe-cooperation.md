---
title: NVSHMEM（六）：PE 协同工作、远端原子与 Halo Exchange
date: 2026-11-23
tags: [NVSHMEM, CUDA, Team, 集合通信, 远端原子, Halo Exchange]
summary: 用四个 PE 推演子组归约与集合匹配，用远端原子分配静态任务，再从源码中的环形归约走到三版一维 Halo Exchange。
---

# NVSHMEM（六）：PE 协同工作、远端原子与 Halo Exchange

四个 PE 一起工作时，可以让两组各自归约，让空闲的 PE 从同一计数器领取任务，也可以让每个 PE 只交换邻居的边界数据。三种方式分别依赖**集合调用匹配、单个地址上的原子更新、数据到达与缓冲区归还**。前一篇的完成条件和 Signal/Wait 会在这些例子里反复用到。 [[nvshmem-rma|上一篇：通信顺序与 Signal/Wait]]

## 一、Team 决定谁一起执行集合操作

### 创建子组与转换编号

设 world 有四个 PE，拆成偶数组 `{0, 2}` 和奇数组 `{1, 3}`。PE 2 的 world rank 是 2，在偶数组里的 team rank 是 1。同一个 PE 的数据留在原来的设备上，变化的是参与者集合及其编号。**集合通信的 root 和分段下标采用 team rank。本文用到的 put 和远端原子的 `pe` 采用 world rank。**

```cpp
int nvshmem_team_split_strided(nvshmem_team_t parent_team, int PE_start,
                               int PE_stride, int PE_size,
                               const nvshmem_team_config_t *config, long config_mask,
                               nvshmem_team_t *new_team);
__host__ __device__ int nvshmem_team_my_pe(nvshmem_team_t team);
__host__ __device__ int nvshmem_team_n_pes(nvshmem_team_t team);
__host__ __device__ int nvshmem_team_translate_pe(nvshmem_team_t src_team, int src_pe,
                                                 nvshmem_team_t dest_team);
void nvshmem_team_destroy(nvshmem_team_t team);
```

- **创建。** `parent_team` 确定参与这次创建的所有 PE。按父组编号选取 `PE_start + i * PE_stride`，其中 `i` 从 0 到 `PE_size - 1`，也是新组编号。所选编号须在父组范围内。这里所有 world PE 都先调用一次 `(start=0, stride=2, size=2)`，再调用一次 `(start=1, stride=2, size=2)`。其余参数传 `nullptr, 0, &team`，表示采用默认配置，并把结果写入本地句柄变量。成功返回 0。父组里未被选中的 PE 同样返回 0，得到 `NVSHMEM_TEAM_INVALID`。
- **查询与转换。** `team_my_pe(team)` 取调用者组内编号，`team_n_pes(team)` 取成员数。`translate_pe(src_team, src_pe, dest_team)` 先在源组按编号找到成员，再查它在目标组的编号。PE 0 和 PE 2 都能把偶数组的 rank 1 翻译为 world rank 2。若目标组缺少该成员，返回 `-1`。传 world 作为源组可以反向转换。
- **销毁。** 各成员等使用该句柄的 host、kernel 或 stream 工作完成后，集合调用 `nvshmem_team_destroy(team)`。它返回 `void`，该应用创建的 team 随即失效。预定义 team 随库管理。对称缓冲区按它原来的分配范围释放，应用仍须安排全体 PE 参与 `nvshmem_free`。 [Team Management](https://docs.nvidia.com/nvshmem/api/latest/gen/api/teams.html)

源代码可以从三处对照。`test/host/team/shmem_team_translate_2.cpp` 分别以步长 2 和 3 建组，检查组间翻译。`shmem_team_dup.cpp` 用步长 1 创建成员相同的新 team，再在各个新句柄上做归约。`shmem_team_split_2d.cpp` 把父组划成行组和列组，检查各组成员映射回父组和 world 的编号。由此可以把**组的成员列表**和**本次集合操作使用的 team 句柄**分别看清。

### 同一组输入可以怎样交换

```cpp
__host__ __device__ int nvshmem_int_broadcast(nvshmem_team_t team, int *dest,
                                             const int *src, size_t nelem, int PE_root);
__host__ __device__ int nvshmem_int_sum_reduce(nvshmem_team_t team, int *dest,
                                              const int *src, size_t nreduce);
__host__ __device__ int nvshmem_int_fcollect(nvshmem_team_t team, int *dest,
                                            const int *src, size_t nelem);
__host__ __device__ int nvshmem_int_alltoall(nvshmem_team_t team, int *dest,
                                            const int *src, size_t nelems);
```

每个成员传入自己的 `src` 和 `dest`，它们分别指向对应的对称对象。本例采用分开的输入、输出分配，先让源就绪、目标可写，再发起集合操作。成功返回 0 后，本地结果可读，本次调用用到的本地源可复用。此时其他成员可能仍在返回途中。用 on-stream 版本时，这个保证落在 stream 中操作完成的位置，host 返回对应提交完成。 [Collective Communication](https://docs.nvidia.com/nvshmem/api/latest/gen/api/collectives.html)

| 操作 | 计数含义与本地容量 | 每个 PE 得到什么 |
| --- | --- | --- |
| Broadcast | `nelem=L`。源和目标各准备 $L$ 个元素，`PE_root` 是 team rank。 | 所有成员的目标都得到 root 的源。偶数组的 root 取 1 时，数据来自 world PE 2。 |
| Sum reduction | `nreduce=L`。每个源、目标各有 $L$ 个元素。 | 各成员都得到按同一下标相加的 $L$ 个结果。 |
| Fcollect | `nelem=L` 是每个成员贡献的固定长度。源 $L$ 个，目标 $N L$ 个。 | 按组内发送者编号拼接。例如偶数组得到 `[PE0 的整段, PE2 的整段]`。 |
| Alltoall | `nelems=L` 是发给**每个**成员的长度。源和目标都分为 $N$ 段，各有 $N L$ 个元素，含本 PE 的段。 | 源按接收者分段，目标按发送者分段。发送者 $i$ 的 `src[j * L]` 段进入接收者 $j$ 的 `dest[i * L]` 段。 |

其中 $N$ 是 team 的成员数。以偶数组的 alltoall 为例，取 `L=1`，world PE 0 的源是 `[10, 12]`，PE 2 的源是 `[20, 22]`。结果分别是 PE 0 的 `[10, 20]` 与 PE 2 的 `[12, 22]`。看清这个例子里的「先按目的地分段，再按来源放回」，就能区分 alltoall 和把同一段送给全组的 fcollect。

### 集合调用按什么规则配对

每个 team 的成员按同一顺序进入各次集合调用，同一轮的操作、元素数及 root 等参数要相符。成员可以先后到达。先到的 GPU 线程组或 stream 工作要等本轮所需的其他成员推进。考虑偶数组上的错误顺序。

| PE | 第一次调用 | 第二次调用 |
| --- | --- | --- |
| world PE 0 | `sum_reduce(even, ...)` | `broadcast(even, ...)` |
| world PE 2 | `broadcast(even, ...)` | `sum_reduce(even, ...)` |

此时 PE 0 正等待 PE 2 参加归约，PE 2 正等待 PE 0 参加广播。各自把另一项排在后面，前面的调用就缺少匹配参与者。这违反集合调用的顺序契约，可能挂起。修正方式是让两者都先归约再广播，或都先广播再归约。 [Team-based collectives](https://docs.nvidia.com/nvshmem/api/latest/gen/api/collectives.html#team-based-collectives)

### GPU 内谁代表一个 PE

Team 决定**跨 PE 的参与者**，后缀决定**单个 PE 内由多少 CUDA 线程协作**。下面两种设备端接口的参数与 thread 版归约相同。

```cpp
__device__ int nvshmemx_int_sum_reduce_warp(nvshmem_team_t team, int *dest,
                                            const int *src, size_t nreduce);
__device__ int nvshmemx_int_sum_reduce_block(nvshmem_team_t team, int *dest,
                                             const int *src, size_t nreduce);
```

普通设备端版本由每个参与 PE 的一个线程代表。warp 版由一个 warp 的线程传入相同参数一起调用，block 版由一个 block 的线程一起调用。同一 PE 上，同一个 team 同时只能有一个集合调用实例。两个 CTA 同时对 `even` 发起归约，或两个 stream 让同一 team 的两次集合操作重叠，都违反这一约束。可以在同一 stream 串行提交，或者显式建立跨 stream 依赖。不同 team 可以分别推进，前提是参与方能够前进，且各操作的缓冲区访问和生命周期相容。含设备侧集合操作的 kernel 按前一篇的规则使用协作发射。 [集合调用的线程作用域](https://docs.nvidia.com/nvshmem/api/latest/gen/api/collectives.html#collective-operations-scopes-and-active-sets)

### 练习：两个子组各自归约

全体 PE 以相同顺序分配长度为 2 的对称 `src` 和 `dest`。各 PE 初始化 `src = [p+1, 10*(p+1)]`，其中 `p` 是全局编号。各自选择成功加入的子组，调用 `nvshmem_int_sum_reduce(team, dest, src, 2)`。

| world rank | team rank | 本地 `src[0..1]` | 本地 `dest[0..1]` |
| --- | --- | --- | --- |
| 0 | 偶数组 0 | `[1, 10]` | `[4, 40]` |
| 1 | 奇数组 0 | `[2, 20]` | `[6, 60]` |
| 2 | 偶数组 1 | `[3, 30]` | `[4, 40]` |
| 3 | 奇数组 1 | `[4, 40]` | `[6, 60]` |

每行代表一份本地输入和一份本地结果。取第 0 列时只累加同组成员，第 1 列独立进行同样的归约。可以先遮住结果列自己推演，再把偶数组的广播和归约顺序对调一次，指出哪两个成员在等待哪一项。

## 二、远端原子为多个 PE 分配任务

### 同一个计数器上发生了什么

AMO（Atomic Memory Operation，原子内存操作）在指定 PE 的对称对象上执行一次原子更新。下面采用 GPU 线程调用的形式，`dest` 是当前 PE 的本地对称地址，`pe` 是实际保存该对象的全局 PE 编号。 [Atomic Memory Operations](https://docs.nvidia.com/nvshmem/api/latest/gen/api/amo.html)

```cpp
__device__ int nvshmem_int_atomic_fetch_add(int *dest, int value, int pe);
__device__ void nvshmem_int_atomic_add(int *dest, int value, int pe);
__device__ int nvshmem_int_atomic_compare_swap(int *dest, int cond, int value, int pe);
```

- **Fetch-add** 原子地加上 `value`，将更新前的值返回给调用者。计数器从 0 起步、每次加 1 时，旧值就是下一份任务的编号。
- **Add** 同样原子地加上 `value`，返回 `void`。更新可能还在途中，想在发起侧确认完成时用对应执行侧的 `quiet` 等完成操作。
- **Compare-swap** 比较远端旧值与 `cond`，相等时写入 `value`，两种情况下都返回旧值。比如多个 PE 竞争 PE 0 上初值为 `-1` 的槽，各自提交全局编号，读到旧值 `-1` 的调用者取得该槽，其他调用者通过返回值看到先到者的编号。

互斥的范围是**同一位置、同一类型的 NVSHMEM 原子访问**，以及文档规定的同类型本地 wait/test 配合。运行期间用统一的访问方式更新计数器，普通 load/store 读写安排在原子使用阶段之前或之后。对计数器取得一个返回值，也只取得了关于这个计数器的结果，任务数据的发布仍有自己的依赖。 [原子性范围](https://docs.nvidia.com/nvshmem/api/latest/gen/mem-model.html#atomicity-guarantees)

源码里 `test/device/pt-to-pt/atomic_add.cu` 让每个 PE 对各 PE 的计数器累加。fetching 分支检查旧值的范围，最后通过屏障检查总和，把发起顺序留给运行时。`atomic_compare_swap.cu` 以右邻居为目标，使用匹配和不匹配的比较值，分别检查目标和返回的旧值。

### 静态任务领取器

设 PE 0 持有 6 条固定长度的任务记录，所有 PE 都以相同的对称分配顺序建立记录数组和 `next_job`。约定实际工作的记录和计数器都在 PE 0。PE 0 先写好这 6 条记录并将计数器置 0。等 GPU 上的准备工作完成，再由各 PE 共同通过准备屏障，之后才进入领取阶段。

1. 每个工作线程调用 `nvshmem_int_atomic_fetch_add(next_job, 1, 0)`。全部调用访问 PE 0 的同一计数器，因此旧值 0～5 各有一个领取者。哪个 PE 先领到哪个编号由实际到达顺序决定。
2. 若旧值小于 6，用它作记录下标，通过 blocking get 把 PE 0 的记录拉到本地缓冲区，返回后处理。旧值达到 6 时，当前领取者退出循环。最后的计数器允许大于 6，因为有线程会执行一次越过上界的领取。
3. 所有工作线程结束后再汇合、校验和释放。校验可为每个有效编号记录一份结果，比较是否六条都已处理且各处理一次。

**唯一编号来自计数器上的原子更新。Payload 已就绪来自领取前的准备阶段。** 如果 PE 0 将来想在领取阶段才补写任务 4，领取者即使得到唯一的 4，也要等任务 4 对应的发布条件。此前用过的「写入数据 → 通知 → 等待 → 读取」可以建立这条依赖。这里的任务集合一直保持只读，槽位复用、队列容量和终止检测留给动态队列。

多个 PE 同时打到 PE 0 的一个地址，会争用同一个原子计数器。可先用每 PE 一个领取者验证，任务很小的时候再比较按批领取。将增量改为 $B$，拿到旧值 $k$ 后处理区间 $[k, \min(k+B, 6))$。原子次数减少，最后一批可能不足 $B$ 个，负载均衡也会随批量变化。

## 三、`ring-reduce.cu` 怎样把归约拆成邻居通信

`examples/ring-reduce.cu` 用单边传输实现 sum allreduce。每个 PE 有对应的输入 `src` 和结果缓冲区 `dst`，后继为 `(mype + 1) % npes`。同一个 block 编号在各 PE 上处理相同下标范围，每个 block 再把自己的区间拆成多个 chunk。源码用 `chunk_size` 表示字节数，用 `chunk_elems = chunk_size / sizeof(int)` 表示一次发送的元素数。练习取能整分 block 和 chunk 的长度，使每个元素都落入循环中。

### 一段数据怎样绕环累加并回到各 PE

取四个 PE，只看一个 chunk 的某个元素，四份输入依次是 1、2、3、4。

| 阶段 | 本地工作 | 发送后的路径 |
| --- | --- | --- |
| 归约起步 | PE 0 直接发送自己的输入 1。 | PE 0 → PE 1。 |
| 归约推进 | PE 1 等待该 chunk 到达，加本地 2 得 3。PE 2 得 6，PE 3 得 10。 | PE 1 → PE 2 → PE 3 → PE 0。 |
| 广播 | PE 3 保留总和 10。PE 0 收到总和后沿后继继续传，PE 1 收到后转发，PE 2 接收。 | PE 0 → PE 1 → PE 2。 |

把这个步骤对应回 kernel。

1. **等待。** 从 PE 1 到最后一个 PE，各 block 的线程 0 等 `reduce_signals[chunk] == phase`，然后全 block 同步。随后各线程分担该 chunk 的逐元素加法，再同步一次，让负责发送的线程等本地累加结束。
2. **发送。** 线程 0 调用 `nvshmem_int_put_signal_nbi`，在后继的对应 `dst` 上落下数据，再更新后继的归约信号。PE 0 的源是 `src`，其他 PE 的源是累加后的 `dst`。发起方使用自己的对称地址和后继的 world rank。
3. **转发总和。** 广播阶段用独立的 `bcast_signals`，让收到部分和与收到最终和对应不同的等待条件。收到广播的中间 PE 等对应信号，再把更新后的 `dst` 用作下一跳的源。PE 0 要取得可转发的总和，则依赖末尾 PE 送回归约结果。

### 对照源码核对 PE 0 的等待点

当前源码的广播循环让 `mype >= 1 && mype < npes - 1` 的 PE 等 `bcast_signals[chunk]`。PE 0 直接用 `dst` 发起向 PE 1 的发送。以四个 PE 为例，如果 PE 0 比 PE 3 更早推进到这里，它可能在最终和写入前就开始读取该 chunk。应在 PE 0 的这个读取点先等自己的 `reduce_signals[chunk] == phase`。kernel 后的屏障保证阶段结束再校验，广播发起前的读依赖这个 kernel 内部的等待。

可把 PE 0 每个 chunk 的发送前等待补入**设计推演**，然后逐段检查中间 PE 的 `dst` 何时能被广播覆盖。在正确的路径里，最终和沿环返回之前，每个中间 PE 的该 chunk 部分和都已经被后继接收，经过这个因果链后才重新写它。同一轮要分开保存各 block、各 chunk 和归约、广播两类信号。host 每次发射前递增 `phase`，协作发射后在同一 stream 接全局 barrier，使本次通信结束再进入下一轮或读回结果。源码初始化每个 PE 的 `src[i] = i`，期望值是 `i * npes`。

## 四、综合练习：一维 stencil 的 Halo Exchange

### 数据归谁，谁需要它

这是本文设计的练习。用四个 PE 切分长度为 16 的周期数组，每个 PE 持有连续 4 个元素，world PE $p$ 保存全局下标 $4p$ 到 $4p+3$。每轮从当前数组 `u` 计算下一轮数组 `v`，计算完再交换两者。公式取最容易校验的整数三点 stencil。

$$
v[i] = u[(i+15)\bmod 16] + u[i] + u[(i+1)\bmod 16]
$$

对某个 PE 的局部编号，位置 1 和 2 的输入都在本地。位置 0 要读左邻居上一轮的最右元素，位置 3 要读右邻居上一轮的最左元素。把这种为了计算边界而保存的邻居副本称为 **halo**。

| 本 PE 发送的值 | 存到谁的哪个槽 | 对方用来计算哪里 |
| --- | --- | --- |
| `u[0]` | 左邻居的 `halo_right`。 | 对方的局部位置 3。 |
| `u[3]` | 右邻居的 `halo_left`。 | 对方的局部位置 0。 |

PE 0 的左邻居是 PE 3，右邻居是 PE 1。它接收 PE 3 的全局下标 15 和 PE 1 的全局下标 4，自己的全局下标 0 和 3 则分别发给 PE 3 和 PE 1。各 PE 是本地四个元素的所有者，接收槽只保存计算所需的边界副本。

### 第一版用两个全局屏障

各 PE 建立两份对称数组供本地 `u/v` 交替使用，再分配一对对称接收槽。每轮按以下次序安排。

1. 从本轮的 `u` 发送两端边界，在发送 kernel 后将 on-stream 全局 barrier 排入各自的 stream。
2. 屏障完成后计算 `v`。内部从 `u` 读取，边界从相应的本地 halo 读取。
3. 计算 kernel 后再排一次全局屏障，使所有本轮消费者结束读取。随后交换 `u/v`，开始下一轮并复用同一对 halo。

第一道屏障为本轮的数据就绪提供条件，第二道屏障为下一轮覆盖接收槽提供条件。可以把内部位置的计算当作单独的步骤，下一版再提前这一步。

### 第二版用邻居通知与消费确认

接收槽仍然只有一对。给每个方向增加一个对称的 `uint64_t` 信号 `ready` 和一个 `ack`，分别记录入站到达轮次与出站消费轮次，初始值为 0。轮次 $r$ 从 1 开始。

- **发送前。** 发给某个邻居之前，若 $r>1$，在本地等该方向的 `ack >= r-1`。然后用 blocking put-with-signal 写邻居的 halo，通过 `NVSHMEM_SIGNAL_SET` 把对应的 `ready` 设为 $r$。
- **计算时。** 本轮内部位置可以先算。边界分别等本地 `ready_left >= r` 或 `ready_right >= r`，再读所需的 halo。算完这侧边界，用 `nvshmemx_signal_op` 向该 halo 的发送者回写 $r$，作为对其**出站方向**的消费确认。例如本地用过 `halo_left`，就给左邻居的 `ack_right` 发确认。每侧信号只有对应的邻居推进。 [Signaling Operations](https://docs.nvidia.com/nvshmem/api/latest/gen/api/signal.html)
- **进入下一轮。** 本地全部 `v` 写完后交换 `u/v`。可以由单个协作发射的 kernel 每轮先处理发送，再处理接收，初轮两侧都有空槽，后续等待的是已经发出的旧轮次。

本版把每轮两次全局汇合改为对应邻居、对应方向的等待。新增状态包括每侧的到达轮次和消费轮次。可以用 `test` 轮询两个 `ready`，先处理到达的一侧。发送者观察到旧轮次的消费确认后才重写该侧接收槽。作业准备和收尾仍走共同的初始化、完成和释放流程。

### 第三版用双缓冲重叠搬运和计算

每侧准备两份 halo，使用槽 `s = (r - 1) % 2`，将 `ready`、`ack` 一同按槽和方向索引。第 1、2 轮使用初始空槽，第 3 轮起复用同一方向的槽前等待该处的 `ack >= r-2`。这样上一轮还有一侧在读时，可以向另一组槽发下一轮数据，前提是该轮本地输入已经算好。

在每个 PE 上可以用一个协作发射的 block 推演这一轮。负责通信的线程确认两个出站槽可写，分别发起 `put_signal_nbi`。让组内线程先用只读的 `u` 计算 `v[1]` 和 `v[2]`。通信可能仍在进行。边界计算按方向等待本轮 `ready[s]`，完成读取后再回写对应的 `ack[s]`。本地换轮前，等待所有 `v` 的写入结束，并由发起侧确认非阻塞发送已完成，再让旧 `u` 进入可改写阶段。

```mermaid
flowchart LR
    A["等可复用的发送目标槽"] --> B["发起两侧 halo 传输"]
    B --> C["用本地 u 算内部"]
    B --> D["对应 halo 到达"]
    D --> E["计算该侧边界<br>最后一次读后发送 ack"]
    C --> F["本轮 v 计算完成"]
    E --> F
    F --> G["确认本地发送完成<br>交换 u 和 v"]
```

图中的两条路径可以交错推进。若由不同线程分别发起通信、计算、确认，先在本地建立写入与读取的顺序，再由代表线程发信号。跨 stream 实现同样要把共享数据的依赖显式排定，避免一个等待中的 kernel 占住发送所需资源。

本版增加第二组接收槽及对应的两个方向的轮次状态。相对上一版，每次发送等待的是同槽前两轮的归还，内部计算也可以插在非阻塞发送与完成之间。正确性需要保留两个完成条件。

- **本地源的生命周期。** 发送引用旧 `u`。在发起侧确认 `_nbi` 操作已经读完源后，才把这份存储交给后续写入。当前设计用 `quiet` 建立该完成点。
- **远端 halo 的生命周期。** 到达信号授权接收方开始读，同槽消费确认授权发送方覆盖。两侧独立判断，某一方向的确认只归还那个方向和槽。

### 验收与单 GPU 参考

用单 GPU 上长度为 16 的两份数组做参考。取初值 `u[i] = i`，同样按周期公式读旧数组、写新数组，每轮交换。将多 PE 结果按 world rank 拼回全局布局，在相同轮次逐元素比较。手算第一轮可先核对这几个边界。

| 位置 | 参考值 | 用到的远端输入 |
| --- | --- | --- |
| PE 0 的局部 0 | $15+0+1=16$ | PE 3 的最右元素 15。 |
| PE 0 的局部 3 | $2+3+4=9$ | PE 1 的最左元素 4。 |
| PE 1 的局部 0 | $3+4+5=12$ | PE 0 的最右元素 3。 |
| PE 3 的局部 3 | $14+15+0=29$ | PE 0 的最左元素 0。 |

三版都跑至少五轮，覆盖槽 0、1 的首次使用和两者的再次使用。额外令一个 PE 的边界消费晚一些，检查其他 PE 仍遵守目标槽的归还条件。每次失败记录轮次、world rank、局部下标以及实际值和期望值。结束前收齐最后的消费确认和在途完成，等待本地 GPU 工作结束，再集体释放对称对象。

独立推演时，任选一个边界元素，说明它由谁持有、何时传到哪一侧、由哪个线程或任务读取，以及哪个完成或确认节点允许覆盖。对照单 GPU 的同一下标和同一轮结果，就能把这些依赖落实到可验证的数据上。
