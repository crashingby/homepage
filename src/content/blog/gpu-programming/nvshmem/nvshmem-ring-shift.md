---
title: NVSHMEM（四）：逐行读懂 Ring Shift
date: 2026-11-17
tags: [NVSHMEM, CUDA, Ring Shift, 单边通信, 同步]
summary: 串起 Ring Shift 的完整源码，理解 destination 在 CPU、本地 GPU 和远端寻址中的含义，逐步证明远端写入、结果回拷与 CPU 读取的先后关系，并推演不同 PE 数量、反向通信和数组版本。
---

# NVSHMEM（四）：逐行读懂 Ring Shift

[[nvshmem-program-lifecycle|第二篇]]建立了程序生命周期，[[nvshmem-symmetric-memory|第三篇]]解释了对称地址。这一篇重新阅读 `examples/dev-guide-ring.cu`，把 kernel 内的一次远端写入与 `main` 中的准备、同步、回拷和释放连接起来。

## 完整源码

下面完整保留仓库中的示例，包括版权声明、变量名和调用顺序。官方 [Using NVSHMEM](https://docs.nvidia.com/nvshmem/api/latest/using.html) 也使用这个程序说明环形通信。

```cpp
/*
 * Copyright (c) 2020, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdio.h>
#include <cuda.h>
#include <nvshmem.h>
#include <nvshmemx.h>

__global__ void simple_shift(int *destination) {
    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    int peer = (mype + 1) % npes;

    nvshmem_int_p(destination, mype, peer);
}

int main(void) {
    int mype_node, msg;
    cudaStream_t stream;

    nvshmem_init();
    mype_node = nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE);
    cudaSetDevice(mype_node);
    cudaStreamCreate(&stream);

    int *destination = (int *)nvshmem_malloc(sizeof(int));

    simple_shift<<<1, 1, 0, stream>>>(destination);
    nvshmemx_barrier_all_on_stream(stream);
    cudaMemcpyAsync(&msg, destination, sizeof(int), cudaMemcpyDeviceToHost, stream);

    cudaStreamSynchronize(stream);
    printf("%d: received message %d\n", nvshmem_my_pe(), msg);

    nvshmem_free(destination);
    nvshmem_finalize();
    return 0;
}
```

本文按各项初始化、分配与 CUDA 操作成功的路径推演，采用一 PE 对应一张 GPU 的配置。原例用最少的代码展示通信流程；扩展为工程程序时，再补齐错误检查和应用 stream 的显式回收。

## `main` 前半段：每个 PE 建立自己的接收槽

启动器创建 $P$ 个进程，各进程都执行上面的 `main`。用 $p$ 表示当前 PE 的全局编号，范围为 $0$ 到 $P-1$。每个进程独立保存自己的局部变量：

| 变量 | 类型 | 本例中的职责 |
| --- | --- | --- |
| `mype_node` | `int` | 保存当前 PE 在本节点 team 内的编号，用于选择本地 GPU。 |
| `stream` | `cudaStream_t` | 保存本 PE 的执行队列句柄，承载通信 kernel、屏障和回拷。 |
| `destination` | `int *` | 保存本 PE 的 GPU 对称接收槽地址。 |
| `msg` | `int` | CPU 上的结果变量，保存从本地接收槽拷回的值。 |

### 初始化与设备准备

```cpp
nvshmem_init();
mype_node = nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE);
cudaSetDevice(mype_node);
cudaStreamCreate(&stream);
```

这几行依次建立 PE 身份、查询节点内编号、选定 GPU，并建立后续任务的本地顺序。这里沿用第二篇的设备分配前提：**节点内 PE 编号与进程可见的 GPU 编号相对应。** 如果启动环境为每个进程单独设置 GPU 可见性，设备选择需要采用该环境下的对应关系。

`mype_node` 服务于本节点的设备选择；kernel 稍后查询的 `mype` 服务于整个作业的通信寻址。例如，节点 A 放置 PE 0、1，节点 B 放置 PE 2、3，那么 PE 2 的全局编号是 2，节点内编号是 0。

### 对称分配建立一组对应的接收槽

```cpp
int *destination = (int *)nvshmem_malloc(sizeof(int));
```

所有 PE 都以相同顺序执行这次分配，参数均为 `sizeof(int)`。每个 PE 获得自己 GPU 上的一份存储；将 PE $p$ 的这一份接收槽记为 $R_p$。以至少两个 PE 的作业为例：

| PE | 自己持有的指针 | 指向的存储 | 本轮负责写入它的 PE |
| --- | --- | --- | --- |
| 0 | PE 0 的 `destination` | $R_0$ | PE $P-1$。 |
| 1 | PE 1 的 `destination` | $R_1$ | PE 0。 |
| $p$ | PE $p$ 的 `destination` | $R_p$ | PE $(p+P-1)\bmod P$。 |

正常的非零对称分配包含出口屏障。本地调用返回时，其他 PE 上的对应存储也已建立并可供访问，因此后面的 kernel 有了有效的远端目标。[Memory Management](https://docs.nvidia.com/nvshmem/api/latest/gen/api/memory.html#nvshmem-malloc-nvshmem-free-nvshmem-align) 明确规定了这项分配完成条件。

`nvshmem_malloc` 提供存储，接收槽的有效内容由随后的一次完整写入建立。本例发送的值直接来自 PE 编号，第一次读取接收槽安排在通信屏障之后，所以初始化流程到分配结束即可进入通信阶段。

如果以后添加“先将接收槽清零”的操作，就需要在**全体 PE 完成本地清零之后**再允许远端写入，避免某个较慢 PE 的清零覆盖已经到达的数据。分配完成与应用后续的数据初始化，是两个各自需要明确完成条件的节点。

## `destination` 在三个语境中的含义

`destination` 贯穿整个程序，理解它需要同时看**指针值由谁持有、存储属于谁、当前操作怎样解释地址**。

| 语境 | `destination` 的含义 | 本例如何使用 |
| --- | --- | --- |
| 当前 PE 的 CPU | `main` 中的指针变量，保存当前 GPU 的对称设备地址。 | 把地址作为 kernel 参数传入；把它作为设备到主机拷贝的源地址。 |
| 当前 PE 的 GPU | kernel 参数中的本地对称指针，指向当前 PE 的 $R_p$。 | 普通 GPU 解引用会访问 $R_p$；本例将这个地址交给 NVSHMEM 描述对应对象。 |
| 指定的目标 GPU | NVSHMEM 根据本地对称地址与 `peer`，定位目标 PE 上的对应接收槽 $R_{peer}$。 | `nvshmem_int_p` 把 `mype` 写入该接收槽；目标 PE 后续通过自己的 `destination` 读取它。 |

CPU 持有设备指针时，所保存的是一个地址值。数据通过回拷进入 CPU 的 `msg`；`&msg` 指向 CPU 结果存储，`destination` 指向 GPU 接收存储。

### 用 PE 2 写 PE 3 走一遍地址关系

假设有四个 PE，并为说明地址关系假设：

| 地址 | 所在地址空间 | 指向的对象 |
| --- | --- | --- |
| `0x30000000` | PE 2 的 GPU 地址空间。 | PE 2 的本地接收槽 $R_2$。 |
| `0x70000000` | PE 3 的 GPU 地址空间。 | PE 3 的本地接收槽 $R_3$。 |

PE 2 的 CPU 把自己的 `destination` 值 `0x30000000` 作为参数交给 kernel。该 kernel 算出 `mype = 2`、`peer = 3`，然后执行：

```cpp
nvshmem_int_p(destination, mype, peer);
```

这次调用的三个参数分别表达：

1. **对象位置**：本 PE 的 `destination`，即这次对称分配中的偏移 0。
2. **要写入的值**：整数 2。
3. **存储归属**：目标 PE 3。

运行时由“对应分配、偏移 0、PE 3”定位 $R_3$。PE 3 随后用自己的本地地址 `0x70000000` 访问这份存储。这里给出的远端地址用于解释存储关系，应用调用中提供的是 PE 2 自己的对称地址与 PE 编号。[Memory Model](https://docs.nvidia.com/nvshmem/api/latest/gen/mem-model.html#pointers-to-symmetric-objects) 将这种本地对称地址规定为远端操作的地址表达。

同一轮中，PE 2 自己的 $R_2$ 由 PE 1 写入，最终保存整数 1。于是，PE 2 的 `destination` 同时承担两个角色：**发送时标识远端对应对象，回拷时指向本地收到的数据。**

本例直接使用 `nvshmem_int_p` 完成寻址与传输。上一篇的 `nvshmem_ptr` 则用于取得直接访问远端对象的设备指针，供 GPU load/store 使用；它对应另一种访问路径。

## 逐行展开 `simple_shift`

`simple_shift` 借用一个指向 `int` 对称接收槽的设备指针，对应分配持续有效到远端写入和本地回拷结束。它的返回类型是 `void`，通信结果保存在目标 PE 的接收槽中。

```cpp
simple_shift<<<1, 1, 0, stream>>>(destination);
```

这个发射语句让每个 PE 用一个 block 中的一个 CUDA thread 执行 kernel。四个 PE 各有一次本地发射，也就有四个负责通信的 GPU 线程。它们各自的 `threadIdx.x` 都为 0，各自查询到的全局 PE 编号分别为 0、1、2、3。

### 查询当前 PE 与作业规模

```cpp
int mype = nvshmem_my_pe();
int npes = nvshmem_n_pes();
```

这两个接口也能在 GPU 线程中调用。本篇使用的 device 侧原型为：

```cpp
__device__ int nvshmem_my_pe(void);
__device__ int nvshmem_n_pes(void);
```

| 接口 | 参数 | 返回值在本例中的含义 |
| --- | --- | --- |
| `nvshmem_my_pe` | 无。 | `int`，当前线程所属 PE 的全局编号 $p$。 |
| `nvshmem_n_pes` | 无。 | `int`，本次作业的 PE 总数 $P$，所有 PE 查询到相同的值。 |

调用前，host 已完成设备选择和首次对称分配，设备侧 NVSHMEM 状态已经准备好。查询所得编号的范围与含义由 [PE 查询接口](https://docs.nvidia.com/nvshmem/api/latest/gen/api/setup.html#nvshmem-my-pe) 定义。

### 计算后继 PE

```cpp
int peer = (mype + 1) % npes;
```

用取余把编号连接成一个环：

$$
\operatorname{next}(p)=(p+1)\bmod P
$$

对于四个 PE，发送方向为 $0\to1\to2\to3\to0$。最后一个 PE 通过取余回到 PE 0；每个 PE 恰好有一个后继，也恰好有一个前驱。

### `nvshmem_int_p`：把一个整数写到指定 PE

**用途与原型**

把一个按值传入的 `int` 写入指定 PE 的对称对象。下面按 `src/include/c_api/nvshmem_api.h` 中的类型宏展开列出 `int` 版本，保留其 `const` 值参数：

```cpp
__host__ __device__ void nvshmem_int_p(int *dest, const int value, int pe);
```

该接口支持 host 与 device 调用；这里由 `simple_shift` 中的 GPU 线程调用。名称中的 `int` 表示数据类型，`p` 表示单元素 put。

**参数**

| 参数 | 类型 | 含义与约束 | 本例传入值 |
| --- | --- | --- | --- |
| `dest` | `int *` | 调用 PE 自己的本地对称地址，标识目标对象中的一个 `int` 位置。借用该存储的地址关系，对应分配在通信完成前保持有效。 | `destination`，对象内偏移为 0。 |
| `value` | `const int` | 按值传入的待发送整数，来源可以是 GPU 线程刚算出的值。 | `mype`，即发送者的全局 PE 编号。 |
| `pe` | `int` | 目标 PE 的全局编号，范围为 `0` 到 `npes - 1`，也可以选择当前 PE。 | `peer`，即环中的后继。 |

`dest` 指向的对应位置应满足 `int` 的容量与对齐要求。一次调用更新一个整数；本例在每个 PE 上恰好调用一次，每个接收槽也恰好有一个写入者。

**返回值与完成条件**

| 项目 | 含义 |
| --- | --- |
| 返回类型 `void` | 返回后，调用线程继续执行后续语句。 |
| 远端完成 | 数据可能在函数返回之后才到达目标；本例由后续 on-stream barrier 建立远端完成条件。 |
| 接收方参与方式 | 目标地址由发送者提供，数据写入已建立的对称接收槽；接收方在消费阶段通过屏障确认结果就绪。 |

这一接口的传输与返回语义见 [NVSHMEM_P](https://docs.nvidia.com/nvshmem/api/latest/gen/api/rma.html#nvshmem-p)。本例的同步由后续屏障统一承担，kernel 内部完成“查询身份 → 确定后继 → 发起写入”后即可结束。

## `main` 后半段：为收到的数据建立读取条件

```cpp
simple_shift<<<1, 1, 0, stream>>>(destination);
nvshmemx_barrier_all_on_stream(stream);
cudaMemcpyAsync(&msg, destination, sizeof(int), cudaMemcpyDeviceToHost, stream);
```

每个 PE 都向自己的同一条 stream 提交这三个节点。本地顺序是 **kernel → NVSHMEM 屏障 → 回拷**；中间的屏障把各 PE 的执行联系起来。

### on-stream barrier 的提交与完成

**原型**

```cpp
void nvshmemx_barrier_all_on_stream(cudaStream_t stream);
```

| 项目 | 含义 |
| --- | --- |
| `stream` 参数 | 本 PE 的 CUDA stream。本例与通信 kernel、结果回拷使用同一条 stream。 |
| 返回类型 `void` | host 调用返回表示屏障已提交，实际屏障按照 stream 顺序执行。 |
| 参与范围 | 全体 PE；各 PE 以一致的集合操作顺序参与对应屏障。 |
| 完成条件 | 全体 PE 到达对应屏障，并完成此前相关的 GPU 侧远端更新，使目标 PE 能读取收到的数据。 |
| 对后续任务的作用 | 同一 stream 中的回拷等到屏障完成后开始。 |

这里同时使用了两层契约：**stream 提供本地任务顺序，NVSHMEM barrier 提供跨 PE 的通信完成与同步。** 前者见 [NVSHMEM 与 CUDA 的任务提交语义](https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html#work-submission-in-cuda)，后者见 [全局 barrier 的完成语义](https://docs.nvidia.com/nvshmem/api/latest/gen/api/collectives.html#nvshmem-barrier-all)。

各 PE 持有各自的 stream 句柄。它们通过同一次 NVSHMEM 集合操作相互协调；句柄本身的数值在各进程中独立解释。

### 从本地接收槽交给 CPU

屏障之后的回拷读取**当前 PE 的** `destination`，把其中的一个整数写入当前进程的 `msg`。例如 PE 3 在屏障之后回拷 $R_3$，得到 PE 2 写入的整数 2。

随后执行：

```cpp
cudaStreamSynchronize(stream);
printf("%d: received message %d\n", nvshmem_my_pe(), msg);
```

stream 同步成功返回后，本地回拷已经结束，CPU 可以读取 `msg`。打印中的第一个数字表示**当前接收者**，第二个数字是**发送者写来的值**。

### 释放发生在最后一次访问之后

```cpp
nvshmem_free(destination);
nvshmem_finalize();
return 0;
```

进入这里时，跨 PE 写入已完成，本地回拷也已结束。各 PE 用自己的分配起始地址参与对称释放，随后集体结束 NVSHMEM 使用阶段，最后退出 `main`。

`msg` 已经保存了一份 CPU 上的结果，GPU 接收槽释放后，这份 CPU 结果仍可供后续逻辑使用。GPU 接收槽的生命周期覆盖的是**远端写入和本地回拷的全部访问阶段**。

## 读取发生在写入之后的依据

设当前接收者是 PE $q$，它的前驱是 PE $p=(q+P-1)\bmod P$。要说明 PE $q$ 的 CPU 为什么能读到 $p$，需要把发送方和接收方的执行放在一起看：

```mermaid
flowchart TB
    KP["发送方 PE p 的 kernel<br>向 Rq 发起写入，值为 p"] --> B["各 PE 在各自 stream 执行对应 barrier<br>全体参与，先前 GPU 远端更新完成"]
    KQ["接收方 PE q 的 kernel<br>向自己的后继发送 q"] --> B
    B --> C["PE q 的同一 stream 继续回拷<br>本地 Rq → CPU 的 msg"]
    C --> S["PE q 的 stream 同步成功返回"]
    S --> P["PE q 的 CPU 读取 msg<br>得到前驱编号 p"]
```

图中把各 PE 对应的屏障合画成一个协调节点。实际执行时，每个 PE 都在自己的 stream 中参与屏障；PE $q$ 从屏障继续执行时，写到它的 $R_q$ 中的数据已经就绪。

这条链可以逐步证明：

1. **找到唯一写入者。** 环中的前驱 PE $p$ 计算得到 `peer = q`，发送值为自己的编号 $p$，因此本轮写入关系是 $R_q\leftarrow p$。
2. **将发送操作放到屏障之前。** PE $p$ 的 kernel 排在它自己的 on-stream barrier 前面；该 PE 执行屏障时，这次写入已经发起。
3. **将远端写入完成放到读取之前。** 各 PE 参与对应屏障，屏障完成本轮相关更新；PE $q$ 的回拷排在本地屏障之后，因此读取的是已经更新的 $R_q$。
4. **将回拷完成交给 CPU。** PE $q$ 的 stream 同步成功返回后，`msg` 已经接收这次回拷的结果，接着执行的 `printf` 可以消费它。

得到最终关系：

$$
\boxed{\operatorname{msg}_q=(q+P-1)\bmod P}
$$

其中，**同一条本地 stream 上的 kernel 负责向后继发送，而回拷需要的是前驱写来的数据。** NVSHMEM 屏障正是这两条跨 PE 路径的连接点。

### 删掉屏障，会丢失哪条依赖

以四个 PE 中的 PE 3 为例，考虑一个允许各进程按不同速度推进的时序：

1. 所有 PE 已完成对称分配，接收槽均可访问。
2. PE 3 较早执行 kernel，将整数 3 发给 PE 0，然后完成自己的 kernel。
3. PE 2 的 kernel 此时仍在等待执行，写给 PE 3 的整数 2 尚未发出。
4. 如果 PE 3 直接回拷自己的接收槽，此次读取就会早于前驱写入。

这个时序中，PE 3 的本地 kernel 和回拷仍然严格按照 stream 顺序执行。缺少的是 **PE 2 写入 $R_3$ 完成 → PE 3 读取 $R_3$** 这条跨 PE 依赖。接收槽可能被过早读取，也可能在回拷时与远端写入发生冲突。

即使 CPU 随后等到这次回拷结束，等待确认的也只是已经发生的那次读取。将通信屏障放在回拷前面，才能约束读取发生的时机。

### 调整同步时，逐项保留完成条件

| 调整方式 | 需要检查的依赖 |
| --- | --- |
| 将 on-stream barrier 移到回拷之后。 | 回拷需要在远端更新完成之后开始；后置屏障的完成时机已经晚于这次读取。 |
| 把屏障或回拷放到另一条 stream。 | 为两条 stream 显式建立“通信 kernel → 屏障 → 回拷”的依赖。 |
| 只让一部分 PE 调用全局 barrier。 | 全局屏障需要全体 PE 参与；缺少成员时，对应集合操作的完成条件无法满足。 |
| 去掉 CPU 等待 stream 完成的步骤。 | 在 CPU 读取 `msg` 之前，仍需有明确的本地回拷完成依据。 |
| 提前释放 `destination`。 | 对应分配应持续有效到所有相关远端写入、本地回拷都结束。 |

原例的 `msg` 是普通 CPU 栈内存。CUDA 对涉及 pageable（可分页）主机内存的异步拷贝，允许调用表现为对 host 同步；因此，删去显式等待后，某些运行环境仍可能打印出正确值。这里保留 stream 同步，是让**回拷完成后再读取**成为明确的程序依赖。该行为边界见 [CUDA 拷贝同步语义](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)。

另一个需要区分的范围是 CPU 与 GPU 发起的通信。NVSHMEM 的完成与排序接口分别约束相应执行侧的操作；本例的写入来自 GPU，所以选择按 GPU stream 顺序执行的屏障。若改用普通 host 屏障，就要同时重新安排 GPU 通信完成与任务顺序，保持上面的整条依赖链。

## 练习：推演 1、2、4 个 PE

每次先写出发送目标，再反过来找本 PE 的写入者。发送值始终等于发送者的全局编号。

| PE 总数 | 当前 PE | 向谁发送自身编号 | 谁写入当前 PE 的接收槽 | 最终 `msg` |
| --- | --- | --- | --- | --- |
| 1 | 0 | PE 0。 | PE 0。 | 0 |
| 2 | 0 | PE 1。 | PE 1。 | 1 |
| 2 | 1 | PE 0。 | PE 0。 | 0 |
| 4 | 0 | PE 1。 | PE 3。 | 3 |
| 4 | 1 | PE 2。 | PE 0。 | 0 |
| 4 | 2 | PE 3。 | PE 1。 | 1 |
| 4 | 3 | PE 0。 | PE 2。 | 2 |

### 一个 PE：环退化为自身到自身

此时 `(0 + 1) % 1` 为 0，目标 PE 就是自己。`nvshmem_int_p` 通过相同的地址表达将整数 0 写到本地对应对象；屏障的参与集合只有 PE 0，后续仍按既定流程回拷和消费。

这里验证了 `pe` 参数也可以选择调用者自身，以及公式在 $P=1$ 时仍然成立。

### 两个 PE：双方交换编号

PE 0 把 0 写到 PE 1，PE 1 把 1 写到 PE 0。各 PE 在自己的接收槽中读到另一个 PE 的编号。

### 四个 PE：每个 PE 收到前驱编号

按 PE 编号整理，预期打印内容如下。这是逻辑推演的结果，实际输出行可以采用其他先后顺序：

```log
0: received message 3
1: received message 0
2: received message 1
3: received message 2
```

屏障约束的是通信与消费的阶段关系，各 CPU 在回拷结束后独立执行打印。验收时检查每行中的**接收者编号与接收值**。

## 练习：反转通信方向

让每个 PE 向编号减一的邻居发送，目标公式改为：

```cpp
int peer = (mype + npes - 1) % npes;
```

先加上 `npes`，使 PE 0 也能按同一个非负取余表达式绕回 PE $P-1$。发送值仍然是 `mype`，准备、同步、回拷和释放的逻辑保持相同。

此时发送关系与接收结果分别为：

$$
p\longrightarrow(p+P-1)\bmod P,
\qquad \operatorname{msg}_q=(q+1)\bmod P
$$

四个 PE 的结果为：

| 当前 PE | 发送目标 | 本地接收来源 | 最终 `msg` |
| --- | --- | --- | --- |
| 0 | PE 3。 | PE 1。 | 1 |
| 1 | PE 0。 | PE 2。 | 2 |
| 2 | PE 1。 | PE 3。 | 3 |
| 3 | PE 2。 | PE 0。 | 0 |

对一个 PE，自身仍然是目标；对两个 PE，两种方向都连接到另一个成员，因此结果也相同。使用四个 PE 推演，可以清楚地分辨方向变化。

## 练习：把一个整数扩展成数组

设每个 PE 接收 $L$ 个整数，取 $L=4$ 做手工推演，仍然沿原方向发送。让 PE $p$ 发出的第 $i$ 个值为：

$$
v_{p,i}=100p+i,\qquad 0\le i<L
$$

这个值同时编码发送者与元素下标，方便检查整段数据是否来自正确的 PE、是否落在正确的位置。

### 先确定存储、地址和执行顺序

| 设计项 | 数组版的安排 |
| --- | --- |
| 对称接收区 | 所有 PE 在对应分配中传入相同的 `L * sizeof(int)` 字节数，建立各自的 $R_p[0\ldots L-1]$。 |
| 发送值的来源 | 当前 GPU 根据 `mype` 和元素下标计算 $100p+i$。 |
| 远端元素地址 | 当前 PE 的 `destination + i` 与目标 `peer` 共同定位 $R_{peer}[i]$。 |
| 最初的线程安排 | 沿用每个 PE 一个 GPU 线程，在 kernel 中依次处理全部 $L$ 个元素。 |
| 传输方式 | 对每个元素使用已经学过的 `nvshmem_int_p`，参数分别为 `destination + i`、该元素的值、`peer`。 |
| 通信完成节点 | kernel 发起整段数组的写入后结束，在其后的同一 stream 上执行一次全局 barrier。 |
| CPU 接收区 | 将原来的单个 `msg` 扩展为可保存 $L$ 个整数的 CPU 数组，回拷长度相应改为 `L * sizeof(int)`。 |
| 消费与释放 | 等待本地回拷完成，检查全部元素，再集体释放接收区。 |

每个元素只有前驱这一个写入者，整段接收区都由本轮传输覆盖。屏障提供整段更新的完成条件，因此 CPU 可以在回拷结束后检查整个数组。

如果以后改成多个 GPU 线程分担元素，可以让线程各自负责不同的下标，并检查下标范围。所有元素的写入都由这个 kernel 发起，再由后置的同一 stream 屏障确认完成，就能保留原有的阶段结构。

这里选择直接计算发送值，让数据来源与接收区各有明确职责。若实际任务要发送已经生成的本地数组，可以另设发送缓冲区，先完成其中的数据生产，再进入这轮通信，并将它的有效期覆盖相应访问阶段。

### 数组中的某个元素怎样定位

例如 PE 2 向 PE 3 写下标 2 的元素：

- 本地地址表达为 PE 2 自己的 `destination + 2`，字节偏移是 `2 * sizeof(int)`。
- 目标编号为 3，所以写入位置是 PE 3 的 $R_3[2]$。
- 待写入值是 $100\times2+2=202$。
- 屏障完成后，PE 3 回拷自己的数组，CPU 数组下标 2 处得到 202。

若 `int` 占 4 字节，该元素位于对应数组起点之后 8 字节。它仍然遵循第三篇的地址规则：**本地对应位置加目标 PE，选择远端数组中的同一下标。**

### 四个 PE 的数组结果

| 当前 PE | 本轮发送的数组 | 本地最终收到的数组 |
| --- | --- | --- |
| 0 | `[0, 1, 2, 3]` | `[300, 301, 302, 303]` |
| 1 | `[100, 101, 102, 103]` | `[0, 1, 2, 3]` |
| 2 | `[200, 201, 202, 203]` | `[100, 101, 102, 103]` |
| 3 | `[300, 301, 302, 303]` | `[200, 201, 202, 203]` |

一般情况下，PE $q$ 的 CPU 数组第 $i$ 个元素应为：

$$
\operatorname{msg}_q[i]
=100\bigl((q+P-1)\bmod P\bigr)+i
$$

反向版本只需把发送者编号换成 $(q+1)\bmod P$。数组版与标量版使用相同的正确性依据，变化的是每轮要完成的元素数量和回拷范围。

## 阶段验收：独立解释一个 PE 的完整过程

以原方向、四个 PE 中的 PE 2 为例，合上前文后，尝试独立说明以下几点：

- **资源归属**：`destination` 这个指针变量由谁持有，它指向的数据放在哪里，`msg` 又放在哪里？
- **编号含义**：本 PE 的 GPU 线程查询到什么 `mype` 和 `npes`，它与 `threadIdx.x` 有什么关系？
- **发送行为**：`nvshmem_int_p(destination, mype, peer)` 的三个参数分别指定什么，最终写到谁的存储？
- **接收来源**：谁向 PE 2 写数据，为什么 `msg` 最终是 1？
- **完成依据**：哪一个节点保证前驱的写入完成，哪一个节点保证 CPU 变量已经更新？
- **释放时机**：到达 `nvshmem_free` 时，这份 GPU 存储的哪些访问已经结束？

用于核对的一段完整解释是：

> PE 2 的 CPU 持有本地 GPU 接收槽的指针，并把它传给本 PE 的单线程 kernel。线程查询得到 `mype = 2`、`npes = 4`，计算出 `peer = 3`，用本地对称地址标识对应对象，把整数 2 写入 PE 3 的接收槽。PE 2 自己的接收槽由 PE 1 写入整数 1。各 PE 在通信 kernel 后参与对应的 on-stream barrier，完成本轮 GPU 远端更新；PE 2 随后在同一 stream 上回拷本地接收槽。stream 同步成功返回后，CPU 读取 `msg` 得到 1，再参与释放与退出。

## 对照源码的位置

下列路径均相对于 NVSHMEM 仓库：

| 路径 | 本篇对应内容 |
| --- | --- |
| `examples/dev-guide-ring.cu` | 完整程序与调用顺序。 |
| `src/include/c_api/nvshmem_api.h` | PE 查询、对称分配与释放、按类型展开的 `nvshmem_int_p` 声明。 |
| `src/include/device/nvshmem_defines.h` | PE 查询与单元素 put 的设备侧入口。 |
| `src/include/c_api/nvshmemx_coll_api.h` | on-stream barrier 的公开声明。 |
| `src/host/coll/barrier/barrier_on_stream.cpp` | 确认 host 将屏障提交到指定 stream 的入口。 |
