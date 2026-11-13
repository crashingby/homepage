---
title: NVSHMEM（二）：程序生命周期与通信前的准备
date: 2026-11-09
tags: [NVSHMEM, CUDA, GPU 通信, 程序生命周期, API]
summary: 沿着 dev-guide-ring.cu 的 main，理解启动与初始化、PE 编号和 GPU 选择、对称内存创建、通信完成与结果回拷，以及资源释放和退出；为 NVSHMEM 接口整理原型、参数、返回值与调用约束。
---

# NVSHMEM（二）：程序生命周期与通信前的准备

[[nvshmem-introduction|上一篇]]用 PE、对称对象和同步节点建立了程序的概念模型。这一篇把这些节点对应到 NVSHMEM 接口，沿着 `examples/dev-guide-ring.cu` 的 `main` 阅读一个完整的生命周期。

**通信开始前，程序要确定参与者、选定各 PE 使用的 GPU，并建立执行队列和可远端访问的数据。** 通信结束后，再确认结果就绪、交给 CPU 消费，最后按资源的归属完成回收。

本文将 `simple_shift` kernel 视为一个黑盒：每个 PE 将自己的全局编号写入下一个 PE 的接收槽。重点是这个黑盒前后的准备工作与执行依赖。



## 从启动到退出的整体流程

启动器创建多个进程，每个进程执行同一份 `main`，并作为一个 PE 参与作业。本文沿用一 PE 对应一张 GPU 的配置。

```mermaid
flowchart TB
    A["启动器创建各 PE 进程"] --> B["初始化 NVSHMEM<br>取得 PE 信息"]
    B --> C["选择当前 PE 使用的 GPU"]
    C --> D["创建本地 CUDA stream"]
    D --> E["全体 PE 对称分配<br>各自获得一个接收槽"]
    E --> F["向 stream 提交<br>通信 kernel → 全局 barrier → 结果回拷"]
    F --> G["CPU 等待本地 stream 完成<br>读取并打印结果"]
    G --> H["回收应用资源<br>全体 PE 结束 NVSHMEM 使用阶段"]
    H --> I["main 返回，进程退出"]
```

图中的每个 PE 都有自己的 GPU、stream 和接收槽。初始化、对称分配、全局 barrier、对称释放与最终退出包含跨 PE 的集体参与要求；设备选择和 stream 管理由各 PE 在本地完成。

这里的**集体参与**指所有相关 PE 都执行对应调用，并保持一致的集合操作顺序。各进程按照自己的速度运行，在集合节点上完成协调。

### 启动环境先提供参与者

进入 `main` 前，运行环境需要准备好三件事：

| 准备项 | 负责的事情 | 对本例的影响 |
| --- | --- | --- |
| NVSHMEM 与 CUDA 安装 | 提供头文件、运行库及相应设备支持。 | 程序能够编译、链接并加载所需库。 |
| 进程启动器与 bootstrap 配置 | 创建进程，向 NVSHMEM 提供建立作业成员关系所需的信息。 | 确定参与的 PE 集合与作业规模。 |
| GPU 分配与可见性配置 | 决定每个进程可见的 GPU，以及这些 GPU 在进程内的编号。 | 决定后面的设备选择逻辑。 |

**bootstrap（引导）** 用于让这些进程建立初始联系、交换运行所需的信息。本地 README 给出了 Open MPI、Hydra 和 Slurm 的启动配置；具体配置与所选启动器、NVSHMEM 的构建方式相配合。这里先关注启动后的程序组织，部署步骤可对照 [官方启动说明](https://docs.nvidia.com/nvshmem/release-notes-install-guide/install-guide/nvshmem-install-proc.html#launching-nvshmem-programs)。

## 先读 `main`：每个变量代表什么

下面摘录本地 `examples/dev-guide-ring.cu` 的 `main`，保留原来的调用顺序：

```cpp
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

这是源码阅读用的摘录。标准 NVSHMEM 接口通过 `nvshmem.h` 引入，本文的 on-stream 扩展通过 `nvshmemx.h` 引入。

| 变量 | 类型 | 所在位置与角色 | 有效阶段 |
| --- | --- | --- | --- |
| `mype_node` | `int` | CPU 侧变量，保存当前 PE 在本节点 team 内的编号。 | 查询后用于设备选择。 |
| `stream` | `cudaStream_t` | CPU 持有的 CUDA stream 句柄，关联当前 PE 选中的 GPU。 | 创建后用于提交任务，使用结束后回收。 |
| `destination` | `int *` | CPU 持有的设备地址，指向本 PE 的 GPU 对称接收槽。 | 对称分配成功后，持续有效到对应释放。 |
| `msg` | `int` | CPU 栈上的本地结果变量，接收从 `destination` 拷回的整数。 | 回拷完成后读取。 |

`destination` 这个指针变量放在 CPU 栈上，它指向的数据放在 GPU 对称堆中。CPU 通过 CUDA 拷贝读取这份设备数据；kernel 则接收该地址作为设备侧参数。

## 初始化：先建立 PE 身份，再准备设备资源

### `nvshmem_init`：进入 NVSHMEM 使用阶段

**用途**

初始化 NVSHMEM 运行环境，让当前进程参与作业，并为后续 PE 查询和资源建立提供基础。

**原型**

```cpp
void nvshmem_init(void);
```

**参数与返回值**

| 项目 | 含义 |
| --- | --- |
| 参数 | 无；通过运行环境取得本次作业的引导信息。 |
| 返回类型 `void` | 正常返回后进入后续准备流程；初始化失败时，库以非零退出状态结束程序。 |

**调用约束**

- 所有 PE 集体调用。本例每个 PE 在 `main` 开头初始化一次，在末尾对应结束一次。
- 初始化返回后，可以查询全局 PE 编号、PE 总数，以及预定义节点 team 中的编号。
- 选定 GPU 后，再执行需要设备资源的分配、通信与同步操作。

初始化与退出的公开契约见 [Library Setup, Exit, and Query](https://docs.nvidia.com/nvshmem/api/latest/gen/api/setup.html#nvshmem-init)。

### 两阶段初始化如何解释示例的顺序

本例需要根据节点内 PE 编号选择 GPU，因此先取得 PE 身份，再建立与设备相关的状态。官方将这种组织方式称为 **two-stage initialization（两阶段初始化）**。

| 阶段 | 本例中的调用 | 建立的条件 |
| --- | --- | --- |
| 建立参与者信息 | `nvshmem_init()`，随后查询节点内 PE 编号。 | 当前进程能够知道自己在作业及节点中的位置。 |
| 选择设备并完成后续准备 | `cudaSetDevice(...)`，随后执行 `nvshmem_malloc(...)`。 | NVSHMEM 在选定 GPU 上准备后续通信所需的状态与对称存储。 |

在这种路径中，设备相关初始化可以延后到选定 GPU 后的相应调用。本例的首次对称分配承担了这个衔接节点，见 [NVSHMEM Initialization](https://docs.nvidia.com/nvshmem/release-notes-install-guide/best-practice-guide/init.html)。

官方使用指南还要求：**第一次在 device 上调用 NVSHMEM 接口之前，先在 host 上执行一次 NVSHMEM 分配或同步。** 本例在发射 kernel 前执行对称分配，满足这一准备要求。GPU 的选择也要先于首次分配、同步、通信及设备侧 NVSHMEM 操作，见 [Communication Model](https://docs.nvidia.com/nvshmem/api/latest/using.html#communication-model)。

## PE 查询与 GPU 选择：把三个编号对应起来

### `nvshmem_my_pe` 与 `nvshmem_n_pes`：查询全局身份

**用途与原型**

```cpp
int nvshmem_my_pe(void);
int nvshmem_n_pes(void);
```

| 接口 | 参数 | 返回值 |
| --- | --- | --- |
| `nvshmem_my_pe` | 无。 | `int`，当前 PE 的全局编号，范围为 `0` 到 `P - 1`。 |
| `nvshmem_n_pes` | 无。 | `int`，作业中的 PE 总数 `P`。 |

**调用约束与使用场景**

在初始化后查询，用于任务划分、确定通信目标和打印诊断信息。它们也提供 device 侧接口；本文先关注 `main` 中的 host 调用。本例在打印结果时使用 `nvshmem_my_pe()`，PE 总数则用于理解黑盒内部的环形关系。

四个 PE 的作业中，各 PE 查询到的全局编号分别为 0、1、2、3，查询到的总数均为 4。全局编号与总数的定义见 [PE 查询接口](https://docs.nvidia.com/nvshmem/api/latest/gen/api/setup.html#nvshmem-my-pe)。

### `nvshmem_team_id_t`：预定义 team 与保留编号

**用途**

team 将一组 PE 组织为通信参与者集合。它确定集合操作的参与范围，也提供这组 PE 内部的编号空间。`nvshmem_team_id_t` 在本地源码中集中定义预定义 team 的标识、内部槽位索引及边界常量。

**类型声明**

下面摘录 `src/include/c_api/nvshmem_types.h` 中的相关定义：

```cpp
typedef int32_t nvshmem_team_t;

typedef enum {
    NVSHMEM_TEAM_INVALID = -1,
    NVSHMEM_TEAM_WORLD = 0,
    NVSHMEM_TEAM_WORLD_INDEX = 0,
    NVSHMEM_TEAM_SHARED = 1,
    NVSHMEM_TEAM_SHARED_INDEX = 1,
    NVSHMEMX_TEAM_NODE = 2,
    NVSHMEM_TEAM_NODE_INDEX = 2,
    NVSHMEMX_TEAM_SAME_MYPE_NODE = 3,
    NVSHMEM_TEAM_SAME_MYPE_NODE_INDEX = 3,
    NVSHMEM_TEAM_SAME_GPU_INDEX = 4,
    NVSHMEM_TEAM_GPU_LEADERS_INDEX = 5,
    NVSHMEM_TEAM_MC_SHARED = 6,
    NVSHMEM_TEAM_MC_SHARED_INDEX = 6,
    NVSHMEM_TEAMS_MIN = 7,
    NVSHMEM_TEAM_INDEX_MAX = INT_MAX
} nvshmem_team_id_t;
```

| 类型 / 值 | 负责表达的内容 | 使用位置 |
| --- | --- | --- |
| `nvshmem_team_t` | 接口接受的 team 句柄。本地实现以 `int32_t` 保存，应用按不透明句柄使用。 | 作为 team 查询或集合操作的参数。 |
| `nvshmem_team_id_t` | 上述具名常量所属的枚举类型。 | 定义预定义标识、保留索引和边界值。 |
| team 内的 PE 编号 | 某个成员在所选 team 中的位置，从 0 开始。 | 由 `nvshmem_team_my_pe(team)` 查询得到。 |

**句柄选择一组参与者，PE 编号定位这组参与者中的成员。** 例如 `NVSHMEMX_TEAM_NODE` 的枚举值为 2，含义是选择调用者所在节点的 team；对它进行查询，返回的才是当前 PE 在节点内的位置。应用代码使用这些具名句柄，表中的数值用于对照当前源码。

#### 公开文档中的三个常用 team

| 标识 | 当前源码值 | 参与者范围 | 使用场景 |
| --- | --- | --- | --- |
| `NVSHMEM_TEAM_WORLD` | `0` | 作业中的全体 PE。 | 全局任务划分、全体集合操作；team 内编号就是全局 PE 编号。 |
| `NVSHMEM_TEAM_SHARED` | `1` | 共享同一内存可达域的一组 PE，各成员可以直接 load/store 访问彼此的 GPU 对称堆对象。 | 根据 GPU 内存直接可达性组织通信。 |
| `NVSHMEMX_TEAM_NODE` | `2` | 与调用者位于同一计算节点上的 PE。 | 查询节点内编号，建立本机 PE 与 GPU 的映射。 |

`NODE` 按**计算节点归属**划分，`SHARED` 按**对称内存直接可达性**划分。实际成员集合由进程放置、硬件互连与运行时映射共同决定；在节点内 GPU 全互联的配置中，两组成员可以相同。公开定义见 [Library Handles](https://docs.nvidia.com/nvshmem/api/latest/gen/handles.html)。

#### 当前源码中的其他 team 与管理常量

以下语义结合 `src/host/team/team_internal.cpp` 的构建逻辑整理，属于**从实现推断**的源码阅读说明：

| 标识 | 当前源码值 | 含义与约束 |
| --- | --- | --- |
| `NVSHMEMX_TEAM_SAME_MYPE_NODE` | `3` | 将各节点中具有相同节点内 PE 编号的参与者组成一组。当前构建逻辑以节点内编号为起点、每节点 PE 数为步长，适用于各节点 PE 数一致、全局编号按节点连续排列的布局。 |
| `NVSHMEM_TEAM_SAME_GPU_INDEX` | `4` | 内部 team 槽位，组织同一节点上使用同一物理 GPU 的 PE；实现通过节点标识和 GPU UUID 判断归属。本文一 PE 一 GPU 的配置中，每组只有一个成员。 |
| `NVSHMEM_TEAM_GPU_LEADERS_INDEX` | `5` | 内部 team 槽位，从每个同 GPU 分组中选出全局编号最小的 PE，组成代表集合；该集合由这些代表 PE 参与。 |
| `NVSHMEM_TEAM_MC_SHARED` | `6` | 根据运行时发现的 multicast（多播）可达域组织 PE。当前实现中的传统发现路径可以让它与 `NVSHMEM_TEAM_SHARED` 共用 team 对象；具体分组依赖设备与拓扑发现结果。 |
| `NVSHMEM_TEAMS_MIN` | `7` | team pool 为预定义槽位保留的最小容量，覆盖索引 0～6。 |

枚举中其余几项承担别名或边界标识的作用：

| 标识 | 含义 |
| --- | --- |
| `NVSHMEM_TEAM_WORLD_INDEX`、`NVSHMEM_TEAM_SHARED_INDEX`、`NVSHMEM_TEAM_NODE_INDEX`、`NVSHMEM_TEAM_SAME_MYPE_NODE_INDEX`、`NVSHMEM_TEAM_MC_SHARED_INDEX` | 对应 team 在内部 team pool 中的槽位编号，与各自的具名句柄取相同数值。 |
| `NVSHMEM_TEAM_INVALID = -1` | 无效 team 的哨兵值，用于表示当前句柄尚未引用有效 team，或当前 PE 未加入某个新建 team。 |
| `NVSHMEM_TEAM_INDEX_MAX = INT_MAX` | 枚举中的上界占位常量。实际使用的有效句柄来自预定义 team 或 team 创建结果。 |

这组定义将应用侧的参与者选择，与运行时的 team 资源管理联系起来。本例的初始化路径只需使用 `WORLD` 与 `NODE` 的查询能力；其余项用于理解更完整的分组结构。

#### 四个 PE 如何得到各自的 team 内编号

继续采用节点 A 放置 PE 0、1，节点 B 放置 PE 2、3 的布局。每个节点有两个 PE，全局编号按节点连续排列：

| 当前全局 PE | `NODE` 的成员 | 在 `NODE` 中的编号 | `SAME_MYPE_NODE` 的成员 | 在 `SAME_MYPE_NODE` 中的编号 |
| --- | --- | --- | --- | --- |
| PE 0 | `{0, 1}` | `0` | `{0, 2}` | `0` |
| PE 1 | `{0, 1}` | `1` | `{1, 3}` | `0` |
| PE 2 | `{2, 3}` | `0` | `{0, 2}` | `1` |
| PE 3 | `{2, 3}` | `1` | `{1, 3}` | `1` |

表中的 `NODE`、`SAME_MYPE_NODE` 分别简写 `NVSHMEMX_TEAM_NODE`、`NVSHMEMX_TEAM_SAME_MYPE_NODE`。以 PE 2 为例，它在全局 team 中的编号是 2，在节点 B 的 team 中编号为 0，在跨节点的 `{0, 2}` team 中编号为 1。

同一个具名句柄会在各 PE 上选择与其归属对应的 team。例如，节点 A 的 PE 使用 `NVSHMEMX_TEAM_NODE` 得到 `{0, 1}`，节点 B 的 PE 使用相同标识得到 `{2, 3}`。运行时保存各自的成员关系，查询接口据此返回当前 PE 的组内编号。

#### 生命周期与查询时机

预定义 team 由库管理，生命周期覆盖 NVSHMEM 使用阶段；应用创建的 team 则由创建和销毁流程管理，见 [Team Management](https://docs.nvidia.com/nvshmem/api/latest/gen/api/teams.html#predefined-and-application-defined-teams)。

在本例的两阶段初始化路径中，`nvshmem_init()` 返回后，先使用 `WORLD`、`NODE` 查询参与者信息；其他 team 的查询与使用安排在选定 GPU 并完成设备相关初始化之后。这样，依赖 GPU 拓扑的成员关系和资源都已准备就绪。

### `nvshmem_team_my_pe`：查询指定 team 内的编号

**用途**

team 表示一组 PE。该接口返回当前 PE 在指定 team 内的位置，用于描述某个参与者集合内部的编号关系。

**原型**

```cpp
int nvshmem_team_my_pe(nvshmem_team_t team);
```

**参数**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `team` | `nvshmem_team_t` | 输入的 team 句柄，指定查询范围。调用时使用有效的 team，或文档定义的无效句柄哨兵。 |

**返回值**

| 类型 / 条件 | 含义 |
| --- | --- |
| `int`，有效 team | 返回该 team 内从 0 开始的 PE 编号。 |
| `team == NVSHMEM_TEAM_INVALID` | 返回 `-1`。 |

**调用约束与使用场景**

本例在初始化后查询预定义的节点 team，然后将结果交给设备选择逻辑。team 查询读取已有的成员关系，资源创建由后面的步骤负责。接口语义见 [Team Management](https://docs.nvidia.com/nvshmem/api/latest/gen/api/teams.html#nvshmem-team-my-pe)。

### 节点内编号怎样映射成 GPU ordinal

示例直接执行 `cudaSetDevice(mype_node)`。这采用了一个具体的映射约定：**同一节点内，各进程看到一致的 GPU 列表，节点内 PE 编号对应列表中的设备编号，且有足够的 GPU 分配给这些 PE。**

沿用两台节点、每台两个 PE 的例子：

| 节点 | 全局 PE 编号 | `mype_node` | 本进程选择的 GPU ordinal |
| --- | --- | --- | --- |
| A | 0 | 0 | 0 |
| A | 1 | 1 | 1 |
| B | 2 | 0 | 0 |
| B | 3 | 1 | 1 |

表中的“全局 PE 2”在节点 B 上选择的是设备 0。**通信目标使用全局 PE 编号；CUDA 设备选择使用本进程中的设备编号。**

另一种常见配置是启动器为每个进程只暴露分配给它的一张 GPU，例如通过 `CUDA_VISIBLE_DEVICES` 控制可见性。此时每个进程中的设备 ordinal 都是 0，设备选择应采用 0；节点内 PE 编号仍可分别为 0、1。阅读或复用示例时，先将进程可见设备列表与作业的 PE 放置方案对应起来。

## 创建资源：建立对称接收槽

选定 GPU 后，每个 PE 建立自己的本地 stream，用于按序承载通信 kernel、NVSHMEM barrier 与结果回拷。接下来，全体 PE 共同建立可远端访问的接收槽。

### `nvshmem_malloc`：集体建立对称对象

**用途**

从各 PE 的 GPU 对称堆中分配对应的存储。本例每个 PE 分配一个 `int`，作为前驱 PE 写入的接收槽。

**原型**

```cpp
void *nvshmem_malloc(size_t size);
```

**参数**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `size` | `size_t` | 分配大小，单位为字节；同一次对称分配中，所有 PE 传入相同大小。本例为 `sizeof(int)`。 |

**返回值**

| 类型 / 条件 | 含义 |
| --- | --- |
| `void *`，分配成功 | 返回本 PE 上这块对称存储的地址，同时也是本地 GPU 的有效设备地址。 |
| 分配失败或 `size == 0` | 返回空指针；大小为 0 时直接返回。 |

**副作用 / 约束**

- 所有 PE 以一致顺序参与对应分配。每个 PE 持有自己的本地返回地址，应用通过对应的 `nvshmem_free` 回收这组对象。
- 非零大小的分配包含返回前的集体同步；返回后可按对称地址规则访问远端对应对象。大小为 0 的调用跳过这一分配与屏障过程。
- 分配建立存储，内容由后续写入产生。本例中，接收槽的有效内容来自前驱 PE 的远端写入。

分配与集体同步的契约见 [Memory Management](https://docs.nvidia.com/nvshmem/api/latest/gen/api/memory.html#nvshmem-malloc-nvshmem-free-nvshmem-align)。

### 分配完成时，四个 PE 拥有什么

| PE | CPU 持有的指针 | 指向的本地对象 | 本轮写入该对象的 PE |
| --- | --- | --- | --- |
| PE 0 | 自己的 `destination` | GPU 上的接收槽 $R_0$。 | PE 3。 |
| PE 1 | 自己的 `destination` | GPU 上的接收槽 $R_1$。 | PE 0。 |
| PE 2 | 自己的 `destination` | GPU 上的接收槽 $R_2$。 | PE 1。 |
| PE 3 | 自己的 `destination` | GPU 上的接收槽 $R_3$。 | PE 2。 |

四个指针都描述各自 PE 上这次分配的起始位置。远端通信使用**本地对称地址与目标 PE**表达要访问的对应位置。本地 CPU 回拷则直接以自己的 `destination` 为源地址。

上一篇为了展示“内容初始化”节点，给接收槽写入了初值。本篇的源码采用更短的路径：每个接收槽先由前驱完整覆盖，再经过通信完成屏障，最后读取结果。程序读取的内容由本轮通信确定。

## 执行：把 kernel 当成通信黑盒

### `simple_shift` 的输入与通信结果

这里保留 kernel 的声明，后续再展开其内部通信接口：

```cpp
/**
 * @brief 每个 PE 用一个 GPU 线程，将本 PE 的全局编号写入后继 PE 的接收槽。
 * @param destination 本 PE 的 GPU 对称接收槽地址；kernel 借用该地址，
 *                    对应分配持续有效到通信与结果回拷完成。
 */
__global__ void simple_shift(int *destination);
```

运行时参数是 `destination`，指向一个 `int` 对称对象。kernel 返回类型为 `void`，结果通过对称存储体现；调用方在后续 barrier 完成后取得本轮接收值。

每个 PE 在自己的 stream 上启动一个 GPU 线程执行该黑盒：

```cpp
simple_shift<<<1, 1, 0, stream>>>(destination);
```

假设当前全局编号为 $p$，PE 总数为 $P$，黑盒的通信关系为：

$$
p \longrightarrow (p + 1) \bmod P,
\qquad \text{发送的值为 } p
$$

这是本地示例的实际数据：PE 0 发送 0，PE 1 发送 1，依此类推。各 PE 都向后继发起写入，自己接收前驱的编号。

该黑盒只执行单边写入，跨 PE 屏障安排在后续 stream 节点，因此示例采用普通 CUDA 发射语法。以后将等待或集合同步放入 kernel 时，还需要一并讨论相应的协同发射要求，见 [Using NVSHMEM 的 kernel 发射说明](https://docs.nvidia.com/nvshmem/api/latest/using.html#communication-model)。

### `nvshmemx_barrier_all_on_stream`：把跨 PE 完成条件放进 stream

**用途**

向指定 CUDA stream 提交一个全局 barrier，在所有 PE 之间建立阶段边界，并确保此前 GPU 侧相关通信完成。本例用它保证接收槽已经得到前驱发来的值。

**原型**

```cpp
void nvshmemx_barrier_all_on_stream(cudaStream_t stream);
```

该原型对应本地 `src/include/c_api/nvshmemx_coll_api.h` 的声明，参数名 `stream` 在此补齐。

**参数**

| 参数 | 类型 | 含义 |
| --- | --- | --- |
| `stream` | `cudaStream_t` | 承载屏障操作的本地 CUDA stream；本例与通信 kernel 使用同一个 stream。 |

**返回值**

| 类型 | 含义 |
| --- | --- |
| `void` | host 调用完成操作提交；屏障本身按照 stream 顺序在后续执行。 |

**副作用 / 约束**

- 全体 PE 都要提交与参与对应的 barrier，各 PE 保持一致的集合操作顺序。
- stream 先执行前面的通信 kernel，再执行屏障。屏障完成时，本轮各 PE 的相关 GPU 远端更新已完成。
- 同一 stream 中排在屏障之后的任务，由屏障完成条件放行。因此，本例接下来可以回拷接收槽。

这里要分别看待 **CPU 完成提交**与 **GPU 执行屏障并满足完成条件**。on-stream 接口采用前者作为 host 返回语义，后者控制后续 GPU 工作，见 [NVSHMEM and the CUDA Model](https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html)。通信完成语义见 [全局 barrier](https://docs.nvidia.com/nvshmem/api/latest/gen/api/collectives.html#nvshmem-barrier-all)。

## 结果交接：从 GPU 接收槽到 CPU 变量

本例把结果回拷接在同一 stream 的 NVSHMEM barrier 后面，将本地 `destination` 中的接收值交给 CPU 变量 `msg`。CPU 随后等待这条 stream 完成，再读取并打印结果。

这条依赖链将**跨 PE 的通信完成、本地结果回拷、CPU 消费**三个阶段连接起来：

```mermaid
flowchart TB
    K0["PE 0 的通信 kernel"] --> B["各 PE 在各自 stream 执行对应 barrier<br>全体到达，相关 GPU 远端写入完成"]
    K1["PE 1 的通信 kernel"] --> B
    K2["PE 2 的通信 kernel"] --> B
    K3["PE 3 的通信 kernel"] --> B
    B --> C["各 PE 继续执行本地回拷<br>destination → msg"]
    C --> S["各 PE 的 stream 同步成功返回"]
    S --> P["各 CPU 读取自己的 msg"]
```

图中将四个 PE 的对应 barrier 合画成一个阶段节点，实际每个 PE 都向自己的 stream 提交一次屏障。屏障建立跨 PE 的通信完成条件；stream 同步将本地 GPU 工作完成这一事实交给 CPU。

| 节点 | 在本例中建立的条件 | 后续消费者 |
| --- | --- | --- |
| NVSHMEM on-stream barrier 完成 | 各 PE 的环形写入已完成，本地 `destination` 已得到前驱值。 | 同一 stream 中的设备到主机拷贝。 |
| CUDA stream 同步成功返回 | 本地回拷完成，CPU 变量 `msg` 已更新。 | `printf` 与资源回收流程。 |

四个 PE 完成本轮后，结果对应如下：

| 当前 PE | 接收来源 | `msg` |
| --- | --- | --- |
| 0 | PE 3 | 3 |
| 1 | PE 0 | 0 |
| 2 | PE 1 | 1 |
| 3 | PE 2 | 2 |

各进程独立调用 `printf`，终端中的行顺序取决于进程调度和输出汇聚。检查结果时，看每一行中 PE 编号与接收值的对应关系即可。

## 释放与退出：按资源归属结束生命周期

### `nvshmem_free`：集体释放对应的对称对象

**用途与原型**

```cpp
void nvshmem_free(void *ptr);
```

**参数与返回值**

| 项目 | 类型 | 含义 |
| --- | --- | --- |
| `ptr` | `void *` | 本 PE 上待释放对称分配的起始地址，本例传入 `destination`。 |
| 返回值 | `void` | 释放结束；空指针调用直接返回。 |

**副作用 / 约束**

所有 PE 以一致顺序释放同一次对称分配对应的对象，各自传入本地对应地址。正常释放包含入口处的集体屏障；空指针调用直接返回并跳过该屏障。释放前，应用安排好 GPU 使用与远端访问的完成条件，见 [对称内存管理](https://docs.nvidia.com/nvshmem/api/latest/gen/api/memory.html#nvshmem-malloc-nvshmem-free-nvshmem-align)。

在本例中，前面的 on-stream barrier 已完成远端写入，stream 同步又确认了本地回拷完成。各 PE 随后进入对称释放，此时接收槽已经完成本轮职责。

### `nvshmem_finalize`：结束 NVSHMEM 使用阶段

**用途与原型**

```cpp
void nvshmem_finalize(void);
```

**参数与返回值**

| 项目 | 含义 |
| --- | --- |
| 参数 | 无。 |
| 返回类型 `void` | 完成本次 NVSHMEM 使用阶段的结束处理。 |

**副作用 / 约束**

- 全体 PE 集体调用，作为本例最后一个 NVSHMEM 调用，与开头的初始化对应。
- 释放库持有的资源，包含用于协调退出和完成待处理通信的隐式全局屏障。
- 返回后，进程仍可继续执行后续 CPU 逻辑；本例随即从 `main` 返回。

应用先结束相关 GPU 工作并回收自己管理的资源，再由库完成最终清理。具体退出语义见 [NVSHMEM_FINALIZE](https://docs.nvidia.com/nvshmem/api/latest/gen/api/setup.html#nvshmem-finalize)。

### 将资源与回收节点对应起来

| 资源 | 建立节点 | 使用完成的依据 | 回收节点 |
| --- | --- | --- | --- |
| 对称接收槽 | `nvshmem_malloc`。 | 远端写入与本地回拷均完成。 | 全体 PE 对应调用 `nvshmem_free`。 |
| 应用 stream | 各 PE 创建本地执行队列。 | 本例的 stream 同步成功返回，此后结束向该 stream 提交工作。 | 应用在使用结束后回收，作为对原示例的补充。 |
| NVSHMEM 库状态 | `nvshmem_init` 及后续设备准备。 | 各 PE 完成 NVSHMEM 使用阶段。 | 全体 PE 调用 `nvshmem_finalize`。 |
| CPU 变量 `msg` | `main` 的局部变量。 | 打印或后续 CPU 消费结束。 | 随函数作用域结束。 |

本例可采用的显式回收顺序为：**等待 stream 完成 → 使用 `msg` → 对称释放 → 销毁应用 stream → 结束 NVSHMEM → 返回。** 其中“销毁应用 stream”是资源管理补充，其余节点沿用原示例。

## 对照源码时的阅读位置

下面的路径均相对于本地仓库 `/home/huangxy/Projects/nvshmem`：

| 文件 | 本篇关注的内容 |
| --- | --- |
| `examples/dev-guide-ring.cu` | `main` 的完整调用顺序，以及 `simple_shift` 的输入和通信结果。 |
| `src/include/c_api/nvshmem_api.h` | 初始化、PE 查询、team 查询、对称分配与释放、退出的声明或内联入口。 |
| `src/include/c_api/nvshmem_types.h` | `nvshmem_team_t`、`nvshmem_team_id_t` 与各预定义 team、保留索引的声明。 |
| `src/host/team/team_internal.cpp` | 补充确认各 team 的成员关系与内部槽位用途；本篇只整理其语义。 |
| `src/include/c_api/nvshmemx_coll_api.h` | `nvshmemx_barrier_all_on_stream` 的公开声明。 |
| `README.md` | 安装、构建、链接与进程启动的入口。 |

继续阅读通信接口时，可以沿用本篇建立的前置条件：**各 PE 已选定 GPU，对称对象已经建立，通信任务有明确的执行顺序，结果消费与资源释放都有对应的完成节点。** 接下来再展开黑盒中的远端写入，就能把每个参数放回这条生命周期中理解。
