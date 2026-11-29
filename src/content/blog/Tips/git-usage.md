---
title: Git 使用笔记
date: 2026-11-29
tags: [Git, 版本控制, GitHub, 开发规范, 开发效率]
summary: 从本地仓库三棵树模型、远程仓库协作、仓库管理与分支版本演化出发，结合现代 Git 命令与配置规范，系统梳理 Git 的核心概念、日常工作流与团队协作约定。
---

# Git 使用笔记

`Git` 是一套**分布式版本控制系统（DVCS）**。很多人初学 Git 时习惯死记硬背 `add / commit / push / pull / reset` 等命令，结果一旦遇到分支分叉、合并冲突或误提交，就会陷入“不敢敲命令、生怕把代码弄丢”的困境。

其实命令只是操作底层模型的界面。只要先建立四套核心心智模型——**本地仓库的三棵树与快照**、**远程仓库与跟踪分支**、**仓库配置与边界管理**、**分支指针与版本演化**，绝大多数 Git 命令都会自然顺理成章，不再需要死记。

本文参考近年现代 Git（Git 2.3x ~ 2.5x 系列及面向 Git 3.0 的演进约定）编写：默认主分支使用 `main`，优先采用语义更清晰的 `git switch` / `git restore` 替代职责过载的旧式 `git checkout`，并结合现代常用配置与团队工程规范展开。

## 它解决的是什么问题

没有版本控制时，代码管理通常会演变成 `project_v1`、`project_final`、`project_final_真最终版` 这样的手工拷贝；而在早期的集中式版本控制系统（如 SVN）中，历史记录主要保存在中央服务器，离线时难以提交和开分支，多人并行改动成本也较高。

Git 用**分布式快照 + 轻量分支**同时解决了几个核心工程问题：

- **完整可追溯的历史**：每一次提交都记录了谁在什么时候、因为什么原因、改了哪些文件，随时可以对比差异或回退到历史状态。
- **本地即完整仓库**：每个开发者的本机都保存着完整的版本历史。查看日志、对比差异、提交快照、创建和切换分支全部在本地完成，速度极快且不依赖网络。
- **极低成本的并行开发**：开一个新分支尝试重构、修 bug 或做实验几乎没有开销；实验失败直接删除分支，不影响主线。
- **异步多人协作与代码审查**：开发者在各自独立的分支或仓库副本上工作，再通过 Pull Request / Merge Request 进行审查、自动测试和合并。

## 本地仓库：三棵树与不可变快照

理解本地操作，只需要抓住两个底层事实：**Git 存的是快照**，以及**本地有三层区域**。

### Git 存储的是快照，而不是“差异补丁列表”

许多传统工具把历史记录成“原始文件 + 补丁 1 + 补丁 2”。Git 的概念模型更像一连串**项目目录的完整快照（snapshot）**：每次提交时，Git 会为当前所有文件的状态拍一张照；未变动的文件不会重复保存，而是直接引用上一次快照中已存在的对象。

在 `.git` 目录内部，Git 用四类核心对象组织整个仓库，并以内容哈希（传统为 SHA-1，现代 Git 2.4x/2.5x 已支持 SHA-256 并作为 Git 3.0 的默认演进方向）作为唯一标识：

| 对象类型 | 含义 | 直观理解 |
| --- | --- | --- |
| `blob` | 文件内容本身（不含文件名与路径）。 | 一份文件的内容快照。 |
| `tree` | 目录结构，记录文件名、权限以及对应的 `blob` 或子 `tree` 哈希。 | 某一时刻的目录清单。 |
| `commit` | 一次提交记录，包含根 `tree` 哈希、父提交（parent）哈希、作者、时间与提交说明。 | 带元数据与时间线指针的一张完整快照。 |
| `tag`（附注标签） | 指向某个 commit 的不可变命名对象，附带打标人、时间、说明和可选签名。 | 正式发布的版本里程碑。 |

因为每个 `commit` 的哈希值都由其内容与父提交哈希共同决定，所以**已生成的 commit 是不可变的**。后续你会看到，所有号称“修改历史”的操作（如 `amend`、`rebase`），本质上都不是原地修改旧 commit，而是**生成新的 commit 并把分支指针挪过去**。

### 本地三层区域（三棵树模型）

在你敲下 `git commit` 之前，本地仓库的改动其实经过三个层次：

| 区域 | 所在位置 | 职责 |
| --- | --- | --- |
| **工作区（Working Tree）** | 你在编辑器里直接看到和修改的目录文件。 | 日常写代码、跑编译、做实验的草稿桌面。 |
| **暂存区（Index / Staging Area）** | `.git/index` 文件。 | 准备放进**下一次提交**的改动清单（“装盒区”）。 |
| **本地版本库（Local Repository）** | `.git/objects` 与 `.git/refs`。 | 已经安全归档的历史提交快照。 |

```mermaid
flowchart LR
    WT["工作区 Working Tree：直接编辑的文件"] -->|"git add / git add -p"| IDX["暂存区 Index：待提交的快照草稿"]
    IDX -->|"git commit"| REPO["本地版本库 .git：不可变 commit 历史"]
    REPO -.->|"git restore --staged"| IDX
    IDX -.->|"git restore"| WT
    REPO -.->|"git switch"| WT
```

初学者常疑惑：“为什么不能直接提交，非要多一层暂存区？”

暂存区的价值在于**把“工作区里做了什么”与“历史记录里怎么组织提交”解耦**。比如你在改一个接口时顺手修了另一个文件的拼写错误，还加了两行临时调试打印；借助暂存区，你可以只把正式改动分两次提交，把临时打印留在工作区不提交，从而保持提交历史干净清晰。

### 顺着模型引出日常本地命令

明确三棵树之后，观察状态、查看差异、构造快照的命令就非常自然：

```shell
# 查看工作区和暂存区的当前状态；-sb 输出更紧凑
git status
git status -sb

# 查看差异：先分清是在比较哪两棵树
git diff                # 工作区 vs 暂存区（尚未 add 的改动）
git diff --staged       # 暂存区 vs HEAD（已经 add、即将 commit 的改动）
git diff HEAD           # 工作区 vs HEAD（全部未提交改动）

# 把改动放进暂存区
git add src/parser.cpp
git add -p              # 交互式按代码块（hunk）挑选暂存，拆提交神器

# 把暂存区内容固化为一次本地提交
git commit              # 打开默认编辑器，写标题 + 正文说明
git commit -m "feat(parser): support nested brackets"

# 刚提交完发现漏了一个文件或写错说明（仅限尚未推送的本地提交）
git add forgotten_file.cpp
git commit --amend
```

查看已经进入本地版本库的历史记录：

```shell
# 图形化单行查看所有分支的提交拓扑（日常最常用）
git log --oneline --graph --decorate --all

# 查看某次提交的完整元数据和具体改动
git show <commit-hash>

# 查看某个文件每一行最近一次是由谁、在哪个提交改动的
git blame -L 10,30 src/parser.cpp
```

## 远程仓库：分布式协作与跟踪分支

本地仓库已经可以完整管理个人项目，但团队协作、跨设备同步和代码备份都需要一个稳定的共享枢纽，这就是**远程仓库（Remote Repository）**。

### GitHub 与私有仓库在 Git 模型里的角色

从 Git 协议的视角看，本地仓库与远程仓库在数据结构上是完全平等的——远程仓库通常只是一个没有工作区的**裸仓库（bare repository）**，只保存 `.git` 里的对象与引用。

实际工程中常见的托管形态主要有两类：

| 托管形态 | 典型代表 | 特点与常见场景 |
| --- | --- | --- |
| **公共/云端托管平台** | GitHub、GitLab.com、Gitee、Codeberg | 开箱即用的 Web 界面、Issue、Pull Request、Actions CI/CD、权限管理，适合开源项目、个人项目与 SaaS 团队。 |
| **私有/自建仓库** | 企业内网 GitLab、Gitea / Forgejo、云厂商私有代码库、内网 SSH 裸仓库 | 代码不出内网，可控权限审计、自建 Runner 与合规策略，适合公司业务代码、科研课题组私有代码。 |

无论代码托管在 GitHub 还是公司内网服务器，Git 客户端的操作模型完全一致：差异只在于**远端地址（URL）**、**认证方式**以及平台侧的协作流程（PR/MR 保护规则）。

### 认证与传输协议：SSH 与 HTTPS

连接远程仓库主要使用 SSH 和 HTTPS 两种协议：

| 协议 | 地址形态示例 | 优点 | 注意事项 |
| --- | --- | --- | --- |
| **SSH**（推荐日常开发） | `git@github.com:user/repo.git` | 一次配置公钥后免输密码；方便用 `~/.ssh/config` 管理多个账号或私有服务器。 | 某些受限网络会封禁 22 端口（GitHub 支持改走 443 端口 `ssh.github.com`）。 |
| **HTTPS** | `https://github.com/user/repo.git` | 穿透代理和防火墙能力强；只读克隆公开仓库无需配置密钥；CI 令牌认证方便。 | GitHub 等主流平台已禁止账号密码直连，需使用 **Personal Access Token（PAT）** 或 Git Credential Manager。 |

现代 SSH 密钥推荐使用 `ed25519` 算法：

```shell
# 生成 ed25519 密钥对（建议设置 passphrase 保护私钥）
ssh-keygen -t ed25519 -C "you@example.com"

# 查看公钥内容，复制到 GitHub / GitLab 的 SSH Keys 设置中
cat ~/.ssh/id_ed25519.pub

# 测试连通性
ssh -T git@github.com
```

如果同时使用个人 GitHub 和公司私有 GitLab，可以在 `~/.ssh/config` 中为不同主机指定独立密钥：

```text
Host github.com
    HostName github.com
    User git
    IdentityFile ~/.ssh/id_ed25519_personal

Host git.company.internal
    HostName git.company.internal
    User git
    Port 2222
    IdentityFile ~/.ssh/id_ed25519_work
```

### 最关键的概念：远程跟踪分支（Remote-Tracking Branches）

理解远程协作最容易混淆的地方是 `origin/main` 究竟是什么。

- `origin` 只是远程仓库 URL 的一个**本地别名**（`git clone` 时自动命名，叫 `upstream`、`corp` 也可以）。
- `origin/main` **不是**远程服务器上的实时分支，而是**保存在你本地仓库里的只读指针**，用来记录“我上一次和 `origin` 通信时，远端 `main` 分支停在哪个 commit”。

```mermaid
flowchart LR
    subgraph Local["本机"]
        WT["工作区与暂存区"]
        LB["本地分支 main：可自由提交"]
        RTB["远程跟踪分支 origin/main：本地只读缓存"]
        WT <--> LB
        LB <-->|"merge / rebase"| RTB
    end
    subgraph Remote["远程服务器：GitHub 或私有仓库"]
        RB["远端分支 main"]
    end
    RB -->|"git fetch"| RTB
    LB -->|"git push"| RB
```

看懂这张图，三个最常用的远程命令就完全清晰了：

- **`git fetch`**：只通过网络把远端的新提交拉到本地对象库，并把本地的 `origin/*` 指针更新到最新位置。它**绝不会修改你的工作区和本地分支**，因此随时执行都是安全的。
- **`git pull`**：等价于先执行 `git fetch`，再把 `origin/<当前分支>` 的变化集成到当前本地分支（集成方式取决于配置：合并 `merge` 或变基 `rebase`）。
- **`git push`**：把本地分支上的新提交上传到远端，并请求远端快进更新对应的分支指针；如果远端已有你本地没有的新提交，推送会被拒绝（`non-fast-forward`），提醒你先同步再推。

```shell
# 安全获取远端最新状态，并顺便清理远端已删除的分支引用
git fetch --prune

# 查看本地分支与远程跟踪分支的领先/落后关系
git branch -vv

# 将远端最新提交拉取并集成到当前分支（推荐显式用 --rebase 或在配置里固定策略）
git pull --rebase

# 首次推送本地新建分支时，建立 upstream（上游跟踪）关系
git push -u origin feat/login

# 之后在该分支上直接推送或拉取即可省略参数
git push
```

### `git pull` 的三种策略

假设你和同事都从提交 `A` 开始工作。你在本地提交了 `L`，同事把提交 `R` 推到了远端。你在 `main` 上执行 `git pull` 时，Git 先取回远端更新。此时 `main` 指向你的 `L`，`origin/main` 指向同事的 `R`。

```text
A──L    main
 \
  R     origin/main
```

两边各有一个对方没有的提交，这就叫**历史分叉**。即使你们改了不同的文件，历史也已经分叉。下面三种策略决定 Git 取回 `R` 后如何更新本地的 `main`。

**合并（`git pull --no-rebase`）**

```text
A──L──M    main
 \   /
  └─R      origin/main
```

Git 把两边的改动合到新提交 `M` 中。`M` 有两个父提交 `L` 和 `R`。以后看日志，仍能看到两人从哪里分开开发，又在哪里合到了一起。

**变基（`git pull --rebase`）**

```text
A──R──L′    main
   ↑
   origin/main
```

Git 从 `R` 出发，把 `L` 引入的改动重新应用一次，得到 `L′`。原来你的修改基于 `A`，现在基于 `R`，所以 `L′` 有新的提交哈希。如果 `L` 还没推送，这样整理后，历史读起来就像你先拿到了同事的更新，再完成自己的修改。

**仅允许快进（`git pull --ff-only`）**

先假设你还没有提交 `L`，只有同事提交了 `R`。这时 `main` 可以沿着已有历史从 `A` 直接移到 `R`，这一步就叫**快进（fast-forward）**。

```text
快进前   A (main)──R (origin/main)
快进后   A─────────R (main, origin/main)
```

回到最初的分叉图，`main` 已经指向 `L`，而 `R` 的历史里没有 `L`。此时 `--ff-only` 会报错并停止整合。远端提交 `R` 已经取回，本地 `main` 仍在 `L`，你可以先看清两边的提交，再决定合并还是变基。

### 多远端协作：`origin` 与 `upstream`

参与开源项目或无直接写权限的主仓库时，常见模式是 **Fork 工作流**：

1. 在 GitHub 上将目标主仓库 Fork 到自己名下；
2. 克隆自己的 Fork 到本地（自动命名为 `origin`）；
3. 添加原主仓库作为第二个远端，通常命名为 `upstream`。

```shell
git clone git@github.com:<你的用户名>/project.git
cd project

# 添加上游主仓库
git remote add upstream git@github.com:<原组织>/project.git

# 查看当前配置的所有远端
git remote -v

# 日常从 upstream 同步主线，开发完推到自己的 origin 后提 Pull Request
# --ff-only 保证本地 main 只是单纯跟进上游；若曾误在 main 提交过，会立即报错提醒
git fetch upstream
git switch main
git merge --ff-only upstream/main
git push origin main
```

如果仓库迁移了地址，或者想从 HTTPS 切换到 SSH，直接修改远端 URL 即可：

```shell
git remote set-url origin git@github.com:user/repo.git
```

## 仓库管理：初始化、配置与边界治理

把仓库建起来只是第一步；长期维护项目时，良好的配置体系、明确的追踪边界以及适合仓库规模的工具选择，决定了团队每天的开发体验。

### 初始化、克隆与超大仓库的现代克隆方式

**从零创建本地仓库并推到远端：**

```shell
# 现代规范统一使用 main 作为默认主分支
git init -b main
git add .
git commit -m "chore: initial commit"

# 关联在 GitHub 或私有服务器建好的空仓库并推送
git remote add origin git@github.com:user/repo.git
git push -u origin main
```

**克隆已有仓库（含现代大仓库优化）：**

普通仓库直接 `git clone <url>` 即可。如果遇到历史极其庞大或文件极多的 Monorepo，现代 Git 提供了更轻量的获取方式：

| 场景 | 命令 | 原理与注意点 |
| --- | --- | --- |
| 常规开发 | `git clone <url>` | 下载完整历史和对象，最通用。 |
| CI 仅需当前代码 | `git clone --depth=1 <url>` | 浅克隆，只拉最新 1 层提交，速度最快；不适合深度历史排查。 |
| 超大历史仓库但需要完整分支/日志 | `git clone --filter=blob:none <url>` | **无 blob 部分克隆**（Git 2.22+）：先下载全部提交与目录树，实际检出文件时才按需拉取文件内容，极大节省带宽和磁盘。 |
| Monorepo 只关心某几个子目录 | `git clone --filter=blob:none --sparse <url>` + `git sparse-checkout set <目录>` | **稀疏检出**：工作区只展开关心的子目录，减少磁盘与 IDE 索引压力。 |

### 三级配置体系与现代推荐 `~/.gitconfig`

Git 的配置分为三个作用域，后面的覆盖前面的：

1. `--system`：系统级（`/etc/gitconfig`），影响整台机器所有用户；
2. `--global`：用户级（`~/.gitconfig` 或 `~/.config/git/config`），影响当前用户的所有仓库；
3. `--local`：仓库级（`<repo>/.git/config`），只影响当前仓库，优先级最高。

```shell
# 查看某项配置最终生效的值，以及它来自哪个文件
git config --show-origin --get user.email
```

下面是一份面向现代 Git 的实用 `~/.gitconfig` 模板，每一项都对应一个真实的日常痛点：

```text
[user]
    name = Your Name
    email = personal@example.com

[init]
    defaultBranch = main          # git init 默认创建 main 分支（Git 2.28+）

[core]
    editor = vim                  # 可换为 code --wait / nvim
    autocrlf = input              # Linux/macOS 推荐 input；Windows 视团队规范而定

[fetch]
    prune = true                  # fetch 时自动清理远端已删除的跟踪分支

[pull]
    rebase = true                 # pull 时优先 rebase，减少无意义的合并提交

[push]
    default = simple
    autoSetupRemote = true        # 首次 push 新分支自动关联远端，不再反复提示 --set-upstream（Git 2.37+）

[merge]
    conflictStyle = zdiff3        # 冲突标记同时展示本地、远端与共同祖先，大幅降低解冲突难度（Git 2.35+）

[diff]
    algorithm = histogram         # 比默认 myers 更易读的代码移动/重构差异
    colorMoved = default          # 高亮仅发生位置移动的代码块

[rebase]
    autoSquash = true             # 交互式 rebase 时自动归位 fixup!/squash! 提交
    autoStash = true              # rebase 前自动暂存未提交修改，结束后恢复
    updateRefs = true             # 堆叠分支（stacked branches）变基时同步更新中间分支指针（Git 2.38+）

[rerere]
    enabled = true                # 自动记住曾经解决过的冲突，下次遇到相同冲突自动复用解法

[branch]
    sort = -committerdate         # 按最近提交时间倒序排列分支

[alias]
    st = status -sb
    lg = log --oneline --graph --decorate -n 20
```

**按目录自动切换个人与公司身份（`includeIf`）：**

如果本机既有 GitHub 个人项目（放在 `~/Projects/`），又有公司私有仓库（放在 `~/Work/`），可以用条件引入彻底杜绝“把私人邮箱提交进公司仓库”的尴尬：

```text
[includeIf "gitdir:~/Work/"]
    path = ~/.gitconfig-work
```

然后在 `~/.gitconfig-work` 中只覆盖公司身份和专属设置：

```text
[user]
    name = Work Name
    email = you@company.com
```

### 追踪边界：`.gitignore`、`.gitattributes` 与大文件

并不是项目目录里的每个文件都应该进入 Git 历史。把**构建产物、依赖目录、本地环境配置、密钥、大体积二进制文件**排除在版本库之外，是仓库管理的基本功。

Git 的忽略规则同样分三层：

| 层级 | 文件位置 | 是否提交到仓库 | 适用内容 |
| --- | --- | --- | --- |
| 项目级 | 仓库根目录（或子目录）的 `.gitignore` | **是** | 团队共通的忽略项：`build/`、`dist/`、`node_modules/`、`__pycache__/`、`*.o`、`.env`。 |
| 仓库本地级 | `.git/info/exclude` | 否 | 只属于你本机的临时文件或本地实验脚本，不想污染项目 `.gitignore`。 |
| 用户全局级 | `~/.config/git/ignore`（通过 `core.excludesFile` 指定） | 否 | 操作系统与个人编辑器生成的垃圾文件，如 `.DS_Store`、`Thumbs.db`、`*.swp`、`.vscode/`（若团队不共享）。 |

一个高频误区是：**`.gitignore` 只对尚未被追踪（untracked）的文件生效**。如果某个文件之前已经被 `git add` 并提交过，后来再把它写进 `.gitignore` 不会让它自动停止追踪，必须先把它从暂存区移除（保留本地磁盘文件）：

```shell
# 从 Git 追踪中移除，但保留本地文件
git rm --cached .env
git commit -m "chore: stop tracking .env file"
```

此外，还有两项常被忽视但很有价值的仓库管理机制：

- **`.gitattributes`**：在跨 Windows / Linux / macOS 协作时，强制约定文本文件的换行符（如统一 `eol=lf`，Shell 脚本必须是 LF）以及哪些文件按二进制处理，避免不同开发者拉下来一保存就出现整文件 diff。
- **二进制与超大文件治理**：Git 为文本源码设计，直接提交几百 MB 的模型权重、数据集、编译产物会导致 `.git` 体积永久膨胀，拖慢所有人的克隆速度。这类资产应优先放在对象存储或制品库中，通过版本号/校验和下载；确实需要和代码强绑定版本控制时，再使用 **Git LFS（Large File Storage）**，在 Git 仓库里只存轻量指针文件。

### 多工作树、子模块与仓库维护

**`git worktree`：同时在多个目录并行处理不同分支**

日常开发常遇到一个烦人的场景：你正在 `feat/new-engine` 分支写了一半代码，C++ 或 Rust 已经编译了一整套庞大的缓存，此时线上突然出了一个紧急 bug 需要切到 `main` 修复。直接 `git switch` 不仅要 `stash` 当前修改，还可能触发整个项目重新编译。

`git worktree` 允许你把**同一个本地仓库**的不同分支，同时检出到磁盘上多个独立目录，共享同一份 `.git` 对象库，互不干扰：

```shell
# 在上级目录新增一个 worktree，直接从 main 创建热修复分支
git worktree add ../repo-hotfix -b fix/urgent-crash main

# 查看当前所有 worktree
git worktree list

# 修复推送完成后，清理临时 worktree 目录
git worktree remove ../repo-hotfix
```

**`git submodule`：跨仓库依赖**

当项目必须直接嵌套另一个 Git 仓库的特定 commit 时，可以使用子模块（`git submodule add <url> <path>`）。父仓库并不保存子模块的代码文件，而是只记录**子模块的 URL 和精确的 commit 哈希**。克隆带子模块的仓库时记得加 `--recursive`，否则子目录会是空的：

```shell
git clone --recursive <url>
# 或在已克隆仓库中补拉子模块
git submodule update --init --recursive
```

> 经验上，能用语言包管理器（Cargo、npm、pip、vcpkg、Conan）或制品库解决的依赖，尽量不要用 `git submodule`；子模块的游离 HEAD 和嵌套更新容易给团队增加心智负担。

**仓库维护与安全目录：**

- **后台自动维护**：在大型活跃仓库中执行一次 `git maintenance start`，现代 Git 会通过系统定时任务在后台自动预计算 `commit-graph`、压缩打包对象与预取远端，显著加速 `git log` 和 `git status`。
- **`safe.directory` 检查**：从 Git 2.35.2 开始，如果当前用户不是仓库目录的所有者（常见于 Docker 容器挂载宿主机代码或共享服务器目录），Git 会出于安全考虑拒绝执行并报错 `dubious ownership`。确认目录可信后按提示放行即可：

```shell
git config --global --add safe.directory /path/to/repo
```

## 分支与版本处理：指针演化与时光倒流

分支管理是 Git 最强大的能力，也是最容易被误解的部分。只要记住一句话：**分支不是文件夹副本，只是一个指向某个 commit 的轻量指针**。

### 分支指针、`HEAD` 与游离态

在 `.git/refs/heads/` 下，每个分支实际上就是一个只有几十字节的小文件，里面只写了它指向的 commit 哈希。而 `HEAD` 是一个特殊指针，用来表示“你当前正站在哪里”：

- 正常状态下，`HEAD` 指向某个分支名（例如 `HEAD -> main -> C2`）。当你执行 `git commit` 生成 `C3` 时，Git 自动把 `main` 指针向前推进到 `C3`，`HEAD` 随之移动。
- 当你直接检出某个具体 commit 哈希或 tag 时，`HEAD` 直接指向那个 commit 而不指向任何分支，这就叫 **`detached HEAD`（游离 HEAD 状态）**。

```text
正常状态：                       游离 HEAD 状态：
C1 <--- C2 <--- C3               C1 <--- C2 <--- C3
                 ^                        ^       ^
               main                     HEAD    main
                 ^
               HEAD
```

在游离态下只读代码或跑测试完全没问题；如果你在游离态下做了新提交又想保留它们，只需要在离开前给当前位置挂一个新分支名：

```shell
git switch -c feat/saved-work
```

### 现代分支与文件操作：`switch` 和 `restore`

早年的 Git 把“切换分支”和“丢弃文件修改”都塞进了 `git checkout`，导致语义混乱、容易误删改动。从 Git 2.23 起，官方引入了两个职责清晰的新命令，**现在应作为首选**：

- **`git switch`**：只管分支切换与创建；
- **`git restore`**：只管恢复工作区或暂存区的文件内容。

| 目的 | 现代推荐命令 | 旧式写法（仍可用） |
| --- | --- | --- |
| 切换到已有分支 | `git switch main` | `git checkout main` |
| 创建并切换到新分支 | `git switch -c feat/auth` | `git checkout -b feat/auth` |
| 切回上一个所在分支 | `git switch -` | `git checkout -` |
| 丢弃工作区某文件的未暂存修改 | `git restore src/app.ts` | `git checkout -- src/app.ts` |
| 把文件移出暂存区（保留工作区改动） | `git restore --staged src/app.ts` | `git reset HEAD src/app.ts` |
| 从指定提交取回某个文件 | `git restore --source=main~1 src/app.ts` | `git checkout main~1 -- src/app.ts` |

管理分支的常用操作：

```shell
git branch                      # 列出本地分支
git branch -a                   # 列出本地与远程跟踪分支
git branch -m old-name new-name # 重命名分支
git branch -d feat/done         # 安全删除已合并分支
git branch -D feat/abandoned    # 强制删除未合并分支
git push origin --delete feat/done  # 删除远端分支
```

### 分支集成的三种方式：`merge`、`rebase` 与 `squash`

假设你从 `C1` 拉出特性分支 `feat` 做了 `C3`、`C4`，与此同时主分支 `main` 前进到了 `C2`：

```text
      C3 <--- C4   (feat)
     /
C1 <--- C2         (main)
```

把 `feat` 集成回 `main` 有三种常见形态：

**合并（`git merge`）**

- 如果 `main` 在这期间没有新提交，Git 默认执行 **Fast-forward（快进合并）**：直接把 `main` 指针挪到 `C4`，不产生额外合并提交，也绝不会冲突。
- 如果两边都前进了，Git 执行 **3-way merge（三方合并）**，以共同祖先 `C1` 为基准对比 `C2` 和 `C4`，生成一个新的合并提交 `M`（有两个父提交）。

```text
      C3 <--- C4
     /          \
C1 <--- C2 <---- M  (main)
```

日常使用 `git merge`（以及 `git pull`）时，可以通过三个选项精确控制快进行为：

| 选项 | 含义 | 适用场景 |
| --- | --- | --- |
| `--ff`（默认） | 能快进就快进，有分叉就做三方合并。 | 常规合并。 |
| `--ff-only` | **仅允许快进**；一旦发生分叉直接拒绝并报错，不创建合并提交。 | 同步主干（如 `git merge --ff-only upstream/main` 或配置 `pull.ff = only`），防止本地不小心产生意外的合并提交。 |
| `--no-ff` | 即使可以快进，也**强制创建一个合并提交**。 | 希望在主干历史里清晰保留“某个功能分支曾独立开发并合入”的轮廓。 |

**变基（`git rebase`）**

变基把 `feat` 上的改动提取出来，以 `main` 最新的 `C2` 为新基底重新应用一遍，生成全新的提交 `C3'` 和 `C4'`，从而得到一条完全线性的历史：

```text
C1 <--- C2 <--- C3' <--- C4'  (feat)
         ^
       main
```

```shell
# 在 feat 分支上，把当前分支变基到最新 main 之上
git fetch origin
git switch feat
git rebase origin/main
```

**压缩合并（Squash Merge）**

在 GitHub / GitLab 的 PR 合并按钮中非常常见：把特性分支里的所有提交压缩成**单个完整提交**落在 `main` 上，主干历史极简且每个 commit 对应一个独立需求或修复。

| 集成策略 | 历史形态 | 优点 | 缺点与注意点 |
| --- | --- | --- | --- |
| **Merge（含 `--no-ff`）** | 保留分叉与汇合拓扑 | 真实还原历史；绝不改写已有提交哈希。 | 并发分支多时提交图容易变得像“蜘蛛网”。 |
| **Rebase** | 干净线性历史 | 阅读日志、`git bisect` 排查问题极其顺畅。 | 改写了提交哈希；冲突需要按提交逐个解决。 |
| **Squash Merge** | 主干单提交线性历史 | 主干每个提交对应一个完整 PR，回滚整个功能极容易。 | 丢失特性分支内部的细粒度提交过程（通常 PR 页面仍可查）。 |

> **改写历史的黄金法则**：**永远不要对已经推送到远端、且他人可能基于其继续开发的公共分支（如 `main`、`release/*`）执行 `rebase` 或 `amend`。** 如果是在自己独占的特性分支上整理完提交后需要更新远端 PR，请使用更安全的：
>
> ```shell
> git push --force-with-lease --force-if-includes
> ```
>
> 与粗暴覆盖远端的 `--force` 不同，`--force-with-lease` 会先检查远端分支是否仍停在你上次 `fetch` 看到的那个提交，避免不小心把协作者刚推上去的代码覆盖掉。

### 深入理解 `git rebase` 与冲突处理

`git rebase` 之所以让人觉得复杂、一冲突就发慌，主要有两个原因：一是不知道它底层是**逐个提交循环重放**的，二是冲突时 `ours` / `theirs` 的指向和 `git merge` **正好相反**。把这两点拆开讲清楚，变基其实非常可控。

**底层究竟在做什么：切到新基底 + 逐个重放**

执行 `git switch feat && git rebase origin/main` 时，Git 并不是一次性把两条分支合并，而是按以下四步运行一个循环：

1. 找出 `feat` 和 `origin/main` 的共同祖先 `C1`，收集 `feat` 分支独有的待重放提交列表 `[C3, C4]`；
2. 将 `HEAD` 临时移动到目标基底 `origin/main`（`C2`），进入临时的游离状态——此时 `feat` 分支指针**仍停在原处 `C4`**，旧历史完好无损；
3. 按从旧到新的顺序，依次把 `C3`、`C4` 的改动像 `cherry-pick` 一样应用到当前 `HEAD` 上，分别生成全新哈希的 `C3'`、`C4'`；
4. 所有提交都成功重放后，Git 才把 `feat` 指针一次性挪到 `C4'`；旧的 `C3`、`C4` 并不会被立刻删除，而是保留在本地对象库与分支 `reflog` 中。

```mermaid
flowchart LR
    S["切到目标基底 C2"] --> A["应用下一个提交 Ci"]
    A --> C{"是否发生冲突？"}
    C -->|"无冲突"| N["生成新提交 Ci'"]
    C -->|"有冲突"| P["暂停：编辑文件 + git add"]
    P -->|"git rebase --continue"| N
    P -->|"改动已被包含：--skip"| M
    P -->|"解乱了随时放弃：--abort"| R["还原到变基前状态"]
    N --> M{"还有待重放提交？"}
    M -->|"有"| A
    M -->|"全部完成"| D["移动分支指针到最新提交"]
```

**最容易踩的坑：`rebase` 冲突里 `HEAD`（ours）和 incoming（theirs）是反的**

在 `git merge` 和 `git rebase` 中，冲突标记上下两段代表的代码角色完全相反。很多人在 VS Code 里随手点 `Accept Current Change`，结果把自己辛苦写的功能全删了，原因就在这里：

| 操作 | 冲突上半段 `HEAD`（`--ours` / Current） | 冲突下半段（`--theirs` / Incoming） |
| --- | --- | --- |
| 在 `feat` 上执行 `git merge origin/main` | 你当前分支 `feat` 的代码 | 合并进来的 `origin/main` 代码 |
| 在 `feat` 上执行 `git rebase origin/main` | **目标基底 `origin/main`（以及之前已重放完的提交）** | **当前正在重放的你自己的提交 `Ci`** |

原因很直观：在变基循环里，Git 已经先切到了 `origin/main` 作为当前的 `HEAD`，再把你的提交一个个往上贴。

如果你在 `~/.gitconfig` 中开启了前文推荐的 `merge.conflictStyle = zdiff3`，冲突块会同时给出三段信息，判断起来清晰得多：

```text
<<<<<<< HEAD
const timeoutMs = 5000 // origin/main 改成了 5000
||||||| parent of a1b2c3d (feat: tune retry timeout)
const timeoutMs = 1000 // 分叉前的原始值
=======
const timeoutMs = 3000 // 你自己的提交 a1b2c3d 改成了 3000
>>>>>>> a1b2c3d (feat: tune retry timeout)
```

看清 `|||||||` 中间的原始值后，就能立刻明白两边分别改了什么意图，而不用靠猜。

**变基冲突的标准处理步骤**

当终端提示 `CONFLICT (content): Merge conflict in ...` 并暂停时，按下面流程处理即可：

```shell
# 1. 查看当前处于第几个提交、哪些文件冲突（both modified）
git status

# 2. 打开冲突文件，根据业务逻辑合并代码，并彻底删除 <<<<<<< / ||||||| / ======= / >>>>>>> 标记
#    （编辑完最好顺手跑一下局部编译或单测确认语法和逻辑没问题）

# 3. 把解决好的文件加入暂存区，告诉 Git “这个文件我解完了”
git add src/config.ts

# 4. 继续重放下一个提交（注意：不要自己手动执行 git commit！）
git rebase --continue
```

过程中还有两个非常重要的“安全阀”命令：

- **`git rebase --skip`**：如果当前重放的这个提交，其修改已经被 `origin/main` 以同样方式实现过了，解决完冲突后暂存区可能变成空改动，此时按 Git 提示执行 `git rebase --skip` 跳过该提交即可。
- **`git rebase --abort`**：只要变基还没彻底结束，无论你已经解了几个提交、改得多乱，执行 `git rebase --abort` 都会**瞬间无损回退到开始变基之前的状态**，完全不用害怕试错。

**如果变基已经结束了，才发现中途冲突解错了怎么办？**

哪怕已经走完所有 `--continue` 结束了变基，原来的旧提交依然安全地留在本地 `.git` 里。稳妥的做法是先通过分支的 `reflog` 核对变基前的精确 SHA，创建一个临时恢复分支保住旧提交，确认内容无误后再决定是否回退当前分支：

```shell
# 1. 查看该分支指针的移动记录，找到 rebase 之前的那条提交哈希（如 a1b2c3d）
git reflog show feat

# 2. 先建一个恢复分支保住变基前的提交，并用 git log / git diff 核对
git branch recover/pre-rebase a1b2c3d
git log --oneline recover/pre-rebase -n 5

# 3. 确认工作区干净且旧历史无误后，再把当前分支回退到该位置（不再需要时可删掉临时分支）
git reset --hard recover/pre-rebase
```

> 有些资料会建议直接跑 `git reset --hard ORIG_HEAD`。虽然 `git rebase` 启动时会把原分支尖端写入 `ORIG_HEAD`，但 Git 官方手册明确指出，如果变基期间执行过 `git reset` 等会更新 `ORIG_HEAD` 的操作，它可能已经被覆盖；先用 `git reflog show <分支>` 核对再建分支保全，更不容易误操作。

**为什么同一个冲突会连续弹好几次？实战减负技巧**

这是变基最让人崩溃的体验：你的 `feat` 分支上有 10 个连续修改同一个函数的零碎提交，而 `main` 也改了这个函数。逐个重放时，第 1 个提交冲突解完，第 2 个、第 3 个提交因为都基于旧上下文，可能又接着报冲突。

工程上有三个非常实用的应对策略：

- **先合并本地零碎提交，再变基到主干**：如果 `feat` 上大部分都是 `"wip"`、`"fix typo"` 这类半成品提交，先用 `git rebase -i`（或 `git reset --soft $(git merge-base HEAD origin/main)` 后重新提交）把它们收拢成 1~2 个逻辑完整的提交，再执行 `git rebase origin/main`，同类冲突就只需要解一次。
- **开启 `rerere.enabled = true`**：Git 的 **Reuse Recorded Resolution** 机制会自动记住你在某个冲突上的解法；以后再遇到完全相同的冲突（例如多次变基或回滚重试），Git 会自动帮你填好解法。
- **长生命周期大分支果断改用 `merge`**：如果一个老分支拖了几个月、有几十个提交且与主干大面积交叉，强行逐个 rebase 反复解冲突不仅耗时还容易解错；此时直接 `git merge origin/main` 一次性解完冲突，或者在合入主干时采用 Squash Merge，往往更稳妥。

**交互式变基（`git rebase -i`）：整理本地提交历史**

除了同步主干代码，变基另一大高频用途是在提 PR 前用交互式模式修整自己的本地提交：

```shell
# 整理当前分支相对于 origin/main 的所有尚未合入提交
git rebase -i origin/main
```

Git 会打开编辑器列出待处理提交清单（从旧到新排列）：

```text
pick a1b2c3d feat(parser): add token scanner
reword e4f5g6h feat(parser): handle escape chars
fixup 7h8i9j0 wip: fix typo in scanner
squash 1k2l3m4 add unit tests for escape chars
drop 5n6o7p8 debug: temporary print logs
```

常用指令含义如下：

| 指令 | 简写 | 作用 |
| --- | --- | --- |
| `pick` | `p` | 保留该提交不变。 |
| `reword` | `r` | 保留改动，暂停让你修改提交说明。 |
| `edit` | `e` | 应用该提交后暂停，允许你补充修改文件或把大提交拆小，完事后 `git rebase --continue`。 |
| `squash` | `s` | 把当前提交合并进前一个提交，并重新编辑合并后的提交说明。 |
| `fixup` | `f` | 把当前提交合并进前一个提交，直接丢弃本条提交说明（适合整理 `"fix typo"`）。 |
| `drop` | `d` | 删除该提交（也可以直接删掉这一行）。 |

如果平时写代码时习惯用 `git commit --fixup <目标commit>` 来打小补丁，再配合前文配置的 `rebase.autoSquash = true`，执行 `git rebase -i origin/main` 时 Git 会自动把所有 `fixup!` 提交排到对应目标提交下方并标好 `fixup`，保存退出即可一键收尾。

**精准嫁接：`git rebase --onto`**

实际开发偶尔会遇到“切错基底”的情况：你基于还在评审中的 `feat-a` 切出了 `feat-b`，后来发现 `feat-b` 其实不依赖 `feat-a`，希望把 `feat-b` 独有的提交单独移植到 `main` 上：

```text
C1 <--- C2 (main)
  \
   A1 <--- A2 (feat-a)
             \
              B1 <--- B2 (feat-b)
```

此时直接 `git rebase main` 会把 `A1`、`A2` 也一起带过去；用 `--onto` 就能精确截取 `(feat-a, feat-b]` 这一段提交嫁接到 `main` 上：

```shell
# 语义：把从旧基底 feat-a 之后、到 feat-b 为止的提交，重新接到新基底 main 上
git rebase --onto main feat-a feat-b
```

完成后 `feat-b` 就干净地变成 `C1 <--- C2 <--- B1' <--- B2'`，不再夹杂 `feat-a` 的提交。

### 精准挑拣与临时暂存：`cherry-pick` 与 `stash`

- **`git cherry-pick <commit>`**：不想合并整条分支，只想把另一条分支上的某一个特定提交（例如某个关键 bug 修复）复制到当前分支：

```shell
git switch release/1.2
git cherry-pick <fix-commit-hash>
```

- **`git stash`**：正在改代码时被临时打断、需要把工作区恢复干净以便切换分支，但改动又半成品到不适合提交：

```shell
# 把已追踪修改和未追踪新文件（-u）一起暂存，并写清备注
git stash push -u -m "wip: refactor retry timeout"

# 查看暂存栈列表
git stash list

# 恢复最近一次暂存并从栈中删除（若想保留栈记录用 apply）
git stash pop
```

### 撤销、回退与“后悔药”

撤销操作前，先问自己一个问题：**我想撤销的改动目前处于哪一阶段？有没有推送到公共分支？**

| 所处阶段 | 推荐命令 | 效果与风险 |
| --- | --- | --- |
| 改动仅在工作区，想丢弃 | `git restore <file>` | 用暂存区覆盖工作区；**未提交的修改无法找回**。 |
| 改动已 `add` 到暂存区，想取消暂存 | `git restore --staged <file>` | 移出暂存区，保留工作区代码，安全。 |
| 已提交到本地，尚未推送，想回退指针 | `git reset --soft / --mixed / --hard <target>` | 移动当前分支指针，改写本地历史。 |
| 已推送到公共分支，想撤销影响 | `git revert <commit>` | 生成一个“反向补丁”的新提交抵消原提交，**不改写历史，团队协作最安全**。 |

`git reset` 的三个模式对应三棵树的变化，记住这张表就不会再用错：

| 模式 | 移动 `HEAD` 与分支指针 | 重置暂存区 | 重置工作区 | 典型用途 |
| --- | --- | --- | --- | --- |
| `--soft` | 是 | 否 | 否 | 撤回最近几次提交，保留所有改动在暂存区重新合并提交。 |
| `--mixed`（默认） | 是 | 是 | 否 | 撤回提交并取消暂存，保留代码在工作区继续修改。 |
| `--hard` | 是 | 是 | **是** | 彻底丢弃目标之后的所有提交与本地修改（执行前务必确认）。 |

**误操作救命稻草：`git reflog`**

只要内容曾经被 `commit` 过，即使你不小心执行了 `git reset --hard` 或误删了分支，对象在垃圾回收（默认保留数周）前依然躺在 `.git` 里。`git reflog` 记录了本机 `HEAD` 的每一次移动轨迹：

```shell
# 查看 HEAD 历史移动记录，找到误操作之前的哈希（如 HEAD@{2}）
git reflog

# 基于那个提交重建分支，或直接恢复当前分支过去
git switch -c recover-branch HEAD@{2}
```

### 版本发布标签（`tag`）与二分排障（`bisect`）

**用附注标签标记正式版本：**

Git 标签分为轻量标签（只是一个固定指针）和附注标签（独立对象，带作者、日期、发布说明与可选签名）。正式发版统一使用**附注标签**配合语义化版本号（SemVer：`vMAJOR.MINOR.PATCH`）：

```shell
# 创建附注标签
git tag -a v1.2.0 -m "Release v1.2.0: add streaming parser"

# 默认 git push 不会推送标签，需要显式推送
git push origin v1.2.0
```

**用 `git bisect` 自动定位引入 Bug 的提交：**

当你发现最新代码坏了、而两周前的 `v1.1.0` 是好的，中间隔了上百个提交，不需要肉眼一个个翻日志，直接让 Git 对提交历史做二分查找：

```shell
git bisect start
git bisect bad                 # 标记当前提交有问题
git bisect good v1.1.0         # 标记历史正常版本

# Git 会自动检出中间提交，测试后告诉它 good 或 bad，几轮即可精确定位
# 如果有自动化测试脚本，甚至可以全自动定位：
git bisect run ./scripts/repro_bug.sh

# 排查完毕后退出 bisect，回到原来的分支
git bisect reset
```

## Git 开发的常见规范与团队约定

个人写代码时，怎么提交只要自己看得懂就行；但一旦进入团队协作、开源维护或长期演进的工程项目，清晰的协作规范能让 Code Review、版本发布和线上回滚轻松一个数量级。

### 分支模型怎么选

不要盲目照搬最复杂的流程，分支模型应该匹配项目的发布节奏：

| 分支模型 | 核心结构 | 适用场景 |
| --- | --- | --- |
| **GitHub Flow**（最推荐起步） | 单一常驻分支 `main`（始终可构建、可部署）+ 短期功能/修复分支 + PR 审查合并。 | 绝大多数 Web 服务、内部工具、持续部署项目与个人项目。 |
| **Trunk-Based Development** | 极短生命周期分支（1~2 天内合入主干）或小步直推主干 + 自动化测试 + Feature Flag。 | CI/CD 完善、追求高频交付的成熟工程团队。 |
| **Git Flow** | `main` + `develop` + `feature/*` + `release/*` + `hotfix/*`。 | 需要同时维护多个历史发布版本（如 `v2.x` 与 `v3.x` 并行发补丁）的客户端、SDK 或嵌入式软件。 |

**常见分支命名约定**：使用全小写字母、斜杠分类和连字符分词，让分支用途一目了然，合并后及时删除：

- `feat/oauth-login`（新功能）
- `fix/memory-leak-decoder`（缺陷修复）
- `docs/update-api-guide`（文档）
- `refactor/split-storage-layer`（重构）
- `chore/bump-cmake-preset`（构建、依赖或杂项）

### 原子提交与 Conventional Commits 规范

好的提交历史像一本目录清晰的变更日志，而不是一团混杂着格式化、改 bug 和加功能的黑盒。

**原子提交（Atomic Commit）原则：**

- **一次提交只做一件逻辑完整的事**：不要把无关的格式调整、顺手重构和核心业务修复混在一个提交里，否则评审者很难看清关键改动，未来 `revert` 或 `cherry-pick` 也会牵连无辜代码。
- **尽量让每次提交都处于可编译状态**：这样 `git bisect` 才能顺利发挥作用。
- **多用 `git add -p`**：哪怕工作区同时改了两件事，也可以按代码块拆成两次干净的提交。

**Commit Message 规范（参考 [Conventional Commits](https://www.conventionalcommits.org/)）：**

```text
<type>(<可选 scope>): <简明扼要的变更摘要>

<可选正文：解释为什么要这么改、权衡了什么方案，而不是复述代码写了什么>

<可选页脚：关联 Issue 或声明破坏性变更，例如 Closes #142 / BREAKING CHANGE: ...>
```

常见 `type` 约定如下：

| `type` | 含义 | 示例 |
| --- | --- | --- |
| `feat` | 新增用户可见的功能 | `feat(cli): support json output format` |
| `fix` | 修复缺陷 | `fix(cache): handle expired token race condition` |
| `docs` | 仅修改文档或注释 | `docs: add git usage guide` |
| `refactor` | 既不修 bug 也不加功能的代码结构调整 | `refactor(net): extract retry policy` |
| `perf` | 性能优化 | `perf(index): replace linear scan with binary search` |
| `test` | 新增或修正测试代码 | `test(parser): add edge cases for utf-8 escapes` |
| `build` / `ci` | 构建系统、依赖或 CI 流水线变更 | `ci: cache build artifacts on github actions` |
| `style` | 不影响代码逻辑的格式化（空格、分号等） | `style: format python files with ruff` |
| `chore` | 其余不触及源码和测试的杂项维护 | `chore: update .gitignore for local presets` |

### Pull Request / Merge Request 协作规范

在 GitHub、GitLab 或企业私有平台上，团队通常通过 **分支保护规则（Branch Protection）** 守住主干质量：

1. **禁止直接 push 到 `main`**：所有改动必须通过特性分支提交 PR/MR 合入。
2. **强制通过状态检查与 Code Review**：至少通过自动化构建/测试（CI）和 1 位协作者审查后再合并。
3. **保持 PR 短小聚焦**：一个几百行以内的 PR 往往能在半小时内得到高质量评审；动辄几千行的巨型 PR 很难被真正审清楚。尚在讨论思路阶段可使用 **Draft PR** 提前对齐设计。
4. **冲突在本地解干净再更新 PR**：不要在网页编辑器里盲目解决复杂冲突；应在本地拉取最新主干（`git fetch origin && git rebase origin/main` 或 `git merge origin/main`），解完冲突、重新跑通测试后再推送。

### 安全底线与自动化门禁

- **绝不提交密钥与凭证**：API Key、数据库密码、私钥、`.env` 绝不能进入仓库。**如果不慎把密钥推到了远程仓库，第一件事不是去研究怎么删 Git 历史，而是立刻吊销并轮换泄露的密钥**——因为密钥一旦曝光就必须视为已泄露，之后再视情况清理历史。
- **提交签名（现代 SSH 方式）**：如果需要证明提交确实出自本人（在 GitHub/GitLab 上显示 `Verified` 标识），从 Git 2.34 开始可以直接复用现成的 SSH 密钥签名，比传统 GPG 轻量得多：

```shell
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519.pub
git config --global commit.gpgsign true
```

- **善用 Git Hooks 与 CI 兜底**：本地可以借助 `pre-commit`、`husky` 等工具在提交前自动跑代码格式化、lint 和密钥扫描（如 `gitleaks`）；同时牢记客户端 Hook 可以被 `--no-verify` 跳过，真正的质量与安全底线必须由服务端 CI 保障。

## 高频问题排查与救场

### 在 `main` 上直接写了一堆代码还没提交，但本来该开新分支

直接切新分支即可，未提交的改动会跟着带过去：

```shell
git switch -c feat/my-feature
```

### 已经在 `main` 上提交了 1 次，还没推送，想移到新分支

前提是从 `main` 出发，且 `main` 没有在另一个 `worktree` 中被检出。先切到新分支，再直接把未检出的 `main` 指针挪回上一次提交；这样不需要 `reset --hard`，已暂存、未暂存和未跟踪文件都会完整保留：

```shell
# 1. 基于当前提交创建并切到新分支
git switch -c feat/my-feature

# 2. 把未检出的 main 指针挪回上一次提交（不动工作区与暂存区）
git branch -f main HEAD~1
```

### `git push` 被拒绝，提示 `rejected (non-fast-forward)`

说明远端分支有了你本地没有的新提交（可能是别人合入了 PR，或你在另一台电脑推过）。先同步再推：

```shell
git pull --rebase
# 若有冲突，解决后 git add <冲突文件> && git rebase --continue
git push
```

### 合并或变基时遇到冲突不知所措

记住冲突只是一次普通的“暂停状态”，随时可以安全放弃重来；注意在 `rebase` 冲突里 `HEAD`（`ours`）是目标基底，下半段才是你正在重放的提交：

```shell
# 查看哪些文件存在冲突（标记为 UU / both modified）
git status

# 编辑文件解决冲突标记（<<<<<<< / ||||||| / ======= / >>>>>>>）后标记已解决
git add <已解决的文件>

# 继续完成流程（不要手动 git commit）
git merge --continue    # 如果是 merge 过程中
git rebase --continue   # 如果是 rebase 过程中；若该提交已被包含则用 git rebase --skip

# 如果解乱了，直接中止回到操作前状态
git merge --abort
git rebase --abort

# 如果已经结束 rebase 才发现解错了，先查分支 reflog 核对变基前的 SHA 并建恢复分支保住旧提交
git reflog show <分支名>
git branch recover/pre-rebase <变基前的SHA>
```

## 一页速查

```shell
# 起步与远端同步
git init -b main                        # 初始化本地仓库
git clone <url>                         # 克隆仓库
git fetch --prune                       # 安全同步远端状态并清理失效分支引用
git pull --rebase                       # 拉取并将本地提交变基到远端最新之上
git push -u origin <branch>             # 首次推送分支并建立跟踪关系

# 三棵树与快照提交
git status -sb                          # 紧凑查看工作区与暂存区状态
git diff / git diff --staged            # 查看未暂存 / 已暂存差异
git add -p                              # 按代码块精确暂存
git commit -m "type(scope): summary"    # 提交快照
git commit --amend                      # 修正尚未推送的最近一次提交
git log --oneline --graph --decorate --all  # 图形化查看分支提交历史

# 分支与版本演化
git switch <branch>                     # 切换分支
git switch -c <new-branch>              # 创建并切换新分支
git merge <branch>                      # 合并分支
git rebase origin/main                  # 将当前分支变基到最新主干
git rebase -i HEAD~3                    # 交互式整理最近 3 次本地提交
git cherry-pick <commit>                # 复制单个指定提交到当前分支
git stash push -u -m "note"             # 临时暂存工作区修改（含未追踪文件）
git worktree add ../dir -b <branch> main  # 开独立目录并行处理另一个分支
git tag -a v1.0.0 -m "Release v1.0.0"   # 创建正式版本附注标签

# 撤销与救场
git restore <file>                      # 丢弃工作区修改
git restore --staged <file>             # 取消暂存，保留工作区修改
git reset --mixed HEAD~1                # 回退未推送提交，改动保留在工作区
git revert <commit>                     # 安全撤销已推送的公共提交
git push --force-with-lease             # 整理个人分支历史后安全更新远端
git reflog                              # 查看 HEAD 移动历史找回误删提交
```

## 实用习惯清单

- **先看 `git status` 再动手**：不确定当前在哪个分支、工作区干不干净时，先看状态再执行合并、变基或回退。
- **小步、原子、说清“为什么”**：把格式化、重构与业务改动拆开提交，Commit Message 写明修改动机。
- **主干保持干净可运行**：日常在短期特性分支上开发，通过 PR/MR 合并回 `main`，合并后顺手删掉旧分支。
- **区分本地历史与公共历史**：本地未推的提交放心用 `amend` 和 `rebase -i` 整理；已推到公共分支的历史只用 `revert` 纠错，绝不强推覆盖。
- **让配置替你挡掉常见坑**：配好 `init.defaultBranch = main`、`fetch.prune = true`、`push.autoSetupRemote = true` 与 `merge.conflictStyle = zdiff3`，并用 `includeIf` 隔离个人与工作身份。
- **守住仓库边界与安全线**：构建产物和个人配置进 `.gitignore`，大文件走制品库或 LFS，密钥绝不入库。

## 官方参考

- [Pro Git（官方免费电子书，含中文版）](https://git-scm.com/book/zh/v2)
- [Git 官方参考手册](https://git-scm.com/docs)
- [Git 配置选项文档（`git-config`）](https://git-scm.com/docs/git-config)
- [Conventional Commits 规范](https://www.conventionalcommits.org/zh-hans/)
- [GitHub Docs：使用 SSH 连接到 GitHub](https://docs.github.com/zh/authentication/connecting-to-github-with-ssh)
