# Crashing By — 个人技术主页与笔记站

一个采用 **像素电路（Pixel & PCB Circuit）风格** 的个人技术网站，集中记录 GPU 编程、C++、高性能计算、LLM 推理系统、数学与算法推导笔记，以及隔屏对话式的面试指南。

## 主要特性

- **像素电路视觉体系**：融合点阵字体（Fusion Pixel SC / Press Start 2P）、缺角像素边框、像素图标与精灵图，支持**深色电路模式（Night Circuit）**与**浅色焊盘模式（Daylight PCB）**一键切换。
- **电子元件内部动态背景**：全屏 Canvas 渲染 PCB 走线、IC 芯片引脚、流动的电流脉冲，以及稀疏的 `01` / 十六进制字符流，支持鼠标感应与点击电脉冲效果（自动遵循系统减少动态偏好设置）。
- **结构化知识笔记库**：支持按专题与子分类目录浏览、关键词实时全文搜索、系列文章连续阅读、悬浮阅读目录（TOC）、阅读进度条、字号与宽屏阅读切换。
- **完整的 Markdown 技术写作能力**：内置 GFM 表格与任务列表、KaTeX 数学公式、Shiki 语法高亮（含行号 / 自动换行 / 一键复制）、Mermaid 图表渲染及 Obsidian 风格双链（`[[...]]`）。写作规范参见 [`docs/blog-writing/README.md`](docs/blog-writing/README.md)。
- **隔屏对话式面试指南**：独立的远程面试终端界面，将 C++ 手撕题与 AI Infra 面试问题呈现为隔着屏幕一问一答的对话体验，同时完整保留代码、公式与目录导航。
- **悬浮像素音乐播放器**：支持切歌、进度拖拽与音量调节的背景音乐模块。

## 技术栈

- **框架与构建**：React 19 + TypeScript + Vite 8 + React Router v7（HashRouter）
- **样式与字体**：Tailwind CSS v4 + 自定义像素 UI 原语 + `@fontsource/fusion-pixel-12px-proportional-sc` / `@fontsource/press-start-2p`
- **内容渲染**：`react-markdown`、`remark-gfm`、`remark-math`、`rehype-katex`、`shiki`、`mermaid`、`front-matter`
- **部署**：通过 GitHub Actions 自动构建并发布至 GitHub Pages（`crashingby.github.io`）

## 目录结构

```txt
├── docs/                  # 博客写作约定与文档说明
├── public/                # 静态资源与文章配图（blog-assets）
├── src/
│   ├── components/        # 通用组件（导航、文章列表、TOC、Markdown 渲染、音乐播放器等）
│   │   └── pixel/         # 像素图标/精灵图（PixelArt）与电路电流背景（CircuitBackground）
│   ├── content/
│   │   ├── blog/          # 按专题/分类组织的 Markdown 笔记
│   │   └── interview/     # C++ 与 AI Infra 面试指南内容
│   ├── data/              # 音乐播放列表等静态数据
│   ├── layouts/           # 面试对话室专用布局
│   ├── lib/               # 博客索引、面试指南加载、Markdown 标题解析与主题切换
│   ├── pages/             # 首页、笔记归档页、文章阅读页及面试指南页面
│   └── styles/            # 像素 UI 原语、Markdown、文章布局与对话室样式
└── .github/workflows/     # GitHub Pages 自动部署流程
```

## 本地开发

```bash
# 安装依赖
npm install

# 启动本地开发服务器
npm run dev

# 类型检查与生产构建
npm run build

# 代码规范检查
npm run lint

# 本地预览构建产物
npm run preview
```
