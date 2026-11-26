import { Icon } from './Icon'

const projects = [
    {
        title: 'GEMM 迭代优化',
        status: '已完成',
        desc: '沿着共享内存、异步拷贝与 Tensor Core 的路径，逐版本探索矩阵乘的性能边界。',
        tags: ['CUDA', 'Tensor Core'],
        href: 'https://gitee.com/hxy21211319/gemm-reseach',
    },
    {
        title: 'Reduce 迭代优化',
        status: '已完成',
        desc: '逐步优化 Reduce 算子，达到显卡最大吞吐的 90% 以上，提供 CuTe 与 Triton 实现。',
        tags: ['CuTe', 'Triton'],
        href: 'https://gitee.com/hxy21211319/reduce-research',
    },
    {
        title: 'AI 推理服务系统',
        status: '进行中',
        desc: '把 C++ 后端与 AI 部署连接起来，探索推理服务的工程实现。',
        tags: ['C++', 'AI Serving'],
        href: 'https://gitee.com/hxy21211319/InferenceServers',
    },
]

export function ProjectPreview() {
    return (
        <section className="scroll-mt-24 space-y-6" id="projects">
            <div className="flex flex-wrap items-end justify-between gap-4 border-b-[3px] border-line-strong pb-4">
                <div>
                    <p className="px-eyebrow">HARDWARE_MODULES // PROJECTS</p>
                    <h2 className="mt-2 font-pixel text-2xl text-ink sm:text-3xl">
                        动手做的事
                    </h2>
                </div>
                <span className="font-pixel text-xs text-ink-faint">
                    FROM_THEORY_TO_SILICON
                </span>
            </div>

            <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
                {projects.map((project, index) => {
                    const ongoing = project.status === '进行中'
                    return (
                        <a
                            className="px-frame px-solid px-hover group flex flex-col justify-between overflow-hidden"
                            key={project.title}
                            href={project.href}
                            target="_blank"
                            rel="noreferrer"
                        >
                            <div>
                                <div className="flex items-center justify-between border-b-2 border-line bg-panel-2 px-4 py-2 font-pixel text-xs">
                                    <span className="text-ink-faint">
                                        MOD_0{index + 1}
                                    </span>
                                    <span
                                        className={`inline-flex items-center gap-1.5 ${ongoing ? 'text-amber' : 'text-signal'}`}
                                    >
                                        <span
                                            className={`led ${ongoing ? 'led-amber' : ''}`}
                                            aria-hidden="true"
                                        />
                                        {project.status}
                                    </span>
                                </div>
                                <div className="space-y-3 p-5">
                                    <h3 className="flex items-center justify-between gap-2 font-pixel text-base text-ink group-hover:text-signal">
                                        <span>{project.title}</span>
                                        <Icon name="upRight" size={14} />
                                    </h3>
                                    <p className="text-sm leading-7 text-ink-dim">
                                        {project.desc}
                                    </p>
                                </div>
                            </div>

                            <div className="flex flex-wrap gap-2 border-t-2 border-dashed border-line px-5 py-3">
                                {project.tags.map((tag) => (
                                    <span className="px-tag" key={tag}>
                                        {tag}
                                    </span>
                                ))}
                            </div>
                        </a>
                    )
                })}
            </div>
        </section>
    )
}
