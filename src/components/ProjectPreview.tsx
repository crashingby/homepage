import { Icon } from './Icon'

const projects = [
    {
        title: 'GEMM 迭代优化',
        status: '已完成',
        desc: '用共享内存、异步拷贝和 Tensor Core 逐步优化 CUDA 矩阵乘法。',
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
        desc: '用 C++ 开发后端并部署模型，提供推理服务。',
        tags: ['C++', 'AI Serving'],
        href: 'https://gitee.com/hxy21211319/InferenceServers',
    },
]

export function ProjectPreview() {
    return (
        <section className="scroll-mt-24 space-y-6" id="projects">
            <h2 className="border-b-[3px] border-line-strong pb-4 font-pixel text-2xl text-ink sm:text-3xl">
                项目
            </h2>

            <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
                {projects.map((project) => {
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
                                <div className="flex items-center justify-end border-b-2 border-line bg-panel-2 px-4 py-2 font-pixel text-xs">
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
