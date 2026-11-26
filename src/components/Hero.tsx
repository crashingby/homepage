import { Link } from 'react-router-dom'
import { getBlogPosts, getBlogTopics } from '../lib/blog'
import { Icon } from './Icon'

export function Hero() {
    const postCount = getBlogPosts().length
    const topicCount = getBlogTopics().length

    return (
        <section className="grid grid-cols-1 items-center gap-10 py-8 sm:py-14 lg:grid-cols-[minmax(0,1fr)_370px] lg:gap-12">
            <div className="space-y-6">
                <h1 className="font-display text-3xl leading-[1.3] text-ink sm:text-5xl">
                    <span className="px-glitch inline-block">Crashing By</span>
                </h1>

                <div className="max-w-xl space-y-2 text-sm leading-8 text-ink-dim sm:text-base">
                    <p>我目前在读硕士，主要学习 C++、CUDA、GPU 架构和大模型推理系统。</p>
                    <p>这里放的是我的学习笔记、项目记录和面试复盘。</p>
                </div>

                <div className="flex flex-wrap items-center gap-4 pt-2">
                    <Link to="/blog" className="px-btn">
                        <Icon name="folder" size={15} />
                        查看笔记
                        <Icon name="arrow" size={14} />
                    </Link>
                    <a
                        href="#projects"
                        className="px-btn px-btn-ghost"
                        onClick={(event) => {
                            event.preventDefault()
                            document
                                .getElementById('projects')
                                ?.scrollIntoView({ behavior: 'smooth' })
                        }}
                    >
                        <Icon name="chip" size={15} />
                        查看项目
                        <Icon name="upRight" size={13} />
                    </a>
                </div>
            </div>

            <aside
                className="px-frame px-solid px-drop overflow-hidden"
                aria-label="笔记概览"
            >
                <div className="flex items-center gap-3 border-b-[3px] border-line-strong bg-panel-2 px-4 py-2.5">
                    <div className="flex items-center gap-2" aria-hidden="true">
                        <span className="h-2.5 w-2.5 bg-hot" />
                        <span className="h-2.5 w-2.5 bg-amber" />
                        <span className="h-2.5 w-2.5 bg-signal" />
                    </div>
                    <span className="font-pixel text-xs text-ink">笔记概览</span>
                </div>

                <div className="grid grid-cols-2 gap-4 p-5 font-pixel text-sm text-ink-dim">
                    <span>
                        <strong className="font-display text-lg text-signal">
                            {postCount}
                        </strong>{' '}
                        篇笔记
                    </span>
                    <span>
                        <strong className="font-display text-lg text-volt">
                            {topicCount}
                        </strong>{' '}
                        个专题
                    </span>
                </div>
            </aside>
        </section>
    )
}
