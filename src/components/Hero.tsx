import { Link } from 'react-router-dom'
import { getBlogPosts, getBlogTopics } from '../lib/blog'
import { Icon } from './Icon'

export function Hero() {
    const postCount = getBlogPosts().length
    const topicCount = getBlogTopics().length

    return (
        <section className="grid grid-cols-1 items-center gap-10 py-8 sm:py-14 lg:grid-cols-[minmax(0,1fr)_370px] lg:gap-12">
            <div className="space-y-6">
                <div className="inline-flex items-center gap-2.5 bg-panel-solid px-3 py-1.5 shadow-[inset_0_0_0_2px_var(--c-line-strong)]">
                    <span className="led" aria-hidden="true" />
                    <span className="font-pixel text-xs tracking-wider text-signal">
                        BUS_ACTIVE // PERSONAL FIELD NOTEBOOK
                    </span>
                </div>

                <h1 className="font-display text-3xl leading-[1.3] text-ink sm:text-5xl">
                    <span className="px-glitch inline-block">Crashing By</span>
                    <span className="px-cursor text-hot">.</span>
                </h1>

                <p className="font-pixel text-lg leading-relaxed text-ink sm:text-2xl">
                    个人笔记，希望能给自己快速回顾
                    <br />
                    <span className="text-signal">AI主导，尽量能留下自己的思考。</span>
                </p>

                <p className="max-w-xl text-sm leading-8 text-ink-dim sm:text-base">
                    我是 Crashing By，硕士在读。目前主要学习 C++、CUDA、GPU
                    底层架构与 AI 推理系统。把零散的知识点连成通路，让思考像电流一样清晰可循。
                </p>

                <div className="flex flex-wrap items-center gap-4 pt-2">
                    <Link to="/blog" className="px-btn">
                        <Icon name="folder" size={15} />
                        翻开笔记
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
                        看看我的项目
                        <Icon name="upRight" size={13} />
                    </a>
                </div>
            </div>

            <aside
                className="px-frame px-solid px-drop overflow-hidden"
                aria-label="笔记概览"
            >
                <div className="flex items-center justify-between border-b-[3px] border-line-strong bg-panel-2 px-4 py-2.5">
                    <div className="flex items-center gap-2">
                        <span className="h-2.5 w-2.5 bg-hot" />
                        <span className="h-2.5 w-2.5 bg-amber" />
                        <span className="h-2.5 w-2.5 bg-signal" />
                        <span className="ml-2 font-pixel text-xs text-ink">
                            CHIP://NOTEBOOK
                        </span>
                    </div>
                    <span className="font-mono text-[11px] text-ink-faint">
                        01 / ∞
                    </span>
                </div>

                <div className="space-y-5 p-5">
                    <div
                        className="border-2 border-dashed border-line-strong bg-screen p-4"
                        aria-hidden="true"
                    >
                        <div className="flex flex-wrap items-center justify-center gap-2 font-pixel text-xs">
                            <span className="bg-panel-solid px-2.5 py-1.5 text-volt shadow-[inset_0_0_0_2px_var(--c-volt)]">
                                THINK
                            </span>
                            <span className="text-signal">━━▸</span>
                            <span className="bg-panel-solid px-2.5 py-1.5 text-signal shadow-[inset_0_0_0_2px_var(--c-signal)]">
                                BUILD
                            </span>
                            <span className="text-signal">━━▸</span>
                            <span className="bg-panel-solid px-2.5 py-1.5 text-amber shadow-[inset_0_0_0_2px_var(--c-amber)]">
                                UNDERSTAND
                            </span>
                        </div>
                        <div className="mt-3 text-center font-mono text-[11px] text-ink-faint">
                            0x01: observe → question → iterate
                        </div>
                    </div>

                    <p className="font-pixel text-base leading-relaxed text-ink">
                        从一行代码，
                        <br />
                        到系统的全貌。
                    </p>

                    <div className="flex flex-wrap gap-2">
                        <span className="px-tag px-tag-signal">GPU Programming</span>
                        <span className="px-tag">C++ &amp; Systems</span>
                        <span className="px-tag px-tag-amber">AI Infrastructure</span>
                    </div>

                    <div className="px-divider" />

                    <div className="flex items-center justify-between font-pixel text-xs text-ink-dim">
                        <div className="flex items-center gap-4">
                            <span>
                                <strong className="font-display text-sm text-signal">
                                    {postCount}
                                </strong>{' '}
                                篇笔记
                            </span>
                            <span>
                                <strong className="font-display text-sm text-volt">
                                    {topicCount}
                                </strong>{' '}
                                个专题
                            </span>
                        </div>
                        <span className="inline-flex items-center gap-2 text-signal">
                            <span className="led" />
                            PWR ON
                        </span>
                    </div>
                </div>
            </aside>
        </section>
    )
}
