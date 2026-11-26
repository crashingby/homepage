import { useEffect } from 'react'
import { Link } from 'react-router-dom'
import { About } from '../components/About'
import { Hero } from '../components/Hero'
import { Icon } from '../components/Icon'
import { PixelSprite } from '../components/pixel/PixelArt'
import { ProjectPreview } from '../components/ProjectPreview'
import { PostList } from '../components/PostList'
import { getBlogPosts } from '../lib/blog'

export function HomePage() {
    useEffect(() => {
        document.title = 'Crashing By — 技术与日常'
    }, [])

    return (
        <div className="space-y-16 sm:space-y-20">
            <Hero />

            {/* Remote Screen Interview Portal */}
            <Link
                to="/interview"
                className="px-frame px-solid px-drop px-hover group block overflow-hidden"
            >
                <div className="flex flex-wrap items-center justify-between gap-2 border-b-[3px] border-line-strong bg-panel-2 px-4 py-2 font-pixel text-xs">
                    <span className="inline-flex items-center gap-2 text-hot">
                        <span className="led led-hot" />
                        REMOTE_CHANNEL // THE INTERVIEW HANDBOOK
                    </span>
                    <span className="font-mono text-[11px] text-ink-faint">
                        LINK: READY · 60Hz CRT
                    </span>
                </div>
                <div className="grid grid-cols-1 items-center gap-6 p-6 md:grid-cols-[auto_1fr_auto]">
                    <div
                        className="flex items-center gap-3 self-start md:self-center"
                        aria-hidden="true"
                    >
                        <span className="grid h-14 w-14 place-items-center bg-screen shadow-[inset_0_0_0_2px_var(--c-hot)]">
                            <PixelSprite name="interviewer" size={38} />
                        </span>
                        <div className="flex flex-col items-center gap-1">
                            <span className="font-mono text-[10px] text-signal">
                                0101
                            </span>
                            <div className="chat-signal-line w-10" />
                        </div>
                        <span className="grid h-14 w-14 place-items-center bg-screen shadow-[inset_0_0_0_2px_var(--c-signal)]">
                            <PixelSprite name="me" size={38} />
                        </span>
                    </div>

                    <div className="space-y-1.5">
                        <h2 className="font-pixel text-xl text-ink group-hover:text-signal sm:text-2xl">
                            面试指南 · 隔屏对话室
                        </h2>
                        <p className="text-sm leading-7 text-ink-dim">
                            C++ 手撕题与 AI Infra 高频面试问题，以隔着屏幕一问一答的方式集中复盘。
                        </p>
                    </div>

                    <span className="px-btn px-btn-sm self-start md:self-center">
                        接入对话 <Icon name="arrow" size={14} />
                    </span>
                </div>
            </Link>

            {/* Recent Writing */}
            <section className="space-y-6">
                <div className="flex flex-wrap items-end justify-between gap-4 border-b-[3px] border-line-strong pb-4">
                    <div>
                        <p className="px-eyebrow">RECENT_WRITING // LOGS</p>
                        <h2 className="mt-2 flex flex-wrap items-baseline gap-x-4 gap-y-1 font-pixel text-2xl text-ink sm:text-3xl">
                            最近的笔记
                            <span className="font-sans text-sm font-normal text-ink-dim">
                                持续记录，慢慢理解。
                            </span>
                        </h2>
                    </div>
                    <Link
                        to="/blog"
                        className="inline-flex items-center gap-2 font-pixel text-xs text-signal hover:underline"
                    >
                        全部笔记 <Icon name="arrow" size={14} />
                    </Link>
                </div>
                <PostList posts={getBlogPosts().slice(0, 4)} numbered />
            </section>

            <ProjectPreview />
            <About />
        </div>
    )
}
