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

            <Link
                to="/interview"
                className="px-frame px-solid px-drop px-hover group block overflow-hidden"
            >
                <div className="grid grid-cols-1 items-center gap-6 p-6 md:grid-cols-[auto_1fr_auto]">
                    <div
                        className="flex items-center gap-3 self-start md:self-center"
                        aria-hidden="true"
                    >
                        <span className="grid h-14 w-14 place-items-center bg-screen shadow-[inset_0_0_0_2px_var(--c-hot)]">
                            <PixelSprite name="interviewer" size={38} />
                        </span>
                        <div className="chat-signal-line w-10" />
                        <span className="grid h-14 w-14 place-items-center bg-screen shadow-[inset_0_0_0_2px_var(--c-signal)]">
                            <PixelSprite name="me" size={38} />
                        </span>
                    </div>

                    <div className="space-y-1.5">
                        <h2 className="font-pixel text-xl text-ink group-hover:text-signal sm:text-2xl">
                            面试指南
                        </h2>
                        <p className="text-sm leading-7 text-ink-dim">
                            C++ 手撕题和 AI Infra 面试问答。
                        </p>
                    </div>

                    <span className="px-btn px-btn-sm self-start md:self-center">
                        查看指南 <Icon name="arrow" size={14} />
                    </span>
                </div>
            </Link>

            <section className="space-y-6">
                <div className="flex flex-wrap items-end justify-between gap-4 border-b-[3px] border-line-strong pb-4">
                    <h2 className="font-pixel text-2xl text-ink sm:text-3xl">
                        最近笔记
                    </h2>
                    <Link
                        to="/blog"
                        className="inline-flex items-center gap-2 font-pixel text-xs text-signal hover:underline"
                    >
                        全部笔记 <Icon name="arrow" size={14} />
                    </Link>
                </div>
                <PostList posts={getBlogPosts().slice(0, 4)} />
            </section>

            <ProjectPreview />
            <About />
        </div>
    )
}
