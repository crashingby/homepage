import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { Icon } from '../components/Icon'
import { Nav } from '../components/Nav'
import { PixelSprite } from '../components/pixel/PixelArt'
import { getInterviewChapters, getInterviewTracks } from '../lib/interview'

const tracks = getInterviewTracks()
const chapters = getInterviewChapters()

function InterviewSidebar() {
    const [menuOpen, setMenuOpen] = useState(false)

    return (
        <aside className="px-frame px-frame-thin px-solid overflow-hidden lg:sticky lg:top-24 lg:self-start">
            <div className="flex items-center justify-between border-b-2 border-line-strong bg-panel-2 px-3.5 py-2.5 font-pixel text-xs">
                <span className="inline-flex items-center gap-2 text-hot">
                    <span className="led led-hot" />
                    COMM_CHANNELS
                </span>
                <button
                    type="button"
                    className="inline-flex items-center gap-1.5 text-ink-dim hover:text-signal lg:hidden"
                    aria-expanded={menuOpen}
                    aria-controls="interview-sidebar-nav"
                    onClick={() => setMenuOpen(!menuOpen)}
                >
                    <span>{menuOpen ? '收起' : '频道列表'}</span>
                    <Icon name={menuOpen ? 'close' : 'list'} size={14} />
                </button>
                <span className="hidden font-mono text-[10px] text-ink-faint lg:inline">
                    {chapters.length} ONLINE
                </span>
            </div>

            <nav
                id="interview-sidebar-nav"
                aria-label="面试指南导航"
                className={`${menuOpen ? 'block' : 'hidden'} space-y-4 p-3 lg:block`}
            >
                <NavLink
                    to="/interview"
                    end
                    onClick={() => setMenuOpen(false)}
                    className={({ isActive }) =>
                        `flex items-center justify-between gap-2 px-3 py-2 font-pixel text-xs transition-colors ${
                            isActive
                                ? 'bg-signal text-on-signal'
                                : 'bg-panel-2 text-ink hover:text-signal'
                        }`
                    }
                >
                    <span className="inline-flex items-center gap-2">
                        <Icon name="terminal" size={14} />
                        面试大厅 / LOBBY
                    </span>
                    <Icon name="chevron" size={11} />
                </NavLink>

                {tracks.map((track, index) => (
                    <div className="space-y-1.5" key={track.slug}>
                        <p className="flex items-center gap-2 px-2 pt-1 font-pixel text-[11px] text-ink-faint">
                            <span className="font-mono text-volt">
                                0{index + 1}
                            </span>
                            <span>{track.label}</span>
                        </p>
                        <div className="space-y-1">
                            {chapters
                                .filter(
                                    (chapter) =>
                                        chapter.track.slug === track.slug,
                                )
                                .map((chapter) => (
                                    <NavLink
                                        key={chapter.path}
                                        to={chapter.path}
                                        onClick={() => setMenuOpen(false)}
                                        className={({ isActive }) =>
                                            `flex items-center justify-between gap-2 px-3 py-2 font-pixel text-xs transition-colors ${
                                                isActive
                                                    ? 'bg-signal text-on-signal'
                                                    : 'text-ink-dim hover:bg-panel-2 hover:text-signal'
                                            }`
                                        }
                                    >
                                        <span className="flex min-w-0 items-center gap-2">
                                            <span
                                                className="h-2 w-2 shrink-0 bg-current opacity-80"
                                                aria-hidden="true"
                                            />
                                            <span className="truncate">
                                                {chapter.title}
                                            </span>
                                        </span>
                                        <Icon name="chevron" size={11} />
                                    </NavLink>
                                ))}
                        </div>
                    </div>
                ))}

                <div className="space-y-3 border-t-2 border-dashed border-line pt-3">
                    <div className="flex items-center gap-2.5 bg-screen p-2.5 shadow-[inset_0_0_0_2px_var(--c-line)]">
                        <PixelSprite name="interviewer" size={28} />
                        <p className="font-pixel text-[11px] leading-relaxed text-ink-dim">
                            理解原理，写出实现。
                            <br />
                            隔屏把思路讲清楚。
                        </p>
                    </div>
                    <Link
                        to="/"
                        className="inline-flex items-center gap-1.5 px-2 font-pixel text-xs text-ink-dim hover:text-signal"
                    >
                        <Icon name="back" size={13} /> 返回个人主页
                    </Link>
                </div>
            </nav>
        </aside>
    )
}

export function InterviewLayout() {
    const { pathname } = useLocation()

    useEffect(() => {
        window.scrollTo({ top: 0, behavior: 'instant' })
    }, [pathname])

    return (
        <div className="relative z-10 flex min-h-svh flex-col">
            <a
                className="skip-link"
                href="#main-content"
                onClick={(event) => {
                    event.preventDefault()
                    document.getElementById('main-content')?.focus()
                }}
            >
                跳至正文
            </a>
            <Nav />
            <div className="mx-auto grid w-[min(1340px,calc(100%-24px))] flex-1 grid-cols-1 gap-6 py-6 sm:w-[min(1340px,calc(100%-56px))] sm:py-8 lg:grid-cols-[260px_minmax(0,1fr)]">
                <InterviewSidebar key={pathname} />
                <main
                    className="min-w-0 outline-none"
                    id="main-content"
                    tabIndex={-1}
                >
                    <Outlet />
                </main>
            </div>
            <footer className="site-footer mx-auto mt-10 w-[min(1340px,calc(100%-24px))] border-t-[3px] border-dashed border-line-strong pb-12 pt-6 sm:w-[min(1340px,calc(100%-56px))]">
                <div className="flex flex-wrap items-center justify-between gap-4 font-pixel text-xs">
                    <Link to="/" className="text-ink hover:text-signal">
                        CRASHING_BY{' '}
                        <span className="text-ink-faint">/ 面试对话室</span>
                    </Link>
                    <span className="text-ink-faint">理解 · 实现 · 表达</span>
                </div>
            </footer>
        </div>
    )
}
