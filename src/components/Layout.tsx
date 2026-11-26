import { useEffect } from 'react'
import { Link, Outlet, useLocation } from 'react-router-dom'
import { Nav } from './Nav'
import { MusicPlayer } from './MusicPlayer'

export function Layout() {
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
            <main
                className="app-shell mx-auto w-[min(1140px,calc(100%-28px))] flex-1 py-6 outline-none sm:w-[min(1140px,calc(100%-64px))] sm:py-10"
                id="main-content"
                tabIndex={-1}
            >
                <Outlet />
            </main>
            <footer className="site-footer mx-auto mt-10 w-[min(1140px,calc(100%-28px))] border-t-[3px] border-dashed border-line-strong pb-24 pt-7 sm:w-[min(1140px,calc(100%-64px))]">
                <div className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
                    <Link
                        to="/"
                        className="group flex flex-wrap items-center gap-x-4 gap-y-1"
                    >
                        <span className="font-display text-sm text-ink group-hover:text-signal">
                            CRASHING_BY
                        </span>
                        <span className="font-pixel text-xs text-ink-dim">
                            记录、理解，再向前一点。
                        </span>
                    </Link>
                    <div className="flex items-center gap-3 font-pixel text-xs text-ink-faint">
                        <span className="led" aria-hidden="true" />
                        <span>GPU · CUDA · SYSTEMS · LIFE</span>
                    </div>
                </div>
            </footer>
            <MusicPlayer />
        </div>
    )
}
