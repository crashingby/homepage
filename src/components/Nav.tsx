import { NavLink } from 'react-router-dom'
import { useTheme } from '../lib/theme'
import { Icon } from './Icon'

function navTabClass({ isActive }: { isActive: boolean }) {
    return [
        'inline-flex items-center gap-1.5 px-2.5 py-1.5 font-pixel text-xs leading-none transition-colors sm:px-3 sm:py-2',
        isActive
            ? 'bg-signal text-on-signal shadow-[inset_-2px_-2px_0_rgb(0_0_0/0.25),inset_2px_2px_0_rgb(255_255_255/0.25)]'
            : 'text-ink-dim hover:bg-panel-2 hover:text-signal',
    ].join(' ')
}

export function Nav() {
    const { theme, toggleTheme } = useTheme()
    return (
        <header className="site-header sticky top-0 z-40 border-b-[3px] border-line-strong bg-panel backdrop-blur-xs">
            <nav
                className="mx-auto flex min-h-16 w-[min(1200px,calc(100%-24px))] items-center justify-between gap-3 sm:min-h-[72px] sm:w-[min(1200px,calc(100%-64px))]"
                aria-label="主导航"
            >
                <NavLink
                    to="/"
                    className="group flex items-center gap-2.5 sm:gap-3"
                    aria-label="Crashing By 首页"
                >
                    <span className="px-frame px-frame-thin px-solid grid h-9 w-9 place-items-center font-display text-[11px] text-signal group-hover:bg-signal group-hover:text-on-signal sm:h-10 sm:w-10">
                        cb
                    </span>
                    <span className="hidden flex-col sm:flex">
                        <span className="font-pixel text-sm leading-tight text-ink group-hover:text-signal">
                            Crashing By
                        </span>
                        <span className="font-mono text-[10px] tracking-wider text-ink-faint">
                            SYS://PCB_NOTEBOOK
                        </span>
                    </span>
                </NavLink>

                <div className="flex items-center gap-1 sm:gap-2">
                    <NavLink to="/" end className={navTabClass}>
                        首页
                    </NavLink>
                    <NavLink to="/blog" className={navTabClass}>
                        笔记
                    </NavLink>
                    <NavLink to="/interview" className={navTabClass}>
                        面试指南
                    </NavLink>
                    <a
                        href="https://github.com/crashingby"
                        target="_blank"
                        rel="noreferrer"
                        className="hidden items-center gap-1.5 px-3 py-2 font-pixel text-xs text-ink-dim hover:bg-panel-2 hover:text-volt md:inline-flex"
                    >
                        GitHub <Icon name="upRight" size={12} />
                    </a>
                    <span
                        className="mx-1 hidden h-5 w-[2px] bg-line-strong sm:block"
                        aria-hidden="true"
                    />
                    <button
                        type="button"
                        className="px-btn px-btn-ghost px-btn-icon"
                        onClick={toggleTheme}
                        aria-label={
                            theme === 'light' ? '切换深色电路模式' : '切换浅色焊盘模式'
                        }
                        title={
                            theme === 'light' ? '切换深色电路模式' : '切换浅色焊盘模式'
                        }
                    >
                        <Icon name={theme === 'light' ? 'moon' : 'sun'} size={16} />
                    </button>
                </div>
            </nav>
        </header>
    )
}
