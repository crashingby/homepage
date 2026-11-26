import { useEffect } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Icon } from '../../components/Icon'
import { PixelSprite } from '../../components/pixel/PixelArt'
import { getInterviewChapters, getInterviewTracks } from '../../lib/interview'

const chapters = getInterviewChapters()
const tracks = getInterviewTracks()

export function InterviewIndexPage() {
    const [searchParams, setSearchParams] = useSearchParams()
    const query = searchParams.get('q') ?? ''
    const selectedTrack = tracks.find(
        (track) => track.slug === searchParams.get('track'),
    )
    const terms = query
        .toLocaleLowerCase()
        .trim()
        .split(/\s+/)
        .filter(Boolean)
    const filtered = chapters.filter((chapter) => {
        const text =
            `${chapter.title} ${chapter.summary} ${chapter.track.label} ${chapter.content}`.toLocaleLowerCase()
        return (
            (!selectedTrack || chapter.track.slug === selectedTrack.slug) &&
            terms.every((term) => text.includes(term))
        )
    })

    useEffect(() => {
        document.title = '面试指南 — Crashing By'
    }, [])

    function updateFilter(key: string, value: string) {
        const next = new URLSearchParams(searchParams)
        if (value) next.set(key, value)
        else next.delete(key)
        setSearchParams(next, { replace: true })
    }

    return (
        <div className="space-y-8">
            {/* Across-the-screen CRT Monitor Lobby */}
            <header className="chat-monitor overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b-[3px] border-line-strong bg-panel-2 px-4 py-2.5 font-pixel text-xs">
                    <span className="inline-flex items-center gap-2 text-hot">
                        <span className="led led-hot" />
                        CRT_LINK://REMOTE_INTERVIEW_LOBBY
                    </span>
                    <span className="font-mono text-[11px] text-signal">
                        SIGNAL: LOCKED · PING 12ms
                    </span>
                </div>

                <div className="relative space-y-6 p-5 sm:p-8">
                    <div className="px-scanlines absolute inset-0" aria-hidden="true" />

                    {/* Dual remote screens preview */}
                    <div className="relative grid grid-cols-1 items-center gap-4 md:grid-cols-[1fr_auto_1fr]">
                        <div className="border-2 border-hot bg-panel-solid p-4 shadow-[4px_4px_0_var(--c-shadow)]">
                            <div className="mb-3 flex items-center justify-between font-pixel text-[11px] text-hot">
                                <span>REMOTE // 面试官</span>
                                <span className="px-eq text-hot" aria-hidden="true">
                                    <i />
                                    <i />
                                    <i />
                                </span>
                            </div>
                            <div className="flex items-start gap-3">
                                <span className="grid h-14 w-14 shrink-0 place-items-center bg-screen shadow-[inset_0_0_0_2px_var(--c-hot)]">
                                    <PixelSprite name="interviewer" size={40} />
                                </span>
                                <p className="text-xs leading-6 text-ink">
                                    “你好，信号已连通。今天我们隔着屏幕聊聊 C++ 手撕题与 AI Infra 底层架构。”
                                </p>
                            </div>
                        </div>

                        <div
                            className="flex flex-row items-center justify-center gap-2 md:flex-col"
                            aria-hidden="true"
                        >
                            <span className="font-mono text-[10px] text-volt">
                                010110
                            </span>
                            <div className="chat-signal-line w-16 md:w-14" />
                            <span className="font-pixel text-[10px] text-signal">
                                LINKED
                            </span>
                        </div>

                        <div className="border-2 border-signal bg-panel-solid p-4 shadow-[4px_4px_0_var(--c-shadow)]">
                            <div className="mb-3 flex items-center justify-between font-pixel text-[11px] text-signal">
                                <span>LOCAL // Crashing By</span>
                                <span className="inline-flex items-center gap-1.5">
                                    <span className="led" /> READY
                                </span>
                            </div>
                            <div className="flex items-start gap-3">
                                <span className="grid h-14 w-14 shrink-0 place-items-center bg-screen shadow-[inset_0_0_0_2px_var(--c-signal)]">
                                    <PixelSprite name="me" size={40} />
                                </span>
                                <p className="text-xs leading-6 text-ink">
                                    “收到！共享屏幕、公式白板和代码终端都准备好了，可以开始提问。”
                                </p>
                            </div>
                        </div>
                    </div>

                    <div className="relative flex flex-wrap items-end justify-between gap-4 border-t-2 border-dashed border-line-strong pt-5">
                        <div className="space-y-1.5">
                            <h1 className="font-pixel text-2xl text-ink sm:text-3xl">
                                面试指南 · 隔屏对话室
                                <span className="px-cursor text-signal">_</span>
                            </h1>
                            <p className="text-sm text-ink-dim">
                                共{' '}
                                <strong className="font-mono text-volt">
                                    {String(tracks.length).padStart(2, '0')}
                                </strong>{' '}
                                个专题 ·{' '}
                                <strong className="font-mono text-signal">
                                    {String(chapters.length).padStart(2, '0')}
                                </strong>{' '}
                                个对话频道
                            </p>
                        </div>

                        {chapters[0] && (
                            <Link to={chapters[0].path} className="px-btn">
                                <Icon name="send" size={14} />
                                接入首个频道
                                <Icon name="arrow" size={14} />
                            </Link>
                        )}
                    </div>
                </div>
            </header>

            {/* Channel Selector */}
            <section
                className="space-y-5"
                aria-labelledby="interview-catalog-title"
            >
                <div className="flex flex-wrap items-baseline justify-between gap-3 border-b-[3px] border-line-strong pb-3">
                    <h2
                        id="interview-catalog-title"
                        className="font-pixel text-xl text-ink"
                    >
                        选择一个面试频道
                    </h2>
                    <p
                        className="font-pixel text-xs text-ink-dim"
                        role="status"
                    >
                        {query || selectedTrack ? '找到' : '共'}{' '}
                        <span className="text-signal">{filtered.length}</span>{' '}
                        个频道
                    </p>
                </div>

                <label className="px-input">
                    <span className="font-pixel text-xs text-signal">
                        find&gt;
                    </span>
                    <Icon name="search" size={16} />
                    <input
                        type="search"
                        aria-label="搜索面试指南"
                        placeholder="搜索面试问题、关键词或代码…"
                        value={query}
                        onChange={(event) =>
                            updateFilter('q', event.target.value)
                        }
                    />
                    {query && (
                        <button
                            type="button"
                            className="grid h-7 w-7 place-items-center text-ink-dim hover:bg-signal hover:text-on-signal"
                            aria-label="清空搜索"
                            onClick={() => updateFilter('q', '')}
                        >
                            <Icon name="close" size={14} />
                        </button>
                    )}
                </label>

                <div
                    className="flex flex-wrap gap-2"
                    role="group"
                    aria-label="筛选面试专题"
                >
                    <button
                        type="button"
                        className="px-btn px-btn-ghost px-btn-sm"
                        aria-pressed={!selectedTrack}
                        onClick={() => updateFilter('track', '')}
                    >
                        全部频道
                    </button>
                    {tracks.map((track) => (
                        <button
                            key={track.slug}
                            type="button"
                            className="px-btn px-btn-ghost px-btn-sm"
                            aria-pressed={selectedTrack?.slug === track.slug}
                            onClick={() => updateFilter('track', track.slug)}
                        >
                            {track.label}
                        </button>
                    ))}
                </div>

                {filtered.length ? (
                    <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
                        {tracks.map((track, index) => {
                            const trackChapters = filtered.filter(
                                (chapter) => chapter.track.slug === track.slug,
                            )
                            if (!trackChapters.length) return null
                            return (
                                <section
                                    className="px-frame px-solid px-drop flex flex-col overflow-hidden"
                                    key={track.slug}
                                    aria-labelledby={`track-${track.slug}`}
                                >
                                    <div className="flex items-center justify-between border-b-[3px] border-line-strong bg-panel-2 px-4 py-2.5 font-pixel text-xs">
                                        <span className="inline-flex items-center gap-2 text-volt">
                                            <Icon
                                                name={
                                                    track.slug === 'cpp'
                                                        ? 'code'
                                                        : 'layers'
                                                }
                                                size={15}
                                            />
                                            {track.caption}
                                        </span>
                                        <span className="font-mono text-ink-faint">
                                            CH_0{index + 1}
                                        </span>
                                    </div>

                                    <div className="flex-1 space-y-4 p-5">
                                        <div>
                                            <h3
                                                id={`track-${track.slug}`}
                                                className="font-pixel text-xl text-ink"
                                            >
                                                {track.label}
                                            </h3>
                                            <p className="mt-1.5 text-sm leading-7 text-ink-dim">
                                                {track.description}
                                            </p>
                                        </div>

                                        <div className="space-y-3">
                                            {trackChapters.map((chapter) => (
                                                <Link
                                                    to={chapter.path}
                                                    className="px-frame px-frame-thin px-hover group block bg-screen p-4"
                                                    key={chapter.path}
                                                >
                                                    <div className="flex items-center justify-between gap-3">
                                                        <h4 className="flex items-center gap-2 font-pixel text-sm text-ink group-hover:text-signal">
                                                            <span className="led" />
                                                            {chapter.title}
                                                        </h4>
                                                        <span className="inline-flex items-center gap-1 font-pixel text-[11px] text-signal">
                                                            接入
                                                            <Icon
                                                                name="arrow"
                                                                size={12}
                                                            />
                                                        </span>
                                                    </div>
                                                    {chapter.summary && (
                                                        <p className="mt-2 text-xs leading-6 text-ink-dim">
                                                            {chapter.summary}
                                                        </p>
                                                    )}
                                                </Link>
                                            ))}
                                        </div>
                                    </div>
                                </section>
                            )
                        })}
                    </div>
                ) : (
                    <div className="px-frame px-solid px-empty">
                        <Icon
                            name="search"
                            size={30}
                            className="text-signal"
                        />
                        <h3 className="font-pixel text-lg text-ink">
                            没有找到相关面试频道
                        </h3>
                        <p className="text-sm text-ink-dim">
                            试试其他关键词，或查看全部专题。
                        </p>
                        <button
                            type="button"
                            className="px-btn px-btn-ghost px-btn-sm mt-2"
                            onClick={() =>
                                setSearchParams({}, { replace: true })
                            }
                        >
                            重置筛选
                        </button>
                    </div>
                )}
            </section>
        </div>
    )
}
