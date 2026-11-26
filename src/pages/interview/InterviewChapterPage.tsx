import { useEffect, useMemo, useState } from 'react'
import { Link, useLocation, useParams } from 'react-router-dom'
import { ArticleTOC } from '../../components/ArticleTOC'
import { Icon } from '../../components/Icon'
import { MarkdownPost } from '../../components/MarkdownPost'
import { PixelSprite } from '../../components/pixel/PixelArt'
import {
    getInterviewChapter,
    getInterviewChapters,
    type InterviewChapter,
} from '../../lib/interview'
import { getMarkdownHeadings } from '../../lib/markdown'
import { useReadingProgress } from '../../lib/useReadingProgress'

function Chapter({ chapter }: { chapter: InterviewChapter }) {
    const { hash } = useLocation()
    const [largeText, setLargeText] = useState(false)
    const allHeadings = useMemo(
        () => getMarkdownHeadings(chapter.content),
        [chapter.content],
    )
    const duplicateTitle =
        allHeadings[0]?.level === 1 &&
        allHeadings[0].title.replace(/[*`_]/g, '').trim() ===
            chapter.title.trim()
            ? allHeadings[0]
            : undefined
    const headings = useMemo(
        () =>
            allHeadings.filter(
                (heading) =>
                    heading.id !== duplicateTitle?.id && heading.level <= 4,
            ),
        [allHeadings, duplicateTitle?.id],
    )
    const { activeId, progress } = useReadingProgress(headings)
    const chapters = getInterviewChapters()
    const index = chapters.findIndex((item) => item.path === chapter.path)
    const previous = chapters[index - 1]
    const next = chapters[index + 1]

    useEffect(() => {
        document.title = `${chapter.title} — 面试指南 — Crashing By`
    }, [chapter.title])

    useEffect(() => {
        if (!hash) return
        let id = hash.slice(1)
        try {
            id = decodeURIComponent(id)
        } catch {
            /* Keep malformed fragments readable. */
        }
        const timer = window.setTimeout(() => {
            document.getElementById(id)?.scrollIntoView({
                block: 'start',
                behavior: 'instant',
            })
        }, 100)
        return () => window.clearTimeout(timer)
    }, [hash])

    return (
        <div className="space-y-5">
            <div
                className="reading-progress"
                style={{ width: `${progress}%` }}
                aria-hidden="true"
            />

            <nav
                className="article-breadcrumb flex flex-wrap items-center gap-2 font-pixel text-xs text-ink-dim"
                aria-label="面包屑"
            >
                <span className="text-hot">~/interview/</span>
                <Link to="/interview" className="hover:text-signal">
                    大厅
                </Link>
                <Icon name="chevron" size={11} className="text-ink-faint" />
                <Link
                    to={`/interview?track=${encodeURIComponent(chapter.track.slug)}`}
                    className="hover:text-volt"
                >
                    {chapter.track.label}
                </Link>
                <Icon name="chevron" size={11} className="text-ink-faint" />
                <span aria-current="page" className="text-ink">
                    {chapter.title}
                </span>
            </nav>

            <div className="article-layout">
                <article
                    className={`article-main chat-monitor overflow-hidden${largeText ? ' large-text' : ''}`}
                >
                    {/* Top CRT Window Bar */}
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b-[3px] border-line-strong bg-panel-2 px-4 py-2 font-pixel text-xs">
                        <span className="inline-flex items-center gap-2 text-hot">
                            <span className="led led-hot" />
                            LIVE_SESSION · 第{' '}
                            {String(index + 1).padStart(2, '0')} /{' '}
                            {String(chapters.length).padStart(2, '0')} 频道
                        </span>
                        <div
                            className="reading-controls flex items-center gap-2"
                            aria-label="阅读设置"
                        >
                            <span className="hidden font-mono text-[10px] text-ink-faint sm:inline">
                                {chapter.track.caption}
                            </span>
                            <button
                                type="button"
                                className="px-btn px-btn-ghost px-btn-sm min-h-7 px-2 text-[11px]"
                                aria-label="放大正文字号"
                                title="放大正文字号"
                                aria-pressed={largeText}
                                onClick={() => setLargeText(!largeText)}
                            >
                                Aa
                            </button>
                        </div>
                    </div>

                    {/* Split-screen Remote Call Header */}
                    <div className="relative border-b-[3px] border-line-strong bg-panel-solid px-4 py-4 sm:px-6">
                        <div
                            className="px-scanlines absolute inset-0"
                            aria-hidden="true"
                        />
                        <div className="relative grid grid-cols-[1fr_auto_1fr] items-center gap-3 sm:gap-5">
                            <div className="flex items-center gap-3">
                                <span className="grid h-11 w-11 shrink-0 place-items-center bg-screen shadow-[inset_0_0_0_2px_var(--c-hot)] sm:h-12 sm:w-12">
                                    <PixelSprite name="interviewer" size={32} />
                                </span>
                                <div className="min-w-0">
                                    <p className="truncate font-pixel text-xs text-hot">
                                        面试官
                                    </p>
                                    <p className="hidden font-mono text-[10px] text-ink-faint sm:block">
                                        REMOTE · 提问中
                                    </p>
                                </div>
                            </div>

                            <div
                                className="flex flex-col items-center gap-1"
                                aria-hidden="true"
                            >
                                <span className="px-eq text-volt">
                                    <i />
                                    <i />
                                    <i />
                                    <i />
                                </span>
                                <div className="chat-signal-line w-10 sm:w-16" />
                            </div>

                            <div className="flex flex-row-reverse items-center gap-3 text-right">
                                <span className="grid h-11 w-11 shrink-0 place-items-center bg-screen shadow-[inset_0_0_0_2px_var(--c-signal)] sm:h-12 sm:w-12">
                                    <PixelSprite name="me" size={32} />
                                </span>
                                <div className="min-w-0">
                                    <p className="truncate font-pixel text-xs text-signal">
                                        Crashing By
                                    </p>
                                    <p className="hidden font-mono text-[10px] text-ink-faint sm:block">
                                        LOCAL · 屏幕共享
                                    </p>
                                </div>
                            </div>
                        </div>
                    </div>

                    {/* System Channel Brief */}
                    <div className="p-5 sm:p-8">
                        <header className="mb-6 flex items-start gap-3.5 border-2 border-dashed border-volt bg-panel-solid p-4">
                            <span
                                className="grid h-10 w-10 shrink-0 place-items-center bg-screen shadow-[inset_0_0_0_2px_var(--c-volt)]"
                                aria-hidden="true"
                            >
                                <PixelSprite name="system" size={26} />
                            </span>
                            <div className="min-w-0 space-y-1.5">
                                <p className="font-pixel text-[11px] text-volt">
                                    [SYSTEM] 已进入对话频道 ·{' '}
                                    {chapter.track.label}
                                </p>
                                <h1
                                    id={duplicateTitle?.id}
                                    className="scroll-mt-28 font-pixel text-xl leading-snug text-ink sm:text-3xl"
                                >
                                    {chapter.title}
                                </h1>
                                {chapter.summary && (
                                    <p className="text-xs leading-6 text-ink-dim sm:text-sm">
                                        {chapter.summary}
                                    </p>
                                )}
                            </div>
                        </header>

                        {/* Chat-styled Markdown stream */}
                        <div className="article-content interview-chat-body">
                            <MarkdownPost
                                content={chapter.content}
                                hiddenHeadingId={duplicateTitle?.id}
                                mode="interview"
                            />
                        </div>

                        {/* Terminal bottom prompt + channel pagination */}
                        <div className="mt-10 space-y-4 border-t-[3px] border-dashed border-line-strong pt-6">
                            <div className="flex items-center justify-between bg-panel-solid px-4 py-2.5 font-pixel text-xs text-ink-dim shadow-[inset_0_0_0_2px_var(--c-line)]">
                                <span className="px-cursor">
                                    &gt; 本场对话记录已归档，切换下一个频道
                                </span>
                                <Icon
                                    name="send"
                                    size={14}
                                    className="text-signal"
                                />
                            </div>

                            <nav
                                className="grid grid-cols-1 gap-3 sm:grid-cols-2"
                                aria-label="指南前后篇"
                            >
                                {previous ? (
                                    <Link
                                        to={previous.path}
                                        className="px-frame px-frame-thin px-solid px-hover block space-y-1.5 p-4"
                                    >
                                        <span className="inline-flex items-center gap-1.5 font-pixel text-xs text-signal">
                                            <Icon name="back" size={13} /> 上一个频道
                                        </span>
                                        <strong className="block font-pixel text-sm text-ink">
                                            {previous.title}
                                        </strong>
                                    </Link>
                                ) : (
                                    <Link
                                        to="/interview"
                                        className="px-frame px-frame-thin px-solid px-hover block space-y-1.5 p-4"
                                    >
                                        <span className="inline-flex items-center gap-1.5 font-pixel text-xs text-volt">
                                            <Icon name="list" size={13} /> 返回大厅
                                        </span>
                                        <strong className="block font-pixel text-sm text-ink">
                                            查看全部面试频道
                                        </strong>
                                    </Link>
                                )}

                                {next ? (
                                    <Link
                                        to={next.path}
                                        className="px-frame px-frame-thin px-solid px-hover block space-y-1.5 p-4 sm:text-right"
                                    >
                                        <span className="inline-flex items-center gap-1.5 font-pixel text-xs text-signal">
                                            下一个频道{' '}
                                            <Icon name="arrow" size={13} />
                                        </span>
                                        <strong className="block font-pixel text-sm text-ink">
                                            {next.title}
                                        </strong>
                                    </Link>
                                ) : (
                                    <Link
                                        to="/interview"
                                        className="px-frame px-frame-thin px-solid px-hover block space-y-1.5 p-4 sm:text-right"
                                    >
                                        <span className="inline-flex items-center gap-1.5 font-pixel text-xs text-volt">
                                            回到大厅{' '}
                                            <Icon name="arrow" size={13} />
                                        </span>
                                        <strong className="block font-pixel text-sm text-ink">
                                            查看全部面试频道
                                        </strong>
                                    </Link>
                                )}
                            </nav>
                        </div>
                    </div>
                </article>

                {headings.length > 0 && (
                    <ArticleTOC
                        headings={headings}
                        activeId={activeId}
                        progress={progress}
                    />
                )}
            </div>
        </div>
    )
}

export function InterviewNotFoundPage() {
    useEffect(() => {
        document.title = '未找到指南 — Crashing By'
    }, [])

    return (
        <section className="px-frame px-solid px-empty">
            <p className="px-eyebrow">404 // NO_SIGNAL</p>
            <h1 className="font-pixel text-2xl text-ink">没有找到这个面试频道</h1>
            <p className="text-sm text-ink-dim">
                该频道可能已经迁移，请返回面试大厅重新选择。
            </p>
            <Link to="/interview" className="px-btn mt-2">
                返回面试大厅 <Icon name="arrow" size={14} />
            </Link>
        </section>
    )
}

export function InterviewChapterPage() {
    const { trackSlug, slug } = useParams()
    const chapter =
        trackSlug && slug ? getInterviewChapter(trackSlug, slug) : undefined
    return chapter ? (
        <Chapter chapter={chapter} key={chapter.path} />
    ) : (
        <InterviewNotFoundPage />
    )
}
