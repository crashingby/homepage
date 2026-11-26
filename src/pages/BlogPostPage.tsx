import { useEffect, useMemo, useState } from 'react'
import { Link, Navigate, useLocation, useParams } from 'react-router-dom'
import { MarkdownPost } from '../components/MarkdownPost'
import { ArticleTOC } from '../components/ArticleTOC'
import { Icon } from '../components/Icon'
import { BlogSeriesNav } from '../components/BlogSeriesNav'
import {
    getBlogCategoryPath,
    getBlogPost,
    getRelatedBlogPosts,
    resolveWikiLinks,
    type BlogPost,
} from '../lib/blog'
import { getMarkdownHeadings } from '../lib/markdown'
import { useReadingProgress } from '../lib/useReadingProgress'
import { getLegacyInterviewPath } from '../lib/interview'

function Article({ post }: { post: BlogPost }) {
    const location = useLocation()
    const [wide, setWide] = useState(false)
    const [largeText, setLargeText] = useState(false)
    const content = useMemo(() => resolveWikiLinks(post.content, post), [post])
    const allHeadings = useMemo(() => getMarkdownHeadings(content), [content])
    const duplicateTitle =
        allHeadings[0]?.level === 1 &&
        allHeadings[0].title.replace(/[*`_]/g, '').trim() === post.title.trim()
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
    const related = getRelatedBlogPosts(post)
    const categoryPath = getBlogCategoryPath(post.topic.slug, post.category?.slug)

    useEffect(() => {
        document.title = `${post.title} — Crashing By`
    }, [post.title])

    useEffect(() => {
        if (!location.hash) return
        let id = location.hash.slice(1)
        try {
            id = decodeURIComponent(id)
        } catch {
            /* Keep malformed fragments readable. */
        }
        const timer = window.setTimeout(
            () =>
                document
                    .getElementById(id)
                    ?.scrollIntoView({ block: 'start', behavior: 'instant' }),
            100,
        )
        return () => window.clearTimeout(timer)
    }, [location.hash])

    return (
        <article
            className={`blog-post space-y-6${wide ? ' is-wide' : ''}${largeText ? ' large-text' : ''}`}
        >
            <div
                className="reading-progress"
                style={{ width: `${progress}%` }}
                aria-hidden="true"
            />

            <nav
                className="article-breadcrumb flex flex-wrap items-center gap-2 font-pixel text-xs text-ink-dim"
                aria-label="面包屑"
            >
                <span className="text-signal">~/</span>
                <Link to="/blog" className="hover:text-signal">
                    笔记
                </Link>
                <Icon name="chevron" size={11} className="text-ink-faint" />
                <Link
                    to={`/blog/topic/${post.topic.slug}`}
                    className="hover:text-signal"
                >
                    {post.topic.label}
                </Link>
                {post.category && (
                    <>
                        <Icon
                            name="chevron"
                            size={11}
                            className="text-ink-faint"
                        />
                        <Link to={categoryPath} className="hover:text-volt">
                            {post.category.label}
                        </Link>
                    </>
                )}
                <span className="text-ink-faint">/ READ</span>
            </nav>

            <div className="article-layout">
                <div className="article-main space-y-8">
                    <div className="px-frame px-solid px-drop overflow-hidden">
                        <div className="flex items-center justify-between border-b-[3px] border-line-strong bg-panel-2 px-4 py-2 font-pixel text-xs">
                            <span className="inline-flex items-center gap-2 text-signal">
                                <span className="led" />
                                FILE://{post.topic.slug.toUpperCase()}
                            </span>
                            <div
                                className="reading-controls flex items-center gap-1.5"
                                aria-label="阅读设置"
                            >
                                <button
                                    type="button"
                                    className="px-btn px-btn-ghost px-btn-sm min-h-7 px-2 text-[11px]"
                                    aria-label="放大正文字号"
                                    aria-pressed={largeText}
                                    title="放大正文字号"
                                    onClick={() => setLargeText(!largeText)}
                                >
                                    Aa
                                </button>
                                <button
                                    type="button"
                                    className="width-control px-btn px-btn-ghost px-btn-sm min-h-7 px-2"
                                    aria-label="加宽阅读区域"
                                    aria-pressed={wide}
                                    title="加宽阅读区域"
                                    onClick={() => setWide(!wide)}
                                >
                                    <Icon name="expand" size={13} />
                                </button>
                            </div>
                        </div>

                        <div className="p-5 sm:p-8 lg:p-10">
                            <header className="space-y-4 border-b-[3px] border-dashed border-line-strong pb-7">
                                <p className="px-eyebrow">
                                    {post.topic.label} / FIELD_NOTES
                                </p>
                                <h1
                                    id={duplicateTitle?.id}
                                    className="scroll-mt-28 font-pixel text-2xl leading-[1.45] text-ink sm:text-4xl"
                                >
                                    {post.title}
                                </h1>
                                {post.summary && (
                                    <p className="text-sm leading-8 text-ink-dim sm:text-base">
                                        {post.summary}
                                    </p>
                                )}
                                <div className="flex flex-wrap items-center gap-4 font-mono text-xs text-ink-faint">
                                    {post.date !== '1970-01-01' && (
                                        <time dateTime={post.date}>
                                            DATE: {post.date}
                                        </time>
                                    )}
                                    <span>
                                        TIME:{' '}
                                        {post.readingTime.replace(
                                            ' min read',
                                            ' 分钟阅读',
                                        )}
                                    </span>
                                </div>
                                {post.tags.length > 0 && (
                                    <div
                                        className="flex flex-wrap gap-2 pt-1"
                                        aria-label="文章标签"
                                    >
                                        {post.tags.map((tag) => (
                                            <Link
                                                key={tag}
                                                to={`/blog?q=${encodeURIComponent(tag)}`}
                                                className="px-tag"
                                            >
                                                #{tag}
                                            </Link>
                                        ))}
                                    </div>
                                )}
                            </header>

                            <div className="article-content">
                                <MarkdownPost
                                    content={content}
                                    hiddenHeadingId={duplicateTitle?.id}
                                />
                            </div>

                            <footer className="article-end mt-10 flex flex-col items-center gap-4 border-t-[3px] border-dashed border-line-strong pt-8 text-center">
                                <span className="font-display text-lg text-signal">
                                    ■ EOF
                                </span>
                                <p className="font-pixel text-xs text-ink-dim">
                                    读到这里，谢谢你的时间。
                                </p>
                                <Link
                                    to={categoryPath}
                                    className="px-btn px-btn-ghost px-btn-sm"
                                >
                                    <Icon name="back" size={14} /> 回到
                                    {post.category?.label ?? post.topic.label}
                                </Link>
                            </footer>
                        </div>
                    </div>

                    <BlogSeriesNav post={post} />

                    {related.length > 0 && (
                        <section className="related-notes space-y-4">
                            <div>
                                <p className="px-eyebrow">KEEP_EXPLORING</p>
                                <h2 className="mt-1 font-pixel text-xl text-ink">
                                    继续翻一翻
                                </h2>
                            </div>
                            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                                {related.map((item) => (
                                    <Link
                                        to={item.path}
                                        key={item.path}
                                        className="px-frame px-frame-thin px-solid px-hover flex items-center justify-between gap-4 p-4 font-pixel text-sm leading-relaxed text-ink hover:text-signal"
                                    >
                                        <span>{item.title}</span>
                                        <Icon
                                            name="arrow"
                                            size={15}
                                            className="shrink-0 text-signal"
                                        />
                                    </Link>
                                ))}
                            </div>
                        </section>
                    )}
                </div>

                {headings.length > 0 && (
                    <ArticleTOC
                        headings={headings}
                        activeId={activeId}
                        progress={progress}
                    />
                )}
            </div>
        </article>
    )
}

export function BlogPostPage() {
    const { slug, topicSlug } = useParams()
    const { search, hash } = useLocation()
    const post = slug ? getBlogPost(topicSlug, slug) : undefined
    const legacyPath =
        !topicSlug && slug ? getLegacyInterviewPath(slug) : undefined
    if (!post && legacyPath) {
        return <Navigate to={{ pathname: legacyPath, search, hash }} replace />
    }
    return post ? (
        <Article post={post} key={post.path} />
    ) : (
        <Navigate to="/blog" replace />
    )
}
