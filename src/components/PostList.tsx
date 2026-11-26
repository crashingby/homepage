import { Link } from 'react-router-dom'
import { getBlogCategoryPath, type BlogPost } from '../lib/blog'
import { Icon } from './Icon'

export function PostList({
    posts,
    numbered = false,
    headingLevel = 2,
}: {
    posts: BlogPost[]
    numbered?: boolean
    headingLevel?: 2 | 3 | 4
}) {
    const Heading = `h${headingLevel}` as const
    return (
        <div className="grid grid-cols-1 gap-4">
            {posts.map((post, index) => (
                <article
                    className="px-frame px-frame-thin px-solid px-hover group grid grid-cols-1 gap-3 p-4 sm:grid-cols-[auto_minmax(0,1fr)_auto] sm:items-start sm:gap-5 sm:p-5"
                    key={post.path}
                >
                    <div className="flex items-center justify-between sm:block">
                        {numbered ? (
                            <span className="inline-grid h-10 w-10 place-items-center bg-screen font-display text-xs text-signal shadow-[inset_0_0_0_2px_var(--c-line-strong)] group-hover:shadow-[inset_0_0_0_2px_var(--c-signal)]">
                                {String(index + 1).padStart(2, '0')}
                            </span>
                        ) : (
                            <span className="inline-grid h-9 w-9 place-items-center bg-panel-2 text-signal shadow-[inset_0_0_0_2px_var(--c-line)] group-hover:bg-signal group-hover:text-on-signal">
                                <Icon name="file" size={16} />
                            </span>
                        )}
                        <Link
                            className="inline-grid h-8 w-8 place-items-center text-ink-faint hover:text-signal sm:hidden"
                            to={post.path}
                            aria-label={`阅读 ${post.title}`}
                        >
                            <Icon name="upRight" size={16} />
                        </Link>
                    </div>

                    <div className="min-w-0 space-y-2">
                        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 font-pixel text-xs text-ink-faint">
                            <Link
                                to={`/blog/topic/${post.topic.slug}`}
                                className="text-signal hover:underline"
                            >
                                [{post.topic.label}]
                            </Link>
                            {post.category && (
                                <>
                                    <span>/</span>
                                    <Link
                                        to={getBlogCategoryPath(
                                            post.topic.slug,
                                            post.category.slug,
                                        )}
                                        className="text-volt hover:underline"
                                    >
                                        {post.category.label}
                                    </Link>
                                </>
                            )}
                            <span>·</span>
                            <time
                                dateTime={post.date}
                                className="font-mono text-[11px]"
                            >
                                {post.date === '1970-01-01'
                                    ? '未标注日期'
                                    : post.date}
                            </time>
                            <span>·</span>
                            <span className="font-mono text-[11px]">
                                {post.readingTime.replace(
                                    ' min read',
                                    ' 分钟阅读',
                                )}
                            </span>
                        </div>

                        <Heading className="font-pixel text-base leading-snug text-ink sm:text-lg">
                            <Link
                                to={post.path}
                                className="hover:text-signal group-hover:text-signal"
                            >
                                {post.title}
                            </Link>
                        </Heading>

                        {post.summary && (
                            <p className="line-clamp-2 text-sm leading-7 text-ink-dim">
                                {post.summary}
                            </p>
                        )}

                        {post.tags.length > 0 && (
                            <div className="flex flex-wrap gap-1.5 pt-1">
                                {post.tags.slice(0, 4).map((tag) => (
                                    <span className="px-tag" key={tag}>
                                        #{tag}
                                    </span>
                                ))}
                            </div>
                        )}
                    </div>

                    <Link
                        className="hidden h-9 w-9 place-items-center bg-panel-2 text-ink-dim shadow-[inset_0_0_0_2px_var(--c-line)] group-hover:bg-signal group-hover:text-on-signal group-hover:shadow-none sm:grid"
                        to={post.path}
                        aria-label={`阅读 ${post.title}`}
                    >
                        <Icon name="upRight" size={16} />
                    </Link>
                </article>
            ))}
        </div>
    )
}
