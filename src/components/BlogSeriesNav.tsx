import { Link } from 'react-router-dom'
import {
    getBlogCategoryPath,
    getBlogSeriesPosts,
    type BlogPost,
} from '../lib/blog'
import { Icon } from './Icon'

export function BlogSeriesNav({ post }: { post: BlogPost }) {
    const posts = getBlogSeriesPosts(post)
    const index = posts.findIndex((item) => item.path === post.path)
    if (!post.series || index < 0 || posts.length < 2) return null

    const previous = posts[index - 1]
    const next = posts[index + 1]

    return (
        <nav
            className="article-series px-frame px-frame-thin px-solid space-y-4 p-5"
            aria-label="系列文章导航"
        >
            <div className="flex flex-wrap items-center justify-between gap-3 border-b-2 border-dashed border-line pb-3">
                <div>
                    <p className="px-eyebrow">
                        SERIES · 第 {index + 1} / {posts.length} 篇
                    </p>
                    <h2 className="mt-1 font-pixel text-lg text-ink">
                        {post.series.label}
                    </h2>
                </div>
                <Link
                    to={getBlogCategoryPath(post.topic.slug, post.category?.slug)}
                    className="inline-flex items-center gap-1.5 font-pixel text-xs text-volt hover:underline"
                >
                    全部章节 <Icon name="list" size={14} />
                </Link>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {previous ? (
                    <Link
                        to={previous.path}
                        rel="prev"
                        className="px-frame px-frame-thin px-solid px-hover block space-y-1.5 p-4"
                    >
                        <span className="inline-flex items-center gap-1.5 font-pixel text-xs text-signal">
                            <Icon name="back" size={13} /> 上一篇
                        </span>
                        <strong className="block font-pixel text-sm leading-relaxed text-ink">
                            {previous.title}
                        </strong>
                    </Link>
                ) : (
                    <div className="hidden sm:block" />
                )}
                {next && (
                    <Link
                        to={next.path}
                        rel="next"
                        className="px-frame px-frame-thin px-solid px-hover block space-y-1.5 p-4 sm:text-right"
                    >
                        <span className="inline-flex items-center gap-1.5 font-pixel text-xs text-signal">
                            下一篇 <Icon name="arrow" size={13} />
                        </span>
                        <strong className="block font-pixel text-sm leading-relaxed text-ink">
                            {next.title}
                        </strong>
                    </Link>
                )}
            </div>
        </nav>
    )
}
