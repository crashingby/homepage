import { useEffect } from 'react'
import { Link, Navigate, useParams, useSearchParams } from 'react-router-dom'
import { Icon } from '../components/Icon'
import { PostList } from '../components/PostList'
import {
    getBlogCategories,
    getBlogPosts,
    getBlogPostsByCategory,
    getBlogPostsByTopic,
    getBlogTopics,
    getBlogTopic,
} from '../lib/blog'

const topics = getBlogTopics()

export function BlogIndexPage() {
    const { topicSlug } = useParams()
    const [searchParams, setSearchParams] = useSearchParams()
    const query = searchParams.get('q') ?? ''
    const categorySlug = searchParams.get('category') ?? ''
    const activeTopic = topicSlug ? getBlogTopic(topicSlug) : undefined
    const categories = topicSlug ? getBlogCategories(topicSlug) : []
    const activeCategory = categories.find(
        (category) => category.slug === categorySlug,
    )
    const posts = topicSlug
        ? activeCategory
            ? getBlogPostsByCategory(topicSlug, activeCategory.slug)
            : getBlogPostsByTopic(topicSlug)
        : getBlogPosts()
    const terms = query
        .toLocaleLowerCase()
        .trim()
        .split(/\s+/)
        .filter(Boolean)
    const filtered = terms.length
        ? posts.filter((post) => {
              const searchable =
                  `${post.title} ${post.summary} ${post.tags.join(' ')} ${post.category?.label ?? ''} ${post.content}`.toLocaleLowerCase()
              return terms.every((term) => searchable.includes(term))
          })
        : posts

    useEffect(() => {
        document.title = `${activeCategory?.label ?? activeTopic?.label ?? '所有笔记'} — Crashing By`
    }, [activeCategory?.label, activeTopic?.label])

    useEffect(() => {
        window.scrollTo({ top: 0, behavior: 'instant' })
    }, [topicSlug, categorySlug])

    function categorySearch(category?: string) {
        const next = new URLSearchParams(searchParams)
        next.delete('category')
        if (category) next.set('category', category)
        return next.toString()
    }

    function updateQuery(value: string) {
        setSearchParams(
            (previous) => {
                const next = new URLSearchParams(previous)
                if (value) next.set('q', value)
                else next.delete('q')
                return next
            },
            { replace: true },
        )
    }

    if (topicSlug && !activeTopic) return <Navigate to="/blog" replace />
    if (categorySlug && !activeCategory) {
        return (
            <Navigate
                to={{
                    pathname: topicSlug ? `/blog/topic/${topicSlug}` : '/blog',
                    search: categorySearch(),
                }}
                replace
            />
        )
    }

    const showGroups = categories.length > 0 && !activeCategory
    const filteredPaths = new Set(filtered.map((post) => post.path))
    const groups = showGroups
        ? categories
              .map((category) => ({
                  category,
                  posts: getBlogPostsByCategory(topicSlug!, category.slug).filter(
                      (post) => filteredPaths.has(post.path),
                  ),
              }))
              .filter((group) => group.posts.length > 0)
        : []
    const uncategorized = showGroups
        ? filtered.filter((post) => !post.category)
        : []
    const sortLabel = showGroups
        ? '按分类浏览'
        : activeCategory?.series
          ? '按系列顺序'
          : '按时间排序'
    const isEmptyTopic = Boolean(
        activeTopic && !activeCategory && !posts.length && !query,
    )

    return (
        <section className="space-y-8">
            <header className="px-frame px-solid px-drop overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b-[3px] border-line-strong bg-panel-2 px-4 py-2.5 font-pixel text-xs">
                    <span className="inline-flex items-center gap-2 text-signal">
                        <span className="led" />
                        ARCHIVE://KNOWLEDGE_ROM
                    </span>
                    <span className="font-mono text-[11px] text-ink-faint">
                        MOUNTED: {getBlogPosts().length} FILES · {topics.length} DIRS
                    </span>
                </div>
                <div className="space-y-3 p-6 sm:p-8">
                    <h1 className="font-pixel text-2xl leading-snug text-ink sm:text-4xl">
                        {activeTopic ? activeTopic.label : '写下来，才更清楚'}
                        <span className="px-cursor text-signal">。</span>
                    </h1>
                    <p className="max-w-2xl text-sm leading-7 text-ink-dim sm:text-base">
                        {activeTopic
                            ? activeTopic.description
                            : '关于 GPU、C++ 和系统的学习笔记，也是一份持续生长的像素知识地图。'}
                    </p>
                </div>
            </header>

            <div className="grid grid-cols-1 items-start gap-7 lg:grid-cols-[248px_minmax(0,1fr)]">
                {/* Sidebar directory tree */}
                <aside className="px-frame px-frame-thin px-solid overflow-hidden lg:sticky lg:top-24">
                    <div className="flex items-center justify-between border-b-2 border-line-strong bg-panel-2 px-3.5 py-2.5 font-pixel text-xs">
                        <span className="inline-flex items-center gap-2 text-ink">
                            <Icon name="folder" size={14} className="text-amber" />
                            探索专题
                        </span>
                        <span className="font-mono text-[11px] text-signal">
                            {topics.length}
                        </span>
                    </div>

                    <nav
                        className="flex flex-row gap-1.5 overflow-x-auto p-2.5 lg:max-h-[calc(100svh-240px)] lg:flex-col lg:overflow-y-auto"
                        aria-label="笔记专题"
                    >
                        <Link
                            to={{ pathname: '/blog', search: categorySearch() }}
                            className={`flex shrink-0 items-center justify-between gap-2 px-3 py-2 font-pixel text-xs transition-colors ${
                                !topicSlug
                                    ? 'bg-signal text-on-signal'
                                    : 'text-ink-dim hover:bg-panel-2 hover:text-signal'
                            }`}
                            aria-current={!topicSlug ? 'page' : undefined}
                        >
                            <span>全部笔记</span>
                            <span className="font-mono text-[11px] opacity-80">
                                {getBlogPosts().length}
                            </span>
                        </Link>

                        {topics.map((topic) => {
                            const isCurrentTopic = topicSlug === topic.slug
                            const isParentOnly = isCurrentTopic && Boolean(activeCategory)
                            return (
                                <div
                                    className="shrink-0 lg:shrink"
                                    key={topic.slug}
                                >
                                    <Link
                                        to={{
                                            pathname: `/blog/topic/${topic.slug}`,
                                            search: categorySearch(),
                                        }}
                                        className={`flex items-center justify-between gap-2 px-3 py-2 font-pixel text-xs transition-colors ${
                                            isCurrentTopic && !activeCategory
                                                ? 'bg-signal text-on-signal'
                                                : isParentOnly
                                                  ? 'bg-panel-2 text-signal shadow-[inset_3px_0_0_var(--c-signal)]'
                                                  : 'text-ink-dim hover:bg-panel-2 hover:text-signal'
                                        }`}
                                        aria-current={
                                            isCurrentTopic && !activeCategory
                                                ? 'page'
                                                : undefined
                                        }
                                    >
                                        <span className="truncate">
                                            {topic.label}
                                        </span>
                                        <span className="font-mono text-[11px] opacity-80">
                                            {getBlogPostsByTopic(topic.slug).length}
                                        </span>
                                    </Link>

                                    {isCurrentTopic && categories.length > 0 && (
                                        <div
                                            className="mt-1 hidden space-y-1 border-l-2 border-dashed border-line-strong pl-2.5 lg:block"
                                            role="group"
                                            aria-label={`${topic.label}分类`}
                                        >
                                            {categories.map((category) => {
                                                const isActiveCat =
                                                    activeCategory?.slug ===
                                                    category.slug
                                                return (
                                                    <Link
                                                        key={category.slug}
                                                        to={{
                                                            pathname: `/blog/topic/${topic.slug}`,
                                                            search: categorySearch(
                                                                category.slug,
                                                            ),
                                                        }}
                                                        className={`flex items-center justify-between gap-2 px-2.5 py-1.5 font-pixel text-[11px] ${
                                                            isActiveCat
                                                                ? 'bg-volt text-on-signal'
                                                                : 'text-ink-faint hover:bg-panel-2 hover:text-volt'
                                                        }`}
                                                        aria-current={
                                                            isActiveCat
                                                                ? 'page'
                                                                : undefined
                                                        }
                                                    >
                                                        <span className="truncate">
                                                            ├─ {category.label}
                                                        </span>
                                                        <span className="font-mono text-[10px]">
                                                            {
                                                                getBlogPostsByCategory(
                                                                    topic.slug,
                                                                    category.slug,
                                                                ).length
                                                            }
                                                        </span>
                                                    </Link>
                                                )
                                            })}
                                        </div>
                                    )}
                                </div>
                            )
                        })}
                    </nav>

                    <div className="hidden border-t-2 border-dashed border-line px-3.5 py-3 font-pixel text-[11px] leading-relaxed text-ink-faint lg:block">
                        一点一滴，
                        <br />
                        把知识连成电路。
                    </div>
                </aside>

                {/* Main Archive Area */}
                <div className="min-w-0 space-y-6">
                    <label className="px-input">
                        <span className="font-pixel text-xs text-signal">
                            grep&gt;
                        </span>
                        <Icon name="search" size={16} />
                        <input
                            type="search"
                            aria-label="搜索笔记"
                            placeholder={
                                activeCategory
                                    ? `搜索 ${activeCategory.label}…`
                                    : '搜索标题、关键词或正文…'
                            }
                            value={query}
                            onChange={(event) => updateQuery(event.target.value)}
                        />
                        {query && (
                            <button
                                type="button"
                                className="grid h-7 w-7 place-items-center text-ink-dim hover:bg-signal hover:text-on-signal"
                                onClick={() => updateQuery('')}
                                aria-label="清空搜索"
                            >
                                <Icon name="close" size={14} />
                            </button>
                        )}
                    </label>

                    {categories.length > 0 && (
                        <nav
                            className="space-y-3"
                            aria-label={`${activeTopic?.label}文章分类`}
                        >
                            <div className="flex items-center justify-between font-pixel text-xs">
                                <span className="px-eyebrow">
                                    MODULES // 按方向浏览
                                </span>
                                <Link
                                    to={{
                                        pathname: `/blog/topic/${topicSlug}`,
                                        search: categorySearch(),
                                    }}
                                    className="inline-flex items-center gap-1.5 text-volt hover:underline"
                                    aria-current={!activeCategory ? 'page' : undefined}
                                >
                                    全部 {getBlogPostsByTopic(topicSlug!).length} 篇
                                    <Icon name="arrow" size={12} />
                                </Link>
                            </div>
                            <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-3">
                                {categories.map((category) => {
                                    const active =
                                        activeCategory?.slug === category.slug
                                    return (
                                        <Link
                                            key={category.slug}
                                            to={{
                                                pathname: `/blog/topic/${topicSlug}`,
                                                search: categorySearch(category.slug),
                                            }}
                                            className={`px-frame px-frame-thin px-solid px-hover block space-y-1.5 p-3.5 ${
                                                active
                                                    ? 'bg-panel-2 shadow-[0_-2px_0_0_var(--c-signal),0_2px_0_0_var(--c-signal),-2px_0_0_0_var(--c-signal),2px_0_0_0_var(--c-signal)]'
                                                    : ''
                                            }`}
                                            aria-current={
                                                active ? 'page' : undefined
                                            }
                                        >
                                            <span className="flex items-center justify-between gap-2 font-pixel text-xs text-ink">
                                                <span className={active ? 'text-signal' : ''}>
                                                    {category.label}
                                                </span>
                                                <span className="px-tag px-tag-signal">
                                                    {
                                                        getBlogPostsByCategory(
                                                            topicSlug!,
                                                            category.slug,
                                                        ).length
                                                    }
                                                </span>
                                            </span>
                                            <span className="block text-xs leading-6 text-ink-dim">
                                                {category.description}
                                            </span>
                                        </Link>
                                    )
                                })}
                            </div>
                        </nav>
                    )}

                    <div className="flex flex-wrap items-baseline justify-between gap-2 border-b-[3px] border-line-strong pb-3">
                        <h2 className="font-pixel text-xl text-ink">
                            {activeCategory?.label ??
                                activeTopic?.label ??
                                '全部笔记'}
                        </h2>
                        <span className="font-pixel text-xs text-ink-dim">
                            {filtered.length} 篇{query ? '匹配的笔记' : '笔记'}{' '}
                            <span className="text-ink-faint">/ {sortLabel}</span>
                        </span>
                    </div>

                    {activeCategory && (
                        <p className="border-l-[4px] border-volt bg-panel-solid px-4 py-3 text-sm leading-7 text-ink-dim">
                            {activeCategory.description}
                        </p>
                    )}

                    {filtered.length ? (
                        showGroups ? (
                            <div className="space-y-8">
                                {groups.map(({ category, posts: categoryPosts }) => (
                                    <section
                                        key={category.slug}
                                        className="space-y-4"
                                        aria-labelledby={`category-${category.slug}`}
                                    >
                                        <header className="flex flex-wrap items-end justify-between gap-3 border-b-2 border-dashed border-line-strong pb-3">
                                            <div>
                                                <h3
                                                    id={`category-${category.slug}`}
                                                    className="font-pixel text-lg text-volt"
                                                >
                                                    <Link
                                                        to={{
                                                            pathname: `/blog/topic/${topicSlug}`,
                                                            search: categorySearch(
                                                                category.slug,
                                                            ),
                                                        }}
                                                        className="hover:underline"
                                                    >
                                                        # {category.label}
                                                    </Link>
                                                </h3>
                                                <p className="mt-1 text-xs leading-6 text-ink-dim">
                                                    {category.description}
                                                    {category.series
                                                        ? ' 按系列顺序阅读。'
                                                        : ''}
                                                </p>
                                            </div>
                                            <Link
                                                to={{
                                                    pathname: `/blog/topic/${topicSlug}`,
                                                    search: categorySearch(
                                                        category.slug,
                                                    ),
                                                }}
                                                className="inline-flex items-center gap-1.5 font-pixel text-xs text-signal hover:underline"
                                                aria-label={`查看${category.label}，${categoryPosts.length}篇`}
                                            >
                                                {categoryPosts.length} 篇{' '}
                                                <Icon name="arrow" size={13} />
                                            </Link>
                                        </header>
                                        <PostList
                                            posts={categoryPosts}
                                            headingLevel={4}
                                        />
                                    </section>
                                ))}
                                {uncategorized.length > 0 && (
                                    <section
                                        className="space-y-4"
                                        aria-labelledby="category-other"
                                    >
                                        <header className="border-b-2 border-dashed border-line-strong pb-2">
                                            <h3
                                                id="category-other"
                                                className="font-pixel text-lg text-ink"
                                            >
                                                # 其他笔记
                                            </h3>
                                        </header>
                                        <PostList
                                            posts={uncategorized}
                                            headingLevel={4}
                                        />
                                    </section>
                                )}
                            </div>
                        ) : (
                            <PostList posts={filtered} headingLevel={3} />
                        )
                    ) : (
                        <div className="px-frame px-solid px-empty">
                            <Icon
                                name={isEmptyTopic ? 'book' : 'search'}
                                size={32}
                                className="text-signal"
                            />
                            <h3 className="font-pixel text-lg text-ink">
                                {isEmptyTopic
                                    ? '这个专题还在整理中'
                                    : '还没找到这篇笔记'}
                            </h3>
                            <p className="max-w-md text-sm text-ink-dim">
                                {isEmptyTopic
                                    ? activeTopic?.description
                                    : '试试更短的关键词，或者切换到其他分类。'}
                            </p>
                            {query ? (
                                <button
                                    className="px-btn px-btn-ghost px-btn-sm mt-2"
                                    onClick={() => updateQuery('')}
                                >
                                    清空搜索
                                </button>
                            ) : (
                                <Link
                                    className="px-btn px-btn-ghost px-btn-sm mt-2"
                                    to={{
                                        pathname: isEmptyTopic
                                            ? '/blog'
                                            : topicSlug
                                              ? `/blog/topic/${topicSlug}`
                                              : '/blog',
                                        search: categorySearch(),
                                    }}
                                >
                                    查看全部笔记
                                </Link>
                            )}
                        </div>
                    )}
                </div>
            </div>
        </section>
    )
}
