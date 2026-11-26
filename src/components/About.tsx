import { PixelSprite } from './pixel/PixelArt'

export function About() {
    return (
        <section className="px-frame px-solid px-drop overflow-hidden">
            <h2 className="border-b-[3px] border-line-strong bg-panel-2 px-4 py-2.5 font-pixel text-sm text-ink">
                关于我
            </h2>
            <div className="flex items-start gap-4 p-5 sm:items-center sm:gap-6 sm:p-8">
                <div className="grid h-20 w-20 shrink-0 place-items-center bg-screen shadow-[inset_0_0_0_3px_var(--c-signal)]">
                    <PixelSprite name="me" size={56} />
                </div>

                <div className="space-y-2 text-sm leading-7 text-ink-dim sm:text-base">
                    <p>2025 年本科毕业。平时玩游戏、下棋，也听音乐。</p>
                    <p>本站的笔记主要由 AI 整理，供我复习。</p>
                </div>
            </div>
        </section>
    )
}
