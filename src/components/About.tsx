import { PixelSprite } from './pixel/PixelArt'

export function About() {
    return (
        <section className="px-frame px-solid px-drop overflow-hidden">
            <div className="flex items-center justify-between border-b-[3px] border-line-strong bg-panel-2 px-4 py-2.5 font-pixel text-xs">
                <span className="text-signal">SYS.PROFILE // BEHIND_THE_NOTES</span>
                <span className="font-mono text-[11px] text-ink-faint">
                    UID: 0x0025
                </span>
            </div>
            <div className="grid grid-cols-1 gap-8 p-6 md:grid-cols-[240px_1fr] md:p-8">
                <div className="flex flex-row items-center gap-4 border-b-2 border-dashed border-line pb-6 md:flex-col md:items-start md:border-b-0 md:border-r-2 md:pb-0 md:pr-6">
                    <div className="grid h-20 w-20 shrink-0 place-items-center bg-screen shadow-[inset_0_0_0_3px_var(--c-signal)]">
                        <PixelSprite name="me" size={56} />
                    </div>
                    <div className="space-y-2">
                        <h2 className="font-pixel text-xl text-ink">也关于我</h2>
                        <div className="flex flex-wrap gap-1.5">
                            <span className="px-tag px-tag-signal">硕士在读</span>
                            <span className="px-tag">CUDA / C++</span>
                            <span className="px-tag">LLM Infra</span>
                        </div>
                    </div>
                </div>

                <div className="space-y-4 text-sm leading-8 text-ink-dim sm:text-base">
                    <p>
                        25 年本科毕业，硕士在读。原先入坑 C++，然后转到 CUDA，也在慢慢了解推理系统。
                    </p>
                    <p>这里放着我的学习笔记、项目记录，以及复盘用的面试指南。</p>
                    <p className="border-l-[4px] border-amber bg-panel-2 px-4 py-3 font-pixel text-xs leading-7 text-ink">
                        AFK STATUS：代码之外，平时玩玩游戏，还是臭棋篓子。听点音乐，再读一会儿。
                    </p>
                </div>
            </div>
        </section>
    )
}
