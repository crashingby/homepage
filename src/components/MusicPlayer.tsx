import { useEffect, useRef, useState } from 'react'
import { musicTracks } from '../data/music'
import { Icon } from './Icon'

function formatTime(seconds: number) {
    if (!Number.isFinite(seconds)) return '0:00'
    return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`
}

export function MusicPlayer() {
    const audioRef = useRef<HTMLAudioElement>(null)
    const containerRef = useRef<HTMLDivElement>(null)
    const triggerRef = useRef<HTMLButtonElement>(null)
    const wantsPlayback = useRef(false)
    const [trackIndex, setTrackIndex] = useState(0)
    const [isPlaying, setIsPlaying] = useState(false)
    const [isOpen, setIsOpen] = useState(false)
    const [volume, setVolume] = useState(0.72)
    const [currentTime, setCurrentTime] = useState(0)
    const [duration, setDuration] = useState(0)
    const [error, setError] = useState('')
    const currentTrack = musicTracks[trackIndex]

    useEffect(() => {
        const audio = audioRef.current
        if (!audio || !currentTrack) return
        let cancelled = false
        audio.load()
        if (wantsPlayback.current) {
            void audio.play().catch((reason: unknown) => {
                if (
                    !cancelled &&
                    !(
                        reason instanceof DOMException &&
                        reason.name === 'AbortError'
                    )
                ) {
                    wantsPlayback.current = false
                    setError('暂时无法播放，请检查网络后重试。')
                }
            })
        }
        return () => {
            cancelled = true
        }
    }, [currentTrack])

    useEffect(() => {
        if (audioRef.current) audioRef.current.volume = volume
    }, [volume])

    useEffect(() => {
        if (!isOpen) return
        const close = (event: MouseEvent) => {
            if (!containerRef.current?.contains(event.target as Node))
                setIsOpen(false)
        }
        const escape = (event: KeyboardEvent) => {
            if (event.key === 'Escape') {
                setIsOpen(false)
                triggerRef.current?.focus()
            }
        }
        document.addEventListener('mousedown', close)
        document.addEventListener('keydown', escape)
        return () => {
            document.removeEventListener('mousedown', close)
            document.removeEventListener('keydown', escape)
        }
    }, [isOpen])

    if (!currentTrack) return null

    const goToTrack = (index: number) => {
        setError('')
        setCurrentTime(0)
        setDuration(0)
        setTrackIndex((index + musicTracks.length) % musicTracks.length)
    }

    const togglePlayback = async () => {
        const audio = audioRef.current
        if (!audio) return
        setError('')
        if (!audio.paused) {
            wantsPlayback.current = false
            audio.pause()
            return
        }
        wantsPlayback.current = true
        try {
            await audio.play()
        } catch {
            wantsPlayback.current = false
            setIsPlaying(false)
            setError('暂时无法播放，请检查网络后重试。')
        }
    }

    const progressPct = duration > 0 ? Math.min(100, (currentTime / duration) * 100) : 0

    return (
        <div
            className="music-widget fixed bottom-4 right-4 z-50 flex flex-col items-end gap-3 sm:bottom-6 sm:right-6"
            ref={containerRef}
        >
            <section
                className="px-frame px-solid px-drop w-[min(320px,calc(100vw-32px))] overflow-hidden"
                id="music-panel"
                aria-label="音乐播放器"
                hidden={!isOpen}
            >
                <div className="flex items-center justify-between border-b-[3px] border-line-strong bg-panel-2 px-3 py-2 font-pixel text-xs">
                    <span className="inline-flex items-center gap-2 text-signal">
                        <span className={`led ${isPlaying ? '' : 'led-amber'}`} />
                        AUDIO://BGM_DECK
                    </span>
                    <button
                        type="button"
                        className="grid h-6 w-6 place-items-center text-ink-dim hover:bg-signal hover:text-on-signal"
                        aria-label="收起播放器"
                        onClick={() => {
                            setIsOpen(false)
                            triggerRef.current?.focus()
                        }}
                    >
                        <Icon name="close" size={14} />
                    </button>
                </div>

                <div className="space-y-4 p-4">
                    <div className="flex items-center gap-4 border-2 border-line bg-screen p-3">
                        <div
                            className={`grid h-14 w-14 shrink-0 place-items-center bg-panel-2 shadow-[inset_0_0_0_3px_var(--c-signal)] ${isPlaying ? 'px-spin' : ''}`}
                            aria-hidden="true"
                        >
                            <span className="font-display text-[10px] text-signal">
                                cb
                            </span>
                        </div>
                        <div className="min-w-0 flex-1 space-y-1">
                            <strong className="block truncate font-pixel text-xs text-ink">
                                {currentTrack.title}
                            </strong>
                            <span className="block truncate font-mono text-[11px] text-ink-dim">
                                {currentTrack.artist}
                            </span>
                            <span className="inline-flex items-center gap-2 font-mono text-[10px] text-volt">
                                {isPlaying ? 'PLAYING 44.1kHz' : 'STANDBY'}
                            </span>
                        </div>
                    </div>

                    <div className="space-y-1.5">
                        <div className="px-progress">
                            <span style={{ width: `${progressPct}%` }} />
                            <input
                                type="range"
                                min="0"
                                max={duration || 1}
                                step="1"
                                value={Math.min(currentTime, duration || 1)}
                                onChange={(event) => {
                                    const next = Number(event.target.value)
                                    setCurrentTime(next)
                                    if (audioRef.current)
                                        audioRef.current.currentTime = next
                                }}
                                aria-label="播放进度"
                                className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
                            />
                        </div>
                        <div className="flex justify-between font-mono text-[11px] text-ink-faint">
                            <span>{formatTime(currentTime)}</span>
                            <span>{formatTime(duration)}</span>
                        </div>
                    </div>

                    <div className="flex items-center justify-center gap-3">
                        <button
                            type="button"
                            className="px-btn px-btn-ghost px-btn-icon"
                            aria-label="上一首"
                            onClick={() => goToTrack(trackIndex - 1)}
                        >
                            <Icon name="previous" size={15} />
                        </button>
                        <button
                            type="button"
                            className="px-btn px-btn-sm min-w-20"
                            aria-label={isPlaying ? '暂停音乐' : '播放音乐'}
                            onClick={() => void togglePlayback()}
                        >
                            <Icon name={isPlaying ? 'pause' : 'play'} size={15} />
                            {isPlaying ? 'PAUSE' : 'PLAY'}
                        </button>
                        <button
                            type="button"
                            className="px-btn px-btn-ghost px-btn-icon"
                            aria-label="下一首"
                            onClick={() => goToTrack(trackIndex + 1)}
                        >
                            <Icon name="next" size={15} />
                        </button>
                    </div>

                    {error && (
                        <p
                            className="border-2 border-hot bg-panel-2 px-3 py-2 font-pixel text-xs text-hot"
                            role="status"
                        >
                            {error}
                        </p>
                    )}

                    <div className="grid grid-cols-1 gap-3 border-t-2 border-dashed border-line pt-3">
                        <label className="flex items-center justify-between gap-2 font-pixel text-xs text-ink-dim">
                            <span>曲目</span>
                            <select
                                value={trackIndex}
                                onChange={(event) =>
                                    goToTrack(Number(event.target.value))
                                }
                                className="max-w-[200px] border-2 border-line-strong bg-screen px-2 py-1 font-sans text-xs text-ink outline-none focus:border-signal"
                            >
                                {musicTracks.map((track, index) => (
                                    <option value={index} key={track.src}>
                                        {track.title}
                                    </option>
                                ))}
                            </select>
                        </label>
                        <label className="flex items-center justify-between gap-3 font-pixel text-xs text-ink-dim">
                            <span>音量</span>
                            <input
                                type="range"
                                min="0"
                                max="1"
                                step="0.01"
                                value={volume}
                                onChange={(event) =>
                                    setVolume(Number(event.target.value))
                                }
                                aria-label="音乐音量"
                                className="w-36 accent-signal"
                            />
                        </label>
                    </div>
                </div>
            </section>

            <button
                ref={triggerRef}
                type="button"
                className="px-frame px-frame-thin px-solid px-hover inline-flex items-center gap-2.5 px-3.5 py-2.5 font-pixel text-xs text-ink"
                aria-expanded={isOpen}
                aria-controls="music-panel"
                onClick={() => setIsOpen(!isOpen)}
            >
                <span className="text-signal">
                    <Icon name="music" size={15} />
                </span>
                <span className="max-w-[140px] truncate">
                    {isPlaying ? currentTrack.title : 'BGM_DECK'}
                </span>
                {isPlaying ? (
                    <span className="px-eq text-signal" aria-hidden="true">
                        <i />
                        <i />
                        <i />
                    </span>
                ) : (
                    <span className="hidden text-ink-faint sm:inline">
                        来点音乐
                    </span>
                )}
            </button>

            <audio
                ref={audioRef}
                src={currentTrack.src}
                preload="none"
                onEnded={() => {
                    wantsPlayback.current = true
                    goToTrack(trackIndex + 1)
                }}
                onPause={() => setIsPlaying(false)}
                onPlay={() => {
                    setIsPlaying(true)
                    setError('')
                }}
                onTimeUpdate={(event) =>
                    setCurrentTime(event.currentTarget.currentTime)
                }
                onDurationChange={(event) =>
                    setDuration(
                        Number.isFinite(event.currentTarget.duration)
                            ? event.currentTarget.duration
                            : 0,
                    )
                }
                onError={() => {
                    setIsPlaying(false)
                    wantsPlayback.current = false
                    setError('音乐暂时无法加载，请稍后重试。')
                }}
            />
        </div>
    )
}
