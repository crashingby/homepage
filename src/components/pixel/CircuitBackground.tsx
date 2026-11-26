import { useEffect, useRef } from 'react'

type Point = { x: number; y: number }

type Trace = {
    points: Point[]
    lengths: number[]
    totalLength: number
}

type Pulse = {
    traceIndex: number
    distance: number
    speed: number
    tailLength: number
    colorIndex: 0 | 1 | 2
}

type Chip = {
    x: number
    y: number
    w: number
    h: number
    label: string
    pins: number
}

type BitStream = {
    x: number
    y: number
    speed: number
    length: number
    chars: string[]
    tick: number
    colorIndex: 0 | 1
}

type Spark = {
    x: number
    y: number
    vx: number
    vy: number
    life: number
    maxLife: number
    colorIndex: 0 | 1 | 2
}

const GRID = 28
const CHIP_LABELS = [
    'GPU-SM',
    'CUDA-0',
    'SRAM',
    'ALU-64',
    'TENSOR',
    'BUS-X8',
    'NVLINK',
    'CLK-1G',
    'L2-MEM',
    'DMA-IO',
]
const STREAM_CHARS = '0101010101010101ABCDEF0x[]<>+-|='.split('')

function pick<T>(arr: readonly T[]): T {
    return arr[Math.floor(Math.random() * arr.length)]
}

function getPalette() {
    const isDark = document.documentElement.dataset.theme !== 'light'
    if (isDark) {
        return {
            isDark: true,
            bg: '#04070c',
            gridDot: 'rgba(61, 255, 142, 0.08)',
            trace: 'rgba(44, 108, 86, 0.34)',
            viaFill: '#07111a',
            viaRing: 'rgba(61, 255, 142, 0.42)',
            chipFill: 'rgba(8, 17, 26, 0.72)',
            chipBorder: 'rgba(54, 128, 102, 0.44)',
            chipPin: 'rgba(63, 216, 255, 0.34)',
            chipLabel: 'rgba(130, 198, 168, 0.38)',
            pulses: ['#3dff8e', '#3fd8ff', '#ffc043'] as const,
            pulseGlow: [
                'rgba(61, 255, 142, 0.35)',
                'rgba(63, 216, 255, 0.32)',
                'rgba(255, 192, 67, 0.3)',
            ] as const,
            streamHead: ['rgba(61, 255, 142, 0.52)', 'rgba(63, 216, 255, 0.46)'] as const,
            streamTail: ['rgba(61, 255, 142, 0.16)', 'rgba(63, 216, 255, 0.14)'] as const,
            mouseGlow: 'rgba(61, 255, 142, 0.65)',
        }
    }
    return {
        isDark: false,
        bg: '#e4ead3',
        gridDot: 'rgba(21, 36, 27, 0.09)',
        trace: 'rgba(52, 108, 72, 0.24)',
        viaFill: '#e4ead3',
        viaRing: 'rgba(18, 136, 74, 0.42)',
        chipFill: 'rgba(216, 224, 196, 0.65)',
        chipBorder: 'rgba(72, 114, 80, 0.38)',
        chipPin: 'rgba(10, 115, 147, 0.34)',
        chipLabel: 'rgba(21, 36, 27, 0.35)',
        pulses: ['#12884a', '#0a7393', '#a96400'] as const,
        pulseGlow: [
            'rgba(18, 136, 74, 0.24)',
            'rgba(10, 115, 147, 0.22)',
            'rgba(169, 100, 0, 0.2)',
        ] as const,
        streamHead: ['rgba(18, 136, 74, 0.42)', 'rgba(10, 115, 147, 0.36)'] as const,
        streamTail: ['rgba(18, 136, 74, 0.14)', 'rgba(10, 115, 147, 0.12)'] as const,
        mouseGlow: 'rgba(18, 136, 74, 0.55)',
    }
}

function buildScene(width: number, height: number) {
    const cols = Math.max(8, Math.ceil(width / GRID))
    const rows = Math.max(8, Math.ceil(height / GRID))

    // 1. Place IC chips across the viewport on grid coordinates
    const chipCount = Math.min(10, Math.max(4, Math.floor((width * height) / 180000)))
    const chips: Chip[] = []
    for (let i = 0; i < chipCount * 3 && chips.length < chipCount; i++) {
        const wCells = Math.random() > 0.45 ? 4 : 3
        const hCells = Math.random() > 0.5 ? 3 : 2
        const cx = (1 + Math.floor(Math.random() * Math.max(1, cols - wCells - 2))) * GRID
        const cy = (1 + Math.floor(Math.random() * Math.max(1, rows - hCells - 2))) * GRID
        const w = wCells * GRID
        const h = hCells * GRID
        const overlaps = chips.some(
            (c) =>
                cx < c.x + c.w + GRID * 2 &&
                cx + w + GRID * 2 > c.x &&
                cy < c.y + c.h + GRID * 2 &&
                cy + h + GRID * 2 > c.y,
        )
        if (!overlaps) {
            chips.push({
                x: cx,
                y: cy,
                w,
                h,
                label: CHIP_LABELS[chips.length % CHIP_LABELS.length],
                pins: Math.max(3, wCells),
            })
        }
    }

    // 2. Build orthogonal + 45-degree PCB traces
    const traceCount = Math.min(46, Math.max(18, Math.floor((width + height) / 52)))
    const traces: Trace[] = []
    const vias: Point[] = []

    const dirs: Point[] = [
        { x: 1, y: 0 },
        { x: -1, y: 0 },
        { x: 0, y: 1 },
        { x: 0, y: -1 },
        { x: 1, y: 1 },
        { x: -1, y: 1 },
        { x: 1, y: -1 },
        { x: -1, y: -1 },
    ]

    for (let i = 0; i < traceCount; i++) {
        let sx: number
        let sy: number
        if (chips.length && i < chips.length * 2) {
            const chip = chips[i % chips.length]
            const side = i % 4
            if (side === 0) {
                sx = chip.x + Math.floor(chip.w / GRID / 2) * GRID
                sy = chip.y
            } else if (side === 1) {
                sx = chip.x + chip.w
                sy = chip.y + Math.floor(chip.h / GRID / 2) * GRID
            } else if (side === 2) {
                sx = chip.x + Math.floor(chip.w / GRID / 2) * GRID
                sy = chip.y + chip.h
            } else {
                sx = chip.x
                sy = chip.y + Math.floor(chip.h / GRID / 2) * GRID
            }
        } else {
            sx = Math.floor(Math.random() * cols) * GRID
            sy = Math.floor(Math.random() * rows) * GRID
        }

        const points: Point[] = [{ x: sx, y: sy }]
        let curX = sx
        let curY = sy
        let dirIndex = Math.floor(Math.random() * 4)
        const segments = 3 + Math.floor(Math.random() * 5)

        for (let s = 0; s < segments; s++) {
            const useDiag = s > 0 && Math.random() < 0.25
            const dir = useDiag
                ? dirs[4 + Math.floor(Math.random() * 4)]
                : dirs[dirIndex]
            const steps = useDiag
                ? 1 + Math.floor(Math.random() * 2)
                : 2 + Math.floor(Math.random() * 6)
            const nx = Math.max(0, Math.min(cols * GRID, curX + dir.x * steps * GRID))
            const ny = Math.max(0, Math.min(rows * GRID, curY + dir.y * steps * GRID))
            if (nx !== curX || ny !== curY) {
                points.push({ x: nx, y: ny })
                curX = nx
                curY = ny
            }
            // turn 90 degrees on next orthogonal step
            dirIndex =
                dirIndex < 2
                    ? 2 + Math.floor(Math.random() * 2)
                    : Math.floor(Math.random() * 2)
        }

        if (points.length >= 2) {
            const lengths: number[] = []
            let totalLength = 0
            for (let j = 0; j < points.length - 1; j++) {
                const len = Math.hypot(
                    points[j + 1].x - points[j].x,
                    points[j + 1].y - points[j].y,
                )
                lengths.push(len)
                totalLength += len
            }
            if (totalLength > GRID * 2) {
                traces.push({ points, lengths, totalLength })
                vias.push(points[0], points[points.length - 1])
            }
        }
    }

    // 3. Electric current pulses riding along traces
    const pulseCount = Math.min(34, Math.max(14, Math.floor(traces.length * 0.85)))
    const pulses: Pulse[] = Array.from({ length: pulseCount }, (_, i) => {
        const traceIndex = i % Math.max(1, traces.length)
        const total = traces[traceIndex]?.totalLength ?? 100
        return {
            traceIndex,
            distance: Math.random() * total,
            speed: 55 + Math.random() * 95,
            tailLength: 26 + Math.random() * 44,
            colorIndex: (i % 5 === 0 ? 2 : i % 2 === 0 ? 0 : 1) as 0 | 1 | 2,
        }
    })

    // 4. Sparse 0/1 & hex bit streams drifting in background lanes
    const streamCount = Math.min(24, Math.max(8, Math.floor(width / 82)))
    const streams: BitStream[] = Array.from({ length: streamCount }, (_, i) => {
        const length = 5 + Math.floor(Math.random() * 8)
        const lane = Math.floor(((i + 0.5) / streamCount) * cols)
        return {
            x: lane * GRID + GRID * 0.5,
            y: Math.random() * height,
            speed: 22 + Math.random() * 32,
            length,
            chars: Array.from({ length }, () => pick(STREAM_CHARS)),
            tick: Math.random() * 10,
            colorIndex: (i % 3 === 0 ? 1 : 0) as 0 | 1,
        }
    })

    return { chips, traces, vias, pulses, streams }
}

function pointOnTrace(trace: Trace, dist: number): Point {
    let remaining = Math.max(0, Math.min(trace.totalLength, dist))
    for (let i = 0; i < trace.lengths.length; i++) {
        const segLen = trace.lengths[i]
        if (remaining <= segLen || i === trace.lengths.length - 1) {
            const t = segLen > 0 ? remaining / segLen : 0
            const a = trace.points[i]
            const b = trace.points[i + 1]
            return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t }
        }
        remaining -= segLen
    }
    return trace.points[trace.points.length - 1]
}

export function CircuitBackground() {
    const canvasRef = useRef<HTMLCanvasElement>(null)

    useEffect(() => {
        const canvas = canvasRef.current
        const ctx = canvas?.getContext('2d')
        if (!canvas || !ctx) return

        const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
        let palette = getPalette()
        let width = window.innerWidth
        let height = window.innerHeight
        let dpr = Math.min(window.devicePixelRatio || 1, 2)
        let scene = buildScene(width, height)
        const sparks: Spark[] = []
        const mouse = { x: -9999, y: -9999 }
        let rafId = 0
        let lastTime = performance.now()

        const resize = () => {
            width = window.innerWidth
            height = window.innerHeight
            dpr = Math.min(window.devicePixelRatio || 1, 2)
            canvas.width = Math.floor(width * dpr)
            canvas.height = Math.floor(height * dpr)
            canvas.style.width = `${width}px`
            canvas.style.height = `${height}px`
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
            scene = buildScene(width, height)
            if (reducedMotion) render(0)
        }

        const refreshPalette = () => {
            palette = getPalette()
            if (reducedMotion) render(0)
        }

        const onMouseMove = (event: MouseEvent) => {
            mouse.x = event.clientX
            mouse.y = event.clientY
        }

        const onMouseLeave = () => {
            mouse.x = -9999
            mouse.y = -9999
        }

        const onClick = (event: MouseEvent) => {
            if (reducedMotion) return
            const dirs = [
                [1, 0],
                [-1, 0],
                [0, 1],
                [0, -1],
                [1, 1],
                [-1, 1],
                [1, -1],
                [-1, -1],
            ]
            for (const [dx, dy] of dirs) {
                sparks.push({
                    x: event.clientX,
                    y: event.clientY,
                    vx: dx * (55 + Math.random() * 75),
                    vy: dy * (55 + Math.random() * 75),
                    life: 0.45 + Math.random() * 0.3,
                    maxLife: 0.75,
                    colorIndex: Math.floor(Math.random() * 3) as 0 | 1 | 2,
                })
            }
        }

        const render = (dt: number) => {
            ctx.clearRect(0, 0, width, height)

            // 1. Subtle solder-mask pixel grid dots
            ctx.fillStyle = palette.gridDot
            for (let x = 0; x < width; x += GRID) {
                for (let y = 0; y < height; y += GRID) {
                    ctx.fillRect(x - 1, y - 1, 2, 2)
                }
            }

            // 2. Sparse 01 / hex binary streams inside the board
            ctx.font = '11px "JetBrains Mono", Consolas, monospace'
            ctx.textAlign = 'center'
            ctx.textBaseline = 'middle'
            for (const stream of scene.streams) {
                stream.y += stream.speed * dt
                stream.tick += dt
                if (stream.tick > 0.22) {
                    stream.tick = 0
                    const flipIdx = Math.floor(Math.random() * stream.chars.length)
                    stream.chars[flipIdx] = pick(STREAM_CHARS)
                }
                if (stream.y - stream.length * 16 > height) {
                    stream.y = -16
                }
                for (let i = 0; i < stream.length; i++) {
                    const cy = stream.y - i * 15
                    if (cy < -16 || cy > height + 16) continue
                    ctx.fillStyle =
                        i === 0
                            ? palette.streamHead[stream.colorIndex]
                            : palette.streamTail[stream.colorIndex]
                    ctx.fillText(stream.chars[i], stream.x, cy)
                }
            }

            // 3. IC chips with metallic pins
            ctx.lineWidth = 2
            ctx.font = '9px "Press Start 2P", Consolas, monospace'
            for (const chip of scene.chips) {
                // Pins around chip
                ctx.fillStyle = palette.chipPin
                const stepX = chip.w / (chip.pins + 1)
                for (let p = 1; p <= chip.pins; p++) {
                    const px = Math.round(chip.x + stepX * p)
                    ctx.fillRect(px - 1, chip.y - 6, 3, 6)
                    ctx.fillRect(px - 1, chip.y + chip.h, 3, 6)
                }
                const sidePins = Math.max(2, Math.round(chip.h / GRID))
                const stepY = chip.h / (sidePins + 1)
                for (let p = 1; p <= sidePins; p++) {
                    const py = Math.round(chip.y + stepY * p)
                    ctx.fillRect(chip.x - 6, py - 1, 6, 3)
                    ctx.fillRect(chip.x + chip.w, py - 1, 6, 3)
                }

                // Package body
                ctx.fillStyle = palette.chipFill
                ctx.fillRect(chip.x, chip.y, chip.w, chip.h)
                ctx.strokeStyle = palette.chipBorder
                ctx.strokeRect(chip.x + 1, chip.y + 1, chip.w - 2, chip.h - 2)

                // Pin-1 square marker & label
                ctx.fillStyle = palette.viaRing
                ctx.fillRect(chip.x + 6, chip.y + 6, 4, 4)
                ctx.fillStyle = palette.chipLabel
                ctx.fillText(chip.label, chip.x + chip.w / 2, chip.y + chip.h / 2 + 2)
            }

            // 4. Copper PCB traces
            ctx.strokeStyle = palette.trace
            ctx.lineWidth = 2
            ctx.lineCap = 'square'
            ctx.lineJoin = 'miter'
            ctx.beginPath()
            for (const trace of scene.traces) {
                const pts = trace.points
                ctx.moveTo(pts[0].x, pts[0].y)
                for (let i = 1; i < pts.length; i++) {
                    ctx.lineTo(pts[i].x, pts[i].y)
                }
            }
            ctx.stroke()

            // 5. Via solder pads (illuminated near pointer)
            for (const via of scene.vias) {
                const nearMouse =
                    Math.hypot(via.x - mouse.x, via.y - mouse.y) < 120
                ctx.fillStyle = palette.viaFill
                ctx.fillRect(via.x - 3, via.y - 3, 6, 6)
                ctx.strokeStyle = nearMouse ? palette.mouseGlow : palette.viaRing
                ctx.lineWidth = 2
                ctx.strokeRect(via.x - 3, via.y - 3, 6, 6)
            }

            // 6. Electric current pulses traveling along traces
            for (const pulse of scene.pulses) {
                const trace = scene.traces[pulse.traceIndex]
                if (!trace) continue
                pulse.distance += pulse.speed * dt
                if (pulse.distance > trace.totalLength + pulse.tailLength) {
                    pulse.traceIndex = Math.floor(Math.random() * scene.traces.length)
                    pulse.distance = 0
                    pulse.colorIndex = (
                        Math.random() < 0.18 ? 2 : Math.random() < 0.55 ? 0 : 1
                    ) as 0 | 1 | 2
                    continue
                }

                const headDist = Math.min(trace.totalLength, pulse.distance)
                const tailDist = Math.max(0, pulse.distance - pulse.tailLength)
                const steps = 6
                const color = palette.pulses[pulse.colorIndex]
                const glow = palette.pulseGlow[pulse.colorIndex]

                // Segmented pixel trail
                for (let s = 0; s < steps; s++) {
                    const d = tailDist + ((headDist - tailDist) * s) / steps
                    const pt = pointOnTrace(trace, d)
                    const size = s === steps - 1 ? 4 : 3
                    ctx.fillStyle = s > steps - 3 ? color : glow
                    ctx.fillRect(
                        Math.round(pt.x - size / 2),
                        Math.round(pt.y - size / 2),
                        size,
                        size,
                    )
                }

                // Bright leading electron head
                if (pulse.distance <= trace.totalLength) {
                    const head = pointOnTrace(trace, headDist)
                    ctx.fillStyle = glow
                    ctx.fillRect(Math.round(head.x - 5), Math.round(head.y - 5), 10, 10)
                    ctx.fillStyle = color
                    ctx.fillRect(Math.round(head.x - 2), Math.round(head.y - 2), 4, 4)
                }
            }

            // 7. Click sparks (pixel bursts moving along cardinal/diagonal axes)
            for (let i = sparks.length - 1; i >= 0; i--) {
                const spark = sparks[i]
                spark.x += spark.vx * dt
                spark.y += spark.vy * dt
                spark.life -= dt
                if (spark.life <= 0) {
                    sparks.splice(i, 1)
                    continue
                }
                ctx.globalAlpha = Math.max(0, spark.life / spark.maxLife)
                ctx.fillStyle = palette.pulses[spark.colorIndex]
                ctx.fillRect(Math.round(spark.x - 2), Math.round(spark.y - 2), 4, 4)
                ctx.globalAlpha = 1
            }
        }

        const loop = (now: number) => {
            rafId = requestAnimationFrame(loop)
            if (document.hidden) {
                lastTime = now
                return
            }
            const dt = Math.min(0.05, (now - lastTime) / 1000)
            lastTime = now
            render(dt)
        }

        resize()
        window.addEventListener('resize', resize)
        window.addEventListener('themechange', refreshPalette)
        window.addEventListener('mousemove', onMouseMove, { passive: true })
        window.addEventListener('mouseleave', onMouseLeave)
        window.addEventListener('click', onClick)

        const observer = new MutationObserver(refreshPalette)
        observer.observe(document.documentElement, {
            attributes: true,
            attributeFilter: ['data-theme'],
        })

        if (reducedMotion) {
            render(0)
        } else {
            rafId = requestAnimationFrame(loop)
        }

        return () => {
            cancelAnimationFrame(rafId)
            observer.disconnect()
            window.removeEventListener('resize', resize)
            window.removeEventListener('themechange', refreshPalette)
            window.removeEventListener('mousemove', onMouseMove)
            window.removeEventListener('mouseleave', onMouseLeave)
            window.removeEventListener('click', onClick)
        }
    }, [])

    return (
        <canvas
            ref={canvasRef}
            className="circuit-bg fixed inset-0 z-0 pointer-events-none"
            aria-hidden="true"
        />
    )
}
