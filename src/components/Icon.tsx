import type { CSSProperties } from 'react'
import { PixelIcon, type IconName } from './pixel/PixelArt'

export type { IconName }

export function Icon({
    name,
    size = 18,
    style,
    className,
}: {
    name: IconName
    size?: number
    style?: CSSProperties
    className?: string
}) {
    return <PixelIcon name={name} size={size} style={style} className={className} />
}
