import { useSyncExternalStore } from 'react'

export type Theme = 'light' | 'dark'

function getTheme(): Theme {
    return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'
}

function subscribe(callback: () => void) {
    window.addEventListener('themechange', callback)
    return () => window.removeEventListener('themechange', callback)
}

export function useTheme() {
    const theme = useSyncExternalStore(
        subscribe,
        getTheme,
        () => 'dark' as const,
    )
    const toggleTheme = () => {
        const next: Theme = getTheme() === 'light' ? 'dark' : 'light'
        document.documentElement.dataset.theme = next
        const meta = document.querySelector('meta[name="theme-color"]')
        if (meta) {
            meta.setAttribute('content', next === 'dark' ? '#04070c' : '#e4ead3')
        }
        try {
            localStorage.setItem('site-theme', next)
        } catch {
            /* Storage can be unavailable. */
        }
        window.dispatchEvent(new Event('themechange'))
    }
    return { theme, toggleTheme }
}
