import { useCallback, useSyncExternalStore } from "react"

/*
 * Light or dark (DESIGN.md, Dark mode): `data-theme` on <html>, saved in this browser. An inline script in index.html
 * sets it before the app loads, so a dark page never flashes white; this module reads and changes it after that.
 */
export type Theme = "light" | "dark"
export const THEME_KEY = "precursor-theme"

/** The theme saved in this browser: light unless "dark" was saved (storage can be blocked, which reads as light). */
export function savedTheme(): Theme {
  try {
    return localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light"
  } catch {
    return "light"
  }
}

const current = (): Theme => (document.documentElement.dataset.theme === "dark" ? "dark" : "light")

/** Sets the theme on the page and saves it. */
export function setTheme(theme: Theme) {
  document.documentElement.dataset.theme = theme
  try {
    localStorage.setItem(THEME_KEY, theme)
  } catch {
    // storage blocked: the theme still applies until the page closes
  }
}

// Every component using the hook follows the attribute, whoever changes it.
const subscribe = (onChange: () => void) => {
  const observer = new MutationObserver(onChange)
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] })
  return () => observer.disconnect()
}

export function useTheme() {
  const theme = useSyncExternalStore(subscribe, current, () => "light" as Theme)
  const toggle = useCallback(() => setTheme(current() === "dark" ? "light" : "dark"), [])
  return { theme, setTheme, toggle }
}
