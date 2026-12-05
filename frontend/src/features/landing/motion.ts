import { useEffect, useState, type RefObject } from "react"

/** True when the reader asked for less motion; then every animation shows its final state at once. */
export const prefersReducedMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false

/**
 * True once the element has been on screen (35% of it), and from then on. Without IntersectionObserver (an old
 * browser, the tests) it counts as seen at once, so nothing waits for an event that never comes.
 */
export function useSeen(ref: RefObject<Element | null>, threshold = 0.35) {
  const [seen, setSeen] = useState(() => typeof IntersectionObserver === "undefined")
  useEffect(() => {
    const el = ref.current
    if (seen || !el) return
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setSeen(true)
          io.disconnect()
        }
      },
      { threshold },
    )
    io.observe(el)
    return () => io.disconnect()
  }, [ref, seen, threshold])
  return seen
}
