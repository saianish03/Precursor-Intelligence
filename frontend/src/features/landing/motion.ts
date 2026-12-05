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

/**
 * A number counting up from 0 over 1 s (easing out) once `run` turns true; the final value at once under reduced
 * motion or without requestAnimationFrame.
 */
export function useCountUp(value: number, run: boolean) {
  const [instant] = useState(() => prefersReducedMotion() || typeof requestAnimationFrame === "undefined")
  const [shown, setShown] = useState(0)
  useEffect(() => {
    if (!run || instant) return
    const t0 = performance.now()
    let frame = 0
    const step = (now: number) => {
      const p = Math.min(1, (now - t0) / 1000)
      setShown(value * (1 - (1 - p) ** 3))
      if (p < 1) frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [value, run, instant])
  return instant ? value : shown
}
