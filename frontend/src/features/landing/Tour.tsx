import { Pause, Play } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { cn } from "@/lib/format"

/** The landing's parts in order, each with how long the tour stays (the last stops it). */
export const STOPS = [
  { id: "l-top", name: "Overview", ms: 7500 },
  { id: "l-map", name: "Risk map", ms: 6500 },
  { id: "l-how", name: "How it works", ms: 5500 },
  { id: "l-predict", name: "What we predict", ms: 5000 },
  { id: "l-product", name: "Inside the app", ms: 5000 },
  { id: "l-close", name: "Get access", ms: 0 },
] as const

const IDLE_MS = 6000
const NAV = 64 // the sticky nav's height
const SCROLL_KEYS = new Set(["ArrowDown", "ArrowUp", "PageDown", "PageUp", " ", "Home", "End"])

const topOf = (i: number) => {
  const el = document.getElementById(STOPS[i]!.id)
  return i === 0 || !el ? 0 : el.getBoundingClientRect().top + window.scrollY - NAV
}
/** The part the reader is looking at. */
const nearest = () => {
  const y = window.scrollY + NAV + 40
  let best = 0
  STOPS.forEach((_, i) => {
    if (topOf(i) <= y) best = i
  })
  return best
}

/**
 * The auto-tour: a small bar at the bottom with pause/play, one dot per part and a progress line. It moves through the
 * parts, staying on each for its time, and stops on the last. The reader scrolling pauses it; if it is still playing,
 * it picks up from the nearest part after 6 s. A dot jumps to its part. `start` turns true when the intro has closed.
 * The caller leaves it out under reduced motion.
 */
export function Tour({ start }: { start: boolean }) {
  const [idx, setIdx] = useState(0)
  const [playing, setPlaying] = useState(true)
  // the progress line runs while a part's time is counting
  const [running, setRunning] = useState<{ idx: number; ms: number } | null>(null)
  // the buttons' actions, set by the effect that owns the tour's timers
  const api = useRef<{ toggle: () => void; jump: (i: number) => void } | null>(null)

  useEffect(() => {
    if (!start) return
    let on = true
    let timer: ReturnType<typeof setTimeout> | undefined
    let idle: ReturnType<typeof setTimeout> | undefined
    // set while the tour's own smooth scroll runs: its scroll events aren't the reader's
    let moving: ReturnType<typeof setTimeout> | undefined
    const play = (v: boolean) => {
      on = v
      setPlaying(v)
    }
    const stop = () => {
      clearTimeout(timer)
      clearTimeout(idle)
      clearTimeout(moving)
      moving = undefined
      setRunning(null)
    }
    /** Count the time on part `i`, then move on; the last part stops the tour. */
    const schedule = (i: number) => {
      clearTimeout(timer)
      const ms = STOPS[i]!.ms
      if (!on) return setRunning(null)
      if (!ms) {
        play(false)
        return setRunning(null)
      }
      setRunning({ idx: i, ms })
      timer = setTimeout(() => goTo(i + 1), ms)
    }
    const goTo = (i: number) => {
      const next = Math.max(0, Math.min(STOPS.length - 1, i))
      stop()
      setIdx(next)
      window.scrollTo({ top: topOf(next), behavior: "smooth" })
      moving = setTimeout(() => {
        moving = undefined
        schedule(next)
      }, 1100)
    }
    // the reader scrolling: pause, and if still playing pick up from the nearest part after a while
    const onUser = (e: Event) => {
      if (e instanceof KeyboardEvent && !SCROLL_KEYS.has(e.key)) return
      stop()
      setIdx(nearest())
      if (on)
        idle = setTimeout(() => {
          const n = nearest()
          setIdx(n)
          schedule(n)
        }, IDLE_MS)
    }
    const onScroll = () => {
      if (!moving) setIdx(nearest())
    }
    api.current = {
      toggle: () => {
        if (on) {
          play(false)
          stop()
        } else {
          play(true)
          const n = nearest()
          goTo(n === STOPS.length - 1 ? 0 : n + 1)
        }
      },
      jump: (i) => {
        play(true)
        goTo(i)
      },
    }
    // the tour starts half a second after the intro closes
    const kick = setTimeout(() => schedule(0), 500)
    window.addEventListener("wheel", onUser, { passive: true })
    window.addEventListener("touchstart", onUser, { passive: true })
    window.addEventListener("keydown", onUser)
    window.addEventListener("scroll", onScroll, { passive: true })
    return () => {
      clearTimeout(kick)
      stop()
      api.current = null
      window.removeEventListener("wheel", onUser)
      window.removeEventListener("touchstart", onUser)
      window.removeEventListener("keydown", onUser)
      window.removeEventListener("scroll", onScroll)
    }
  }, [start])

  return (
    <div
      role="group"
      aria-label="Auto tour"
      className="fixed bottom-5 left-1/2 z-40 flex -translate-x-1/2 items-center gap-3 rounded-full border border-accent-teal/25 bg-night/85 py-1.5 pr-3 pl-1.5 text-[0.78125rem] text-on-navy backdrop-blur-md print:hidden"
    >
      <button
        type="button"
        onClick={() => api.current?.toggle()}
        aria-label={playing ? "Pause the tour" : "Play the tour"}
        className="grid size-[30px] place-items-center rounded-full bg-accent-teal text-night"
      >
        {playing ? <Pause aria-hidden className="size-3.5" /> : <Play aria-hidden className="size-3.5" />}
      </button>
      <span className="hidden min-w-[7.5rem] text-on-navy/70 sm:inline" aria-live="polite">
        {playing ? "" : "Paused · "}
        {STOPS[idx]!.name}
      </span>
      <span className="flex gap-1.5">
        {STOPS.map((s, i) => (
          <button
            key={s.id}
            type="button"
            aria-label={`Go to ${s.name}`}
            aria-current={i === idx || undefined}
            onClick={() => api.current?.jump(i)}
            className={cn(
              "h-[7px] rounded transition-[width,background-color] duration-300",
              i === idx ? "w-[22px] bg-accent-teal" : "w-[7px] bg-on-navy/30 hover:bg-on-navy/60",
            )}
          />
        ))}
      </span>
      <span aria-hidden className="absolute inset-x-[18px] bottom-0.5 h-0.5 overflow-hidden rounded-full">
        {running && (
          <i
            key={`${running.idx}-${running.ms}`}
            className="block h-full origin-left bg-accent-teal"
            style={{ animation: `tour-progress ${running.ms}ms linear forwards` }}
          />
        )}
      </span>
    </div>
  )
}
