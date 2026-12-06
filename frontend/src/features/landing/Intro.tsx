import { useEffect, useState } from "react"

/** How long the opening stays: the coral line, the last to draw, is whole by 1.4 s. */
export const INTRO_MS = 2500
const FADE_MS = 700

/**
 * The opening on the signed-out landing: a navy layer where the logo mark draws in line by line (the coral short line
 * last), then the name and "Nursing-home risk, monthly". It closes after 2.5 s, on a click or on any key. The caller
 * leaves it out under reduced motion.
 */
export function Intro({ onClose }: { onClose: () => void }) {
  const [closing, setClosing] = useState(false)
  useEffect(() => {
    if (closing) {
      const t = setTimeout(onClose, FADE_MS)
      return () => clearTimeout(t)
    }
    const close = () => setClosing(true)
    const t = setTimeout(close, INTRO_MS)
    window.addEventListener("keydown", close)
    return () => {
      clearTimeout(t)
      window.removeEventListener("keydown", close)
    }
  }, [closing, onClose])
  // the six lines of the mark, in drawing order, with when each starts
  const lines: { x: number; y: number; w: number; h: number; at: number; v?: boolean; coral?: boolean }[] = [
    { x: 0, y: 0, w: 4.4, h: 40, at: 0.1, v: true },
    { x: 10.8, y: 0.6, w: 60.2, h: 2.4, at: 0.3 },
    { x: 35.5, y: 11.8, w: 35.5, h: 2.4, at: 0.42 },
    { x: 10.8, y: 23, w: 60.2, h: 2.4, at: 0.54 },
    { x: 10.8, y: 34.2, w: 60.2, h: 2.4, at: 0.66 },
    { x: 10.8, y: 11.8, w: 20.6, h: 2.4, at: 0.85, coral: true },
  ]
  return (
    <div
      role="dialog"
      aria-label="Precursor Intelligence"
      data-closing={closing || undefined}
      onClick={() => setClosing(true)}
      className="landing-intro fixed inset-0 z-50 grid cursor-pointer place-items-center bg-night text-on-navy"
    >
      <div className="grid justify-items-center gap-[22px]">
        <svg viewBox="0 0 71 40" aria-hidden className="landing-intro-mark h-[85px] w-[150px] overflow-visible">
          {lines.map((l) => (
            <rect
              key={`${l.x}-${l.y}`}
              x={l.x}
              y={l.y}
              width={l.w}
              height={l.h}
              className={l.v ? "v fill-on-navy" : l.coral ? "fill-accent-coral" : "fill-on-navy"}
              style={{ animationDelay: `${l.at}s` }}
            />
          ))}
        </svg>
        <p className="landing-fade-up text-[2.125rem] tracking-[-0.025em]" style={{ animationDelay: "1.05s" }}>
          <span className="font-extrabold">Precursor</span> Intelligence
        </p>
        <p
          className="landing-fade-up font-mono text-xs tracking-[0.25em] text-on-navy/65 landing-light:text-on-navy/75 uppercase"
          style={{ animationDelay: "1.35s" }}
        >
          Nursing-home risk, monthly
        </p>
      </div>
      <span className="absolute bottom-6 text-xs text-on-navy/65 landing-light:text-on-navy/75">Click to skip</span>
    </div>
  )
}
