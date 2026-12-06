import { useEffect, useRef, useState, type ReactNode } from "react"
import { cn } from "@/lib/format"
import { prefersReducedMotion } from "./motion"

/**
 * Made-up scores for five made-up homes over three months (the card says "Illustrative scores"): the care center
 * climbs into the serious band. Nothing here comes from the API, and no real facility is shown.
 */
const SCORES = [
  [0.21, 0.48, 0.12, 0.33, 0.09],
  [0.24, 0.61, 0.11, 0.29, 0.1],
  [0.27, 0.742, 0.1, 0.31, 0.08],
]
const CENTRES = [70, 210, 347, 470, 585]
const SCAN_MS = 3200
const PAUSE_MS = 2600

type Band = "low" | "mid" | "hot"
const band = (v: number): Band => (v >= 0.5 ? "hot" : v >= 0.25 ? "mid" : "low")

/** "Nov 2026" for the month `back` months before `scoreMonth` (YYYY-MM-DD). */
function monthLabel(scoreMonth: string, back: number) {
  const d = new Date(`${scoreMonth.slice(0, 7)}-01T00:00:00Z`)
  d.setUTCMonth(d.getUTCMonth() - back)
  return d.toLocaleDateString("en-US", { timeZone: "UTC", month: "short", year: "numeric" })
}

/**
 * The hero's street of homes, rescanned month by month: a light passes over the street and each home's tag and
 * colour change as it is reached. It replays every few seconds, and on "Replay the scan". Under reduced motion it
 * shows the last month and the replay steps a month at once.
 */
export function Street({ scoreMonth }: { scoreMonth?: string }) {
  const labels = [2, 1, 0].map((back) =>
    scoreMonth ? monthLabel(scoreMonth, back) : ["2 months ago", "Last month", "This month"][2 - back]!,
  )
  const [k, setK] = useState(2)
  const [painted, setPainted] = useState(SCORES[2]!)
  const [scanX, setScanX] = useState<number | null>(null)
  // "Replay the scan": set by the effect that owns the loop
  const replay = useRef<() => void>(() => {})

  useEffect(() => {
    const reduced = prefersReducedMotion() || typeof requestAnimationFrame === "undefined"
    let month = 2
    let busy = false
    let frame = 0
    let loop: ReturnType<typeof setTimeout> | undefined
    /** Scan the street into month `next`; `auto` goes on to the next month after a pause. */
    const scan = (next: number, auto: boolean) => {
      if (busy) return
      const target = SCORES[next]!
      month = next
      setK(next)
      if (reduced) return setPainted(target)
      busy = true
      const done = new Set<number>()
      const t0 = performance.now()
      const step = (now: number) => {
        const p = Math.min(1, (now - t0) / SCAN_MS)
        const x = -60 + 760 * p
        setScanX(x)
        CENTRES.forEach((cx, i) => {
          if (!done.has(i) && x >= cx) {
            done.add(i)
            setPainted((prev) => prev.map((v, j) => (j === i ? target[i]! : v)))
          }
        })
        if (p < 1) frame = requestAnimationFrame(step)
        else {
          setScanX(null)
          busy = false
          if (auto) loop = setTimeout(() => scan((next + 1) % 3, true), PAUSE_MS)
        }
      }
      frame = requestAnimationFrame(step)
    }
    replay.current = () => {
      clearTimeout(loop)
      scan((month + 1) % 3, false)
    }
    if (!reduced) loop = setTimeout(() => scan(0, true), PAUSE_MS)
    return () => {
      clearTimeout(loop)
      cancelAnimationFrame(frame)
    }
  }, [])

  const scanning = scanX !== null
  return (
    <figure className="min-w-0 rounded-xl border border-accent-teal/22 bg-night-2/75 px-[18px] pt-4 pb-3">
      <figcaption className="flex flex-wrap items-baseline justify-between gap-x-2.5 gap-y-1 border-b border-accent-teal/15 pb-2">
        <span className="font-bold text-on-navy">Every home, every month</span>
        <span className="rounded bg-accent-amber/12 px-2 py-0.5 font-mono text-[0.6875rem] tracking-[0.06em] text-accent-amber uppercase">
          Illustrative scores
        </span>
      </figcaption>
      <svg
        viewBox="0 96 640 222"
        role="img"
        aria-label="Five nursing homes scored month by month; the care center rises into the serious band."
        className="mt-1.5 block h-auto w-full"
      >
        <defs>
          <linearGradient id="landing-scan" x1="0" x2="1">
            <stop offset="0" style={{ stopColor: "var(--color-accent-teal)", stopOpacity: 0 }} />
            <stop offset="0.5" style={{ stopColor: "var(--color-accent-teal)", stopOpacity: 0.16 }} />
            <stop offset="1" style={{ stopColor: "var(--color-accent-teal)", stopOpacity: 0 }} />
          </linearGradient>
        </defs>
        <text x="14" y="116" className="fill-on-navy/55 landing-light:fill-on-navy/75 font-mono text-[10.5px] tracking-[1.5px]">
          SCORING
        </text>
        <text x="14" y="136" className="fill-on-navy text-[17px] font-bold">
          {labels[k]}
        </text>
        <line x1="0" y1="300" x2="640" y2="300" strokeWidth="2" className="stroke-accent-teal/55" />
        <line x1="0" y1="310" x2="640" y2="310" strokeDasharray="10 8" className="stroke-accent-teal/55" />
        <Home b={band(painted[0]!)}>
          <Wall x={20} y={230} w={100} h={70} />
          <Win x={30} y={252} w={14} h={16} />
          <Win x={96} y={252} w={14} h={16} />
          <Win x={30} y={276} w={14} h={16} />
          <Win x={96} y={276} w={14} h={16} />
          <Door x={58} y={276} w={24} h={24} />
          <Care x={70} y={259} r={13} size={24} icon={<WheelIcon />} />
        </Home>
        <Home b={band(painted[1]!)}>
          <Wall x={135} y={200} w={150} h={100} />
          <Roof d="M128 200 L210 165 L292 200 Z" />
          <Care x={210} y={188} r={11} size={21} icon={<HeartIcon />} />
          {[147, 172, 230, 255].flatMap((x) => [
            <Win key={`${x}a`} x={x} y={214} w={18} h={18} />,
            <Win key={`${x}b`} x={x} y={252} w={18} h={18} />,
          ])}
          {/* the sign fills the gap between the window pairs (190 to 230), centred under the badge at x 210 */}
          <g data-testid="care-sign">
            <Door x={192} y={212} w={36} h={22} />
            {[
              ["CARE", 221.4],
              ["CENTER", 230.2],
            ].map(([word, y]) => (
              <text
                key={word}
                x="210"
                y={y}
                textAnchor="middle"
                className="fill-on-navy text-[7.2px] font-bold tracking-[0.04em] landing-light:fill-night"
              >
                {word}
              </text>
            ))}
          </g>
          <Door x={202} y={256} w={16} h={44} />
        </Home>
        <Home b={band(painted[2]!)}>
          <Wall x={300} y={245} w={95} h={55} />
          <Roof d="M294 245 L347 220 L401 245 Z" />
          <Care x={347} y={236} r={8} size={15} icon={<ElderIcon />} />
          <Win x={311} y={258} w={16} h={16} />
          <Win x={368} y={258} w={16} h={16} />
          <Door x={340} y={268} w={15} h={32} />
        </Home>
        <Home b={band(painted[3]!)}>
          <Wall x={410} y={190} w={120} h={110} />
          <Win x={422} y={208} w={16} h={16} />
          <Win x={500} y={208} w={16} h={16} />
          <Care x={470} y={216} r={13} size={24} icon={<CrossIcon />} />
          {[422, 448, 474, 500].map((x) => (
            <Win key={x} x={x} y={238} w={16} h={16} />
          ))}
          <Win x={422} y={270} w={16} h={16} />
          <Win x={500} y={270} w={16} h={16} />
          <Door x={459} y={268} w={22} h={32} />
        </Home>
        <Home b={band(painted[4]!)}>
          <Wall x={545} y={240} w={80} h={60} />
          <Roof d="M540 240 L585 218 L630 240 Z" />
          <Care x={585} y={232} r={7.2} size={14} icon={<BedIcon />} />
          <Win x={555} y={254} w={14} h={16} />
          <Win x={601} y={254} w={14} h={16} />
          <Door x={578} y={268} w={14} h={32} />
        </Home>
        {[
          [70, 196],
          [210, 128],
          [347, 184],
          [470, 154],
          [585, 182],
        ].map(([x, y], i) => (
          <Tag key={x} x={x!} y={y!} v={painted[i]!} dim={scanning && scanX! < CENTRES[i]!} />
        ))}
        {scanning && (
          <g transform={`translate(${scanX!.toFixed(1)} 0)`}>
            <rect x="-30" y="120" width="60" height="182" fill="url(#landing-scan)" />
            <line x1="0" y1="120" x2="0" y2="302" strokeWidth="1.5" strokeDasharray="4 4" className="stroke-accent-teal" />
          </g>
        )}
      </svg>
      <p className="mt-3 flex flex-wrap gap-3.5 text-[0.78125rem] text-on-navy/70">
        <Key className="border border-accent-teal bg-accent-teal/16">Under 25%</Key>
        <Key className="border border-accent-amber bg-accent-amber/28">25 to 50%</Key>
        <Key className="bg-accent-coral">50% and up</Key>
      </p>
      <div className="mt-2.5 flex flex-wrap items-center gap-3 border-t border-accent-teal/12 pt-2.5 text-sm text-on-navy/70">
        <button
          type="button"
          onClick={() => replay.current()}
          disabled={scanning}
          className="shrink-0 rounded-[7px] border border-on-navy/30 px-3 py-1.5 text-sm font-semibold text-on-navy hover:border-on-navy/60"
        >
          Replay the scan
        </button>
        <span>When CMS publishes, every home is rescanned. The care center climbs into the serious band.</span>
      </div>
    </figure>
  )
}

function Key({ className, children }: { className: string; children: ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <i aria-hidden className={cn("inline-block size-2.5 rounded-[2px]", className)} />
      {children}
    </span>
  )
}

const fade = "transition-[fill,stroke,color] duration-500"

/** One home: its parts take the colour of its band. */
function Home({ b, children }: { b: Band; children: ReactNode }) {
  return (
    <g data-band={b} className="group/home">
      {children}
    </g>
  )
}

function Wall({ x, y, w, h }: { x: number; y: number; w: number; h: number }) {
  return (
    <rect
      x={x}
      y={y}
      width={w}
      height={h}
      strokeWidth="2"
      className={cn(fade, "fill-night stroke-accent-teal group-data-[band=hot]/home:stroke-accent-coral")}
    />
  )
}

function Roof({ d }: { d: string }) {
  return (
    <path
      d={d}
      strokeWidth="2"
      strokeLinejoin="round"
      className={cn(
        fade,
        "fill-accent-teal/12 stroke-accent-teal group-data-[band=hot]/home:fill-accent-coral/16 group-data-[band=hot]/home:stroke-accent-coral",
      )}
    />
  )
}

function Win({ x, y, w, h }: { x: number; y: number; w: number; h: number }) {
  return (
    <rect
      x={x}
      y={y}
      width={w}
      height={h}
      strokeWidth="1.2"
      className={cn(
        fade,
        "fill-accent-teal/16 stroke-accent-teal",
        "group-data-[band=mid]/home:fill-accent-amber/28 group-data-[band=mid]/home:stroke-accent-amber",
        "group-data-[band=hot]/home:fill-accent-coral/40 group-data-[band=hot]/home:stroke-accent-coral",
      )}
    />
  )
}

function Door({ x, y, w, h }: { x: number; y: number; w: number; h: number }) {
  return (
    <rect
      x={x}
      y={y}
      width={w}
      height={h}
      rx="1"
      className={cn(fade, "fill-accent-teal/45 group-data-[band=hot]/home:fill-accent-coral")}
    />
  )
}

/** The round badge on each home, with what it cares for. */
function Care({ x, y, r, size, icon }: { x: number; y: number; r: number; size: number; icon: ReactNode }) {
  return (
    <g
      transform={`translate(${x} ${y})`}
      className={cn(fade, "text-accent-teal group-data-[band=hot]/home:text-accent-coral")}
    >
      <circle r={r} strokeWidth="1.4" className="fill-night stroke-current" />
      <svg x={-size / 2} y={-size / 2} width={size} height={size} viewBox="0 0 24 24">
        {icon}
      </svg>
    </g>
  )
}

/** A home's score tag. While the scan hasn't reached it yet, it dims. */
function Tag({ x, y, v, dim }: { x: number; y: number; v: number; dim: boolean }) {
  const b = band(v)
  return (
    <g transform={`translate(${x} ${y})`} className="transition-opacity duration-300" opacity={dim ? 0.25 : 1}>
      <rect
        x="-30"
        width="60"
        height="22"
        rx="4"
        className={cn(
          fade,
          b === "hot" ? "fill-accent-coral stroke-accent-coral" : "fill-night",
          b === "mid" && "stroke-accent-amber",
          b === "low" && "stroke-accent-teal",
        )}
      />
      <text
        y="15"
        textAnchor="middle"
        className={cn(
          fade,
          "text-[12.5px] font-bold",
          b === "hot" ? "fill-on-navy landing-light:fill-night" : b === "mid" ? "fill-accent-amber" : "fill-accent-teal",
        )}
      >
        {(v * 100).toFixed(1)}%
      </text>
    </g>
  )
}

const line = { fill: "none", stroke: "currentColor", strokeWidth: 1.9, strokeLinecap: "round", strokeLinejoin: "round" } as const

function WheelIcon() {
  return (
    <>
      <circle cx="9.5" cy="4.2" r="1.8" fill="currentColor" />
      <path d="M9.5 7.5v5.6h5.4l2.4 5.2M9.5 10.2h4.6" {...line} />
      <path d="M7.2 11.4a5.3 5.3 0 1 0 7.5 6.6" {...line} className="stroke-accent-coral" />
    </>
  )
}

function HeartIcon() {
  return (
    <>
      <path
        d="M12 10.2c-1.1-2.1-4.4-1.8-4.4.8 0 1.9 2.1 3.3 4.4 5.1 2.3-1.8 4.4-3.2 4.4-5.1 0-2.6-3.3-2.9-4.4-.8z"
        className="fill-accent-coral"
      />
      <path
        d="M3.6 8.6 5.4 15.4c.5 1.9 2.2 3.4 4.2 4l1.6.6M20.4 8.6l-1.8 6.8c-.5 1.9-2.2 3.4-4.2 4l-1.6.6M5.6 15.8 8.2 13.9M18.4 15.8l-2.6-1.9"
        {...line}
      />
    </>
  )
}

function ElderIcon() {
  return (
    <>
      <circle cx="10" cy="4" r="1.9" fill="currentColor" />
      <path d="M10 7.2q2.3.6 2.6 3.6M10 7.2l-1.3 6.3-2.2 6.6M8.7 13.5l2.8 6.6M10.6 9.6l4.2 2.1" {...line} />
      <path d="M15 20.2v-8.4q0-1.8 1.7-1.8" {...line} className="stroke-accent-coral" />
    </>
  )
}

function CrossIcon() {
  return (
    <path
      d="M9.2 4h5.6v5.2H20v5.6h-5.2V20H9.2v-5.2H4V9.2h5.2z"
      stroke="currentColor"
      strokeWidth="1.2"
      strokeLinejoin="round"
      className="fill-accent-coral"
    />
  )
}

function BedIcon() {
  return (
    <>
      <circle cx="6.6" cy="11" r="1.9" fill="currentColor" />
      <path d="M9.5 11.4h8.4a3 3 0 0 1 3 3V15H9.5z" className="fill-accent-coral/50" />
      <path d="M3 19V6.5M3 15h18v4M9.5 15v-3.6h8.4a3 3 0 0 1 3 3V15" {...line} />
    </>
  )
}
