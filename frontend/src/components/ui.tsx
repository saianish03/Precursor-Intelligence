import { createContext, useEffect, useEffectEvent, useRef, useState, type CSSProperties, type ReactNode } from "react"
import { flushSync } from "react-dom"
import { useRecord } from "@/components/evidence"
import { cn, decileLabel, fmtPct, isHarm } from "@/lib/format"

const APP = "Precursor Intelligence"

/** The browser tab names the page ("Facilities · Precursor Intelligence"), so tabs and history can be told apart. */
export function useDocumentTitle(title: string | undefined) {
  useEffect(() => {
    document.title = title ? `${title} · ${APP}` : APP
  }, [title])
}

/**
 * True while the page prints (the print button or Ctrl+P): lists then draw every row, so the paper holds the whole case.
 * flushSync because the browser lays the page out for print straight after "beforeprint".
 */
export function usePrinting() {
  const [printing, setPrinting] = useState(false)
  useEffect(() => {
    const on = () => flushSync(() => setPrinting(true))
    const off = () => setPrinting(false)
    window.addEventListener("beforeprint", on)
    window.addEventListener("afterprint", off)
    return () => {
      window.removeEventListener("beforeprint", on)
      window.removeEventListener("afterprint", off)
    }
  }, [])
  return printing
}

/** Set while printing: a list that shows its first rows draws them all. */
export const ExpandAll = createContext(false)

/** `tab` names the browser tab when the heading itself isn't a good name for it (a month, say). */
export function PageTitle({ title, tab, children }: { title: ReactNode; tab?: string; children?: ReactNode }) {
  useDocumentTitle(tab ?? (typeof title === "string" ? title : undefined))
  return (
    <header className="mb-6 max-w-4xl">
      <h1 className="text-3xl font-bold tracking-[-0.02em]">{title}</h1>
      {children && <p className="mt-1.5 text-muted">{children}</p>}
    </header>
  )
}

export function Section({
  title,
  note,
  id,
  record,
  children,
  className,
}: {
  title: string
  note?: ReactNode
  id?: string
  /** The evidence record this section shows, so an answer's chip can mark it: its heading carries the mark. */
  record?: { id: string; summary: string }
  children: ReactNode
  className?: string
}) {
  const heading = (
    <>
      {title}
      {note && (
        <>
          {" "}
          <span className="mt-0.5 block text-sm font-normal text-muted">{note}</span>
        </>
      )}
    </>
  )
  const style = "mb-3 border-b border-rule-soft pb-2.5 text-base font-bold tracking-[-0.01em]"
  return (
    <section id={id} aria-label={title} className={cn(card, "animate-rise p-5", className)}>
      {record ? (
        <RecordHeading record={record} className={style}>
          {heading}
        </RecordHeading>
      ) : (
        <h2 className={style}>{heading}</h2>
      )}
      {children}
    </section>
  )
}

function RecordHeading({
  record,
  className,
  children,
}: {
  record: { id: string; summary: string }
  className: string
  children: ReactNode
}) {
  const props = useRecord(record.id, record.summary)
  return (
    <h2 {...props} className={cn(className, props.className)}>
      {children}
    </h2>
  )
}

/** A fixed decile scale, the same on every screen: risk red for the riskiest tenth, fading to paper. */
export const decileColor = (d: number) =>
  `color-mix(in oklch, var(--color-risk) ${Math.max(8, (11 - d) * 10)}%, var(--color-paper))`

export function DecileMeter({ decile, showLabel = true }: { decile: number; showLabel?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2" title={decileLabel(decile)}>
      {/* least risky tenth on the left, riskiest on the right: risk grows rightward, as every bar does */}
      <span aria-hidden className="inline-grid grid-cols-10 gap-px">
        {Array.from({ length: 10 }, (_, i) => (
          <span
            key={i}
            className="h-3 w-1.5 rounded-[1px]"
            style={{ background: i === 10 - decile ? decileColor(decile) : "var(--color-rule-soft)" }}
          />
        ))}
      </span>
      <span className={cn("whitespace-nowrap", showLabel ? "sr-only sm:not-sr-only" : "sr-only")}>{decileLabel(decile)}</span>
    </span>
  )
}

/** What a CMS severity letter means, as the scope and severity grid's rows name it. */
export const severityLevel = (letter: string) =>
  letter >= "J"
    ? "immediate jeopardy"
    : letter >= "G"
      ? "actual harm"
      : letter >= "D"
        ? "no actual harm, more than minimal"
        : "potential for minimal harm"

/** A severity letter; a screen reader also hears what it means ("G, actual harm"). */
export function Severity({ letter }: { letter: string }) {
  const harm = isHarm(letter)
  return (
    <>
      <span
        title={harm ? "Harm or immediate jeopardy (G to L)" : "No actual harm (A to F)"}
        className={cn(
          "inline-block min-w-6 rounded-sm px-1 text-center font-bold",
          // D to F in the chart's amber with night type (5.3:1, 8.1:1 dark), so the table reads like the chart's key
          harm ? "bg-risk text-on-accent" : letter >= "D" ? "bg-sev-mid text-night" : "bg-sev-low text-ink",
        )}
      >
        {letter}
      </span>
      <span className="sr-only">, {severityLevel(letter)}</span>
    </>
  )
}

/** A horizontal bar on a fixed 0 to max scale, with its value as text so the bar is never the only signal. */
export function Bar({ value, max, color = "var(--color-risk)" }: { value: number; max: number; color?: string }) {
  return (
    <span aria-hidden className="block h-2 overflow-hidden rounded-full bg-rule-soft">
      {/* grows in from 0 the first time it's drawn (@starting-style), at once under reduced motion */}
      <span
        className="block h-full origin-left rounded-full transition-transform duration-900 ease-out starting:scale-x-0 motion-reduce:transition-none"
        style={{ width: `${Math.min(100, (Math.abs(value) / max) * 100)}%`, background: color }} />
    </span>
  )
}

export const th = "border-b border-rule bg-ground px-2 py-2 text-left text-sm font-semibold text-muted"
export const td = "border-b border-rule-soft px-2 py-2 align-top"

/** A white card (DESIGN.md, Panels); on hover its border turns into the teal, coral and amber line. */
const card =
  "min-w-0 scroll-mt-20 rounded-panel border border-rule-soft bg-paper shadow-panel transition-[border-color,box-shadow] duration-200 hover:border-transparent hover:[background:linear-gradient(var(--color-paper),var(--color-paper))_padding-box,linear-gradient(120deg,var(--color-accent-teal),var(--color-accent-coral),var(--color-accent-amber))_border-box]"

/**
 * A panel of the page. `i` is its place on the page: it rises in 60ms after the one before it. The delay applies only
 * when motion is allowed: reduced motion shortens the animation but not its delay, and the rise's backwards fill would
 * hold the panel invisible for all of it.
 */
export function Panel({
  title,
  sub,
  actions,
  children,
  className,
  id,
  i,
}: {
  title?: string
  sub?: string
  actions?: ReactNode
  children: ReactNode
  className?: string
  id?: string
  i?: number
}) {
  return (
    <section
      id={id}
      aria-label={title}
      className={cn(card, "animate-rise motion-safe:[animation-delay:var(--rise-delay)]", className)}
      style={i ? ({ "--rise-delay": `${i * 60}ms` } as CSSProperties) : undefined}
    >
      {title && (
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-rule-soft px-5 pt-4 pb-3">
          <div className="min-w-0">
            <h2 className="text-base font-bold tracking-[-0.01em]">{title}</h2>
            {sub && <p className="mt-0.5 text-sm text-muted">{sub}</p>}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className="px-5 py-4">{children}</div>
    </section>
  )
}

/**
 * The page's title block: the level-1 heading, a line under it, and the page's actions on the right. `tab` names the
 * browser tab when the heading isn't a good name for it (a month, say).
 */
export function PageHead({ title, sub, actions, tab }: { title: string; sub?: ReactNode; actions?: ReactNode; tab?: string }) {
  useDocumentTitle(tab ?? title)
  return (
    <header className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0 max-w-4xl">
        <h1 className="text-3xl font-bold tracking-[-0.02em]">{title}</h1>
        {sub && <div className="mt-1.5 text-muted">{sub}</div>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </header>
  )
}

const animates = () =>
  typeof IntersectionObserver !== "undefined" && !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches

/**
 * A number that counts up from 0 over 1 s the first time it is seen. A screen reader gets only the final value; under
 * reduced motion (or without IntersectionObserver) the final value shows at once.
 */
export function CountUp({ value, format }: { value: number; format: (n: number) => string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const show = useEffectEvent((n: number) => format(n))
  useEffect(() => {
    const el = ref.current
    if (!el || !animates()) return
    let frame = 0
    const seen = new IntersectionObserver(([entry]) => {
      if (!entry?.isIntersecting) return
      seen.disconnect()
      const start = performance.now()
      const tick = (now: number) => {
        const k = Math.min(1, (now - start) / 1000)
        el.textContent = show(value * (1 - (1 - k) ** 3))
        if (k < 1) frame = requestAnimationFrame(tick)
      }
      frame = requestAnimationFrame(tick)
    })
    el.textContent = show(0)
    seen.observe(el)
    return () => {
      seen.disconnect()
      cancelAnimationFrame(frame)
      el.textContent = show(value)
    }
  }, [value])
  return (
    <>
      <span ref={ref} aria-hidden>
        {format(value)}
      </span>
      <span className="sr-only">{format(value)}</span>
    </>
  )
}

const KPI_LINE = {
  teal: "from-accent-teal-2 to-accent-teal",
  coral: "from-accent-red to-accent-coral",
  amber: "from-attn to-accent-amber",
  rose: "from-accent-red to-accent-rose",
}

/** A headline figure (Overview, Your watchlist): a coloured line on top, the figure counting up, a line under it. */
export function Kpi({
  label,
  value,
  format,
  sub,
  note,
  tone,
}: {
  label: string
  value: number
  format: (n: number) => string
  sub: string
  note?: ReactNode
  tone: keyof typeof KPI_LINE
}) {
  return (
    <div className={cn(card, "relative animate-rise overflow-hidden p-5 motion-safe:nth-2:[animation-delay:60ms] motion-safe:nth-3:[animation-delay:120ms] motion-safe:nth-4:[animation-delay:180ms]")}>
      <span aria-hidden className={cn("absolute inset-x-0 top-0 h-[3px] bg-linear-90", KPI_LINE[tone])} />
      <p className="text-sm font-semibold text-muted">{label}</p>
      <p
        data-figure
        className={cn("mt-1 text-3xl font-bold tracking-[-0.02em]", (tone === "coral" || tone === "rose") && "text-risk")}
      >
        <CountUp value={value} format={format} />
      </p>
      <p className="mt-0.5 text-sm text-muted">{sub}</p>
      {note}
    </div>
  )
}

/** A value still loading, inline and the height of the text around it: placed where the value will be, so the line
 * wraps the same way before and after (no layout shift). */
export const Gap = ({ className }: { className?: string }) => (
  <span aria-hidden className={cn("inline-block h-[1em] w-16 animate-pulse rounded bg-rule-soft align-[-0.15em]", className)} />
)

/** A Kpi while its figures load: the same card and the same three lines, so the tile doesn't change height. Below
 * `sm` the tiles sit two to a row and their label and line wrap to two lines, so the placeholders take two. */
export function KpiSkeleton() {
  return (
    <div aria-hidden className={cn(card, "relative overflow-hidden p-5")}>
      <p className="text-sm font-semibold max-sm:min-h-[2lh]">
        <Gap className="w-full max-w-36" />
      </p>
      <p className="mt-1 text-3xl font-bold tracking-[-0.02em]">
        <Gap className="w-full max-w-28" />
      </p>
      <p className="mt-0.5 text-sm max-sm:min-h-[2lh]">
        <Gap className="w-full max-w-40" />
      </p>
    </div>
  )
}

// Filled pills and rank badges take night type: white on these accents is 2 to 3.3:1, night 4.4 to 9:1, in both themes.
const PILL = {
  risk: "bg-linear-135 from-accent-coral to-accent-red text-night",
  watch: "bg-accent-amber text-night",
  low: "bg-accent-green text-night",
  attn: "bg-attn-tint text-attn",
  neutral: "bg-sev-low text-muted",
}

export function Pill({ tone, children }: { tone: keyof typeof PILL; children: ReactNode }) {
  return (
    <span className={cn("inline-block rounded-full px-2.5 py-0.5 text-sm font-semibold whitespace-nowrap", PILL[tone])}>
      {children}
    </span>
  )
}

export function RankBadge({ rank }: { rank: number }) {
  return (
    <span
      className={cn(
        "inline-grid h-6.5 min-w-6.5 place-items-center rounded-lg px-1 text-sm font-bold",
        rank <= 2 ? "bg-linear-135 from-accent-coral to-accent-red text-night" : rank === 3 ? "bg-accent-amber text-night" : "bg-sev-low text-muted",
      )}
    >
      {rank}
    </span>
  )
}

/** The thin bar under a probability, filled to it on a fixed 0 to 100% scale. */
export function RiskMeter({ p }: { p: number }) {
  return (
    <span aria-hidden className="mt-1.5 block h-1 w-16 overflow-hidden rounded-full bg-rule-soft">
      <span
        data-fill
        className="block h-full rounded-full bg-linear-90 from-accent-amber via-accent-coral to-accent-red"
        style={{ width: `${Math.round(Math.min(1, p) * 100)}%` }}
      />
    </span>
  )
}

/** A probability in the orange-to-red text (attn to risk: both 5:1 or more, where the bright accents are not), then its meter. */
export function Probability({ p }: { p: number }) {
  return (
    <span className="inline-flex flex-col items-end">
      <span className="bg-linear-120 from-attn to-risk bg-clip-text font-bold text-transparent">{fmtPct(p)}</span>
      <RiskMeter p={p} />
    </span>
  )
}

const BUTTON = {
  primary: "rounded border border-transparent bg-accent-teal-2 px-3.5 py-2 text-on-accent hover:brightness-110",
  line: "rounded border border-rule bg-paper px-3.5 py-2 text-ink hover:border-accent-teal hover:text-link",
  text: "text-link hover:underline",
}

/** Class names for a button, or a link that looks like one: one primary per form at most. */
export const button = (variant: keyof typeof BUTTON) =>
  cn(
    "inline-flex items-center justify-center gap-1.5 font-semibold whitespace-nowrap transition-[filter,border-color,color] disabled:cursor-default disabled:opacity-60",
    BUTTON[variant],
  )
