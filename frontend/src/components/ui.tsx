import { createContext, useEffect, useState, type ReactNode } from "react"
import { flushSync } from "react-dom"
import { useRecord } from "@/components/evidence"
import { cn, decileLabel, isHarm } from "@/lib/format"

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
      <h1 className="text-xl font-bold tracking-[-0.01em]">{title}</h1>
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
          <span className="ml-1 font-normal text-muted">{note}</span>
        </>
      )}
    </>
  )
  const style = "mb-2.5 border-b border-ink pb-1.5 text-base font-bold"
  return (
    <section id={id} aria-label={title} className={cn("min-w-0 scroll-mt-6", className)}>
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

/** A fixed decile scale, the same on every screen: oxblood for the riskiest tenth, fading to paper. */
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
            className="h-3 w-1.5"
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
          harm ? "bg-risk text-paper" : "bg-sev-low text-ink",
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
    <span aria-hidden className="block h-2 bg-rule-soft">
      <span className="block h-full" style={{ width: `${Math.min(100, (Math.abs(value) / max) * 100)}%`, background: color }} />
    </span>
  )
}

export const th = "border-b border-ink px-2 py-1.5 text-left text-sm font-semibold text-muted"
export const td = "border-b border-rule-soft px-2 py-1.5 align-top"
