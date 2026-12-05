import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react"
import { useContext, useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react"
import { Link, useLocation } from "react-router"
import type { Schemas } from "@/api/client"
import { EvidenceChip, shortId, useEvidenceMark, useRecord } from "@/components/evidence"
import { ExpandAll, Severity, severityLevel, td, th } from "@/components/ui"
import { cn, fmtDate, fmtMoney, isHarm } from "@/lib/format"
import { tagSearch } from "@/features/regulations/links"

type Citation = Schemas["Citation"]

const MONTHS = 36 // the evidence window (configs/agents.yaml evidence.citation_months), fixed on every facility
const PAGE = 10

type SortKey = "survey_date" | "ftag" | "category" | "scope_severity" | "survey" | "correction_date"
type View = { key: SortKey; desc: boolean; harmOnly: boolean; page: number }
const FIRST_VIEW: View = { key: "survey_date", desc: true, harmOnly: false, page: 0 }

/** The table's rows: filtered, then sorted, ties newest first. */
function rowsOf(citations: Citation[], v: View) {
  const value = (c: Citation) =>
    v.key === "survey" ? surveyKind(c) : v.key === "category" ? category(c) : (c[v.key] ?? "")
  const dir = v.desc ? -1 : 1
  return citations
    .filter((c) => !v.harmOnly || isHarm(c.scope_severity))
    .sort((a, b) => {
      const x = value(a)
      const y = value(b)
      return x < y ? -dir : x > y ? dir : b.survey_date.localeCompare(a.survey_date)
    })
}

/** The view that shows the citation `id`: its page, with "Only G to L" off if it hides it. */
function showing(citations: Citation[], v: View, id: string): View {
  const c = citations.find((x) => x.evidence_id === id)
  if (!c) return v
  const next = { ...v, harmOnly: v.harmOnly && isHarm(c.scope_severity) }
  return { ...next, page: Math.floor(rowsOf(citations, next).indexOf(c) / PAGE) }
}

/**
 * A facility's citations on its page: the chart, the scope and severity grid, then the table. A mark of one of these
 * citations, from the chart or from a chip anywhere on the page, moves the table to the page that holds it.
 */
export function Citations({ citations, scoreMonth }: { citations: Citation[]; scoreMonth: string }) {
  const { marked } = useEvidenceMark()
  const { key } = useLocation()
  const [view, setView] = useState(() => (marked ? showing(citations, FIRST_VIEW, marked) : FIRST_VIEW))
  // Every mark navigates (#mark=<id>), also one made again after the reader paged away, so a new location is a new mark.
  const signal = `${key} ${marked}`
  const [seen, setSeen] = useState(signal)
  if (signal !== seen) {
    setSeen(signal)
    if (marked) setView(showing(citations, view, marked))
  }
  // the marked citation's survey: its dot is selected and its rows are tinted
  const markedDate = citations.find((c) => c.evidence_id === marked)?.survey_date ?? null
  return (
    <>
      {citations.length > 0 && <CitationChart citations={citations} scoreMonth={scoreMonth} selected={markedDate} />}
      <SeverityGrid citations={citations} />
      <CitationTable citations={citations} view={view} onView={setView} markedDate={markedDate} />
    </>
  )
}

const monthIndex = (iso: string) => Number(iso.slice(0, 4)) * 12 + Number(iso.slice(5, 7)) - 1

const sevFill = (s: string) => (s >= "J" ? "fill-sev-ij" : s >= "G" ? "fill-sev-harm" : s >= "D" ? "fill-sev-mid" : "fill-sev-min")

/** The width of an element, followed as it resizes (`fallback` where there is no layout, as in tests). */
function useWidth(fallback: number) {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(fallback)
  useEffect(() => {
    const el = ref.current
    if (!el || typeof ResizeObserver === "undefined") return
    const ro = new ResizeObserver(([e]) => e && setWidth(Math.round(e.contentRect.width)))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, width] as const
}

/** The counts to write in the dots, largest first: one that would overlap a count already placed is left out (the
 * dot's tooltip and label still give it). */
function counts(surveys: { date: string; cs: Citation[]; y: number }[], x: (iso: string) => number) {
  const placed: { date: string; n: number; x: number; y: number; w: number }[] = []
  for (const s of [...surveys].filter((v) => v.cs.length > 1).sort((a, b) => b.cs.length - a.cs.length)) {
    const c = { date: s.date, n: s.cs.length, x: x(s.date), y: s.y, w: 6.5 * String(s.cs.length).length + 4 }
    if (!placed.some((p) => p.y === c.y && Math.abs(p.x - c.x) < (p.w + c.w) / 2)) placed.push(c)
  }
  return placed
}

// the chart's frame, in pixels: the row labels' gutter, the right margin, the two bands' centres, the height
const L = 62
const R = 18
const Y_HARM = 52
const Y_LOW = 112
const H = 168

/**
 * Surveys on one fixed 36-month axis ending at the score month, so two facilities read side by side: one dot per survey
 * date, in the G to L band when its worst citation is G or worse, sized by its count and coloured by that worst
 * severity. The chart is one tab stop: the arrow keys, Home and End move between dots, oldest on the left; Enter,
 * Space or a click marks the date's worst citation.
 */
export function CitationChart({ citations, scoreMonth, selected }: { citations: Citation[]; scoreMonth: string; selected: string | null }) {
  const { mark } = useEvidenceMark()
  const [box, width] = useWidth(760)
  const dots = useRef<(HTMLButtonElement | null)[]>([])
  const [tip, setTip] = useState<number | null>(null)
  const end = monthIndex(scoreMonth) // the cutoff: the first day of the score month
  const start = end - MONTHS
  const x = (iso: string) => L + ((monthIndex(iso) + (Number(iso.slice(8, 10)) - 1) / 31 - start) / MONTHS) * (width - L - R)
  const surveys = useMemo(() => {
    const byDate = new Map<string, Citation[]>()
    for (const c of citations) byDate.set(c.survey_date, [...(byDate.get(c.survey_date) ?? []), c])
    return [...byDate.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([date, cs]) => {
        const worst = cs.reduce((w, c) => (c.scope_severity > w.scope_severity ? c : w))
        const tags = [...new Set(cs.map((c) => c.ftag))]
        return {
          date,
          cs,
          worst,
          r: Math.min(13, 5 + 2.2 * Math.sqrt(cs.length)),
          y: isHarm(worst.scope_severity) ? Y_HARM : Y_LOW,
          tags: tags.slice(0, 4).join(", ") + (tags.length > 4 ? ` and ${tags.length - 4} more` : ""),
        }
      })
  }, [citations])
  const months = Array.from({ length: MONTHS + 1 }, (_, m) => start + m)
  // the tab stop starts on the latest survey (and stays on the list if another facility's citations replace these)
  const [active, setActive] = useState(surveys.length - 1)
  const tabStop = Math.min(active, surveys.length - 1)
  const move = (e: KeyboardEvent, i: number) => {
    const to = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: surveys.length - 1 }[e.key]
    if (to === undefined) return
    e.preventDefault()
    const n = Math.max(0, Math.min(surveys.length - 1, to))
    setActive(n)
    dots.current[n]?.focus()
  }
  const shownTip = tip === null ? null : surveys[tip]

  return (
    <figure className="mb-5">
      <div ref={box} role="group" aria-label="Surveys with citations over 36 months; the arrow keys move between them" className="relative">
        <svg aria-hidden width={width} height={H} className="block">
          <rect x={L} y={26} width={width - L - R} height={52} rx={6} className="fill-risk/5 stroke-risk/15" />
          <rect x={L} y={86} width={width - L - R} height={52} rx={6} className="fill-sev-min/5 stroke-sev-min/15" />
          <g className="fill-muted text-[11px] font-semibold">
            <text x={L - 10} y={Y_HARM + 4} textAnchor="end">
              G to L
            </text>
            <text x={L - 10} y={Y_LOW + 4} textAnchor="end">
              Below G
            </text>
          </g>
          <g>
            {months.map((m) => {
              const mx = L + ((m - start) / MONTHS) * (width - L - R)
              const jan = m % 12 === 0
              return (
                <g key={m}>
                  <line x1={mx} x2={mx} y1={26} y2={138} className={jan ? "stroke-rule" : "stroke-rule-soft"} strokeDasharray={jan ? "3 3" : undefined} />
                  {jan && (
                    <text x={mx} y={156} textAnchor="middle" className="fill-muted text-[11.5px] font-semibold">
                      {m / 12}
                    </text>
                  )}
                </g>
              )
            })}
          </g>
          {surveys.map((s, i) => {
            const sev = s.worst.scope_severity
            const cx = x(s.date)
            const on = tip === i
            return (
              <g key={s.date}>
                {/* the halo: on hover and focus, and stronger while the date is selected */}
                <circle cx={cx} cy={s.y} r={s.r + 6} className={cn(sevFill(sev), "transition-opacity", selected === s.date ? "opacity-30" : on ? "opacity-20" : "opacity-0")} />
                {/* immediate jeopardy has a second ring, so it doesn't rest on its colour alone */}
                {sev >= "J" && <circle cx={cx} cy={s.y} r={s.r + 3} fill="none" strokeWidth={1.5} className="stroke-sev-ij" />}
                <circle
                  cx={cx}
                  cy={s.y}
                  r={s.r}
                  strokeWidth={1.5}
                  className={cn(sevFill(sev), "origin-center stroke-paper transition-transform [transform-box:fill-box]", on && "scale-[1.18]")}
                />
              </g>
            )
          })}
          {/* the counts after every dot, so a later dot never covers one; a night halo keeps the white readable on any colour */}
          <g className="fill-on-navy stroke-night text-[10px] font-bold [paint-order:stroke]">
            {counts(surveys, x).map((c) => (
              <text key={c.date} x={c.x} y={c.y + 3.5} textAnchor="middle" strokeWidth={2.5}>
                {c.n}
              </text>
            ))}
          </g>
        </svg>
        {/* the dots' controls: round buttons over the drawing, at least 24px (WCAG 2.5.8) */}
        {surveys.map((s, i) => {
          const n = s.cs.length
          const sev = s.worst.scope_severity
          const size = Math.max(24, 2 * s.r + 8)
          return (
            <button
              key={s.date}
              ref={(el) => {
                dots.current[i] = el
              }}
              type="button"
              tabIndex={i === tabStop ? 0 : -1}
              aria-label={`${fmtDate(s.date)}: ${n} citation${n > 1 ? "s" : ""}, worst severity ${sev}, ${severityLevel(sev)}`}
              onFocus={() => {
                setActive(i)
                setTip(i)
              }}
              onBlur={() => setTip(null)}
              onPointerEnter={() => setTip(i)}
              onPointerLeave={() => setTip(null)}
              onClick={(e) => {
                e.currentTarget.focus() // Safari doesn't focus a clicked button; the mark returns focus here when cleared
                mark(s.worst.evidence_id)
              }}
              onKeyDown={(e) => move(e, i)}
              className="absolute -translate-1/2 rounded-full"
              style={{ left: x(s.date), top: s.y, width: size, height: size }}
            />
          )
        })}
        {shownTip && (
          <div
            aria-hidden
            className={cn(
              "pointer-events-none absolute z-10 grid -translate-y-full gap-0.5 rounded-lg bg-night px-3 py-2 text-sm whitespace-nowrap text-on-navy shadow-overlay ring-1 ring-on-navy/15",
              x(shownTip.date) < 130 ? "" : x(shownTip.date) > width - 130 ? "-translate-x-full" : "-translate-x-1/2",
            )}
            style={{ left: x(shownTip.date), top: shownTip.y - shownTip.r - 8 }}
          >
            <b>{fmtDate(shownTip.date)}</b>
            <span>
              {shownTip.cs.length} citation{shownTip.cs.length > 1 ? "s" : ""}, worst {shownTip.worst.scope_severity}
            </span>
            <span className="font-mono text-xs text-rail-text">{shownTip.tags}</span>
          </div>
        )}
      </div>
      <figcaption className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-sm text-muted">
        {[
          ["bg-sev-ij ring-1 ring-sev-ij ring-offset-1 ring-offset-paper", "Immediate jeopardy (J to L)"],
          ["bg-sev-harm", "Actual harm (G to I)"],
          ["bg-sev-mid", "D to F"],
          ["bg-sev-min", "A to C"],
        ].map(([swatch, text]) => (
          <span key={text} className="text-ink">
            <span aria-hidden className={cn("mr-1.5 inline-block size-2.5 rounded-full align-baseline", swatch)} />
            {text}
          </span>
        ))}
        <span>Dot size = citations that day. Select a dot to find them in the table; arrow keys move between dots.</span>
      </figcaption>
    </figure>
  )
}

const GRID = [
  { level: "Immediate jeopardy", letters: ["J", "K", "L"] },
  { level: "Actual harm", letters: ["G", "H", "I"] },
  { level: "No actual harm, more than minimal", letters: ["D", "E", "F"] },
  { level: "Potential for minimal harm", letters: ["A", "B", "C"] },
]

/** The CMS scope and severity grid with the facility's 36-month counts in each cell. */
export function SeverityGrid({ citations }: { citations: Citation[] }) {
  const count = (l: string) => citations.filter((c) => c.scope_severity === l).length
  const head = "pr-2 text-left text-xs font-semibold text-muted"
  return (
    <table className="mb-4 border-separate border-spacing-1 text-sm">
      <caption className="pb-1 text-left font-semibold">Citations by scope and severity</caption>
      <thead>
        <tr>
          <td />
          {["Isolated", "Pattern", "Widespread"].map((s) => (
            <th key={s} scope="col" className={head}>
              {s}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {GRID.map((row) => (
          <tr key={row.level}>
            <th scope="row" className={head}>
              {row.level}
            </th>
            {row.letters.map((l) => {
              const n = count(l)
              return (
                <td
                  key={l}
                  className={cn(
                    "min-w-14 rounded-sm border px-2 py-1.5 text-center",
                    isHarm(l) ? "border-risk/30 bg-risk-tint text-risk" : "border-rule bg-paper",
                    n === 0 && "text-muted",
                  )}
                >
                  <b>{l}</b> {n}
                </td>
              )
            })}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

const COLUMNS: { key: SortKey; label: string; hide?: string }[] = [
  { key: "survey_date", label: "Survey date" },
  { key: "ftag", label: "F-tag" },
  { key: "category", label: "Category", hide: "hidden md:table-cell" },
  { key: "scope_severity", label: "Severity" },
  { key: "survey", label: "Survey", hide: "hidden lg:table-cell" },
  { key: "correction_date", label: "Corrected", hide: "hidden @[40rem]:table-cell" }, // when the table's own box has room
]
// the first click on these sorts newest or most severe first; on the others, A to Z
const DESC_FIRST = new Set<SortKey>(["survey_date", "scope_severity", "correction_date"])

/** The pages a pager lists: the first, the last, the current one and its neighbours; null where pages are skipped. */
function pageList(page: number, pages: number) {
  const out: (number | null)[] = []
  for (let n = 0; n < pages; n++) {
    if (n !== 0 && n !== pages - 1 && Math.abs(n - page) > 1) continue
    const last = out.at(-1)
    if (last != null && n - last > 1) out.push(null)
    out.push(n)
  }
  return out
}

const pg =
  "h-8 min-w-8 rounded border border-rule bg-paper px-2 text-sm text-ink enabled:hover:border-accent-teal-2 enabled:hover:text-accent-teal-2 disabled:opacity-40"

export function CitationTable({
  citations,
  view,
  onView,
  markedDate,
}: {
  citations: Citation[]
  view: View
  onView: (v: View) => void
  markedDate: string | null
}) {
  const expand = useContext(ExpandAll) // printing: every row, no pager
  const rows = useMemo(() => rowsOf(citations, view), [citations, view])
  const pages = Math.max(1, Math.ceil(rows.length / PAGE))
  const page = Math.min(view.page, pages - 1)
  const from = expand ? 0 : page * PAGE
  const shown = expand ? rows : rows.slice(from, from + PAGE)
  const go = (n: number) => onView({ ...view, page: n })
  const sortBy = (key: SortKey) => onView({ ...view, key, desc: key === view.key ? !view.desc : DESC_FIRST.has(key), page: 0 })
  return (
    <>
      <label className="mb-2.5 inline-flex items-center gap-2 text-sm print:hidden">
        <input type="checkbox" checked={view.harmOnly} onChange={(e) => onView({ ...view, harmOnly: e.target.checked, page: 0 })} />
        Only G to L citations
      </label>
      {rows.length === 0 ? (
        <p className="py-3 text-muted">No {view.harmOnly ? "G to L " : ""}citations in the last 36 months.</p>
      ) : (
        <>
          <div className="@container overflow-x-auto">
            <table className="w-full border-collapse text-sm">
              <caption className="sr-only">Citations in the last 36 months</caption>
              <thead>
                <tr>
                  {COLUMNS.map((col) => {
                    const on = col.key === view.key
                    const Icon = on ? (view.desc ? ArrowDown : ArrowUp) : ArrowUpDown
                    return (
                      <th key={col.key} aria-sort={on ? (view.desc ? "descending" : "ascending") : undefined} className={cn(th, col.hide)}>
                        <button type="button" onClick={() => sortBy(col.key)} className="inline-flex items-center gap-1 text-left font-semibold hover:text-ink md:whitespace-nowrap">
                          {col.label}
                          <Icon aria-hidden className={cn("size-3.5", !on && "opacity-40")} />
                        </button>
                      </th>
                    )
                  })}
                </tr>
              </thead>
              <tbody>
                {shown.map((c) => (
                  <CitationRow key={c.evidence_id} c={c} sameSurvey={c.survey_date === markedDate} />
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2.5 pt-3 text-sm">
            <span className="text-muted">
              Showing {from + 1} to {from + shown.length} of {rows.length}
              {view.harmOnly ? " G to L" : ""} citations
            </span>
            {pages > 1 && (
              <nav aria-label="Citation pages" className="flex flex-wrap items-center gap-1 print:hidden">
                <button type="button" disabled={page === 0} onClick={() => go(page - 1)} className={pg}>
                  <span aria-hidden>‹</span> Previous
                </button>
                {pageList(page, pages).map((n, i) =>
                  n === null ? (
                    <span key={`gap-${i}`} aria-hidden className="px-0.5 text-muted">
                      …
                    </span>
                  ) : (
                    <button
                      key={n}
                      type="button"
                      aria-label={`Page ${n + 1}`}
                      aria-current={n === page ? "page" : undefined}
                      onClick={() => go(n)}
                      className={cn(pg, n === page && "border-ink bg-ink text-paper enabled:hover:border-ink enabled:hover:text-paper")}
                    >
                      {n + 1}
                    </button>
                  ),
                )}
                <button type="button" disabled={page === pages - 1} onClick={() => go(page + 1)} className={pg}>
                  Next <span aria-hidden>›</span>
                </button>
              </nav>
            )}
          </div>
        </>
      )}
    </>
  )
}

const surveyKind = (c: Citation) =>
  [c.is_standard && "Standard", c.is_complaint && "Complaint"].filter(Boolean).join(" and ") || "Other"
const category = (c: Citation) => c.deficiency_category.replace(/ Deficiencies$/, "")

/** One line per record, for a chip's preview: the record in the reader's words. */
export const citationSummary = (c: Citation) =>
  `${fmtDate(c.survey_date)}, ${c.ftag} ${category(c)}, severity ${c.scope_severity}, ${surveyKind(c).toLowerCase()} survey`

const penaltyAmount = (p: Schemas["Penalty"]) =>
  p.fine_amount !== null
    ? fmtMoney(p.fine_amount)
    : p.payment_denial_length_days !== null
      ? `${p.payment_denial_length_days} days from ${fmtDate(p.payment_denial_start_date)}`
      : "Not reported"
export const penaltySummary = (p: Schemas["Penalty"]) => `${fmtDate(p.penalty_date)}, ${p.penalty_type.toLowerCase()}: ${penaltyAmount(p)}`

function CitationRow({ c, sameSurvey }: { c: Citation; sameSurvey: boolean }) {
  const rec = useRecord(c.evidence_id, citationSummary(c))
  return (
    // the mark's own colour, last in the list, wins over the survey's tint
    <tr {...rec} className={cn(sameSurvey && "bg-accent-teal-2/6", rec.className)}>
      <td className={`${td} md:whitespace-nowrap`}>{fmtDate(c.survey_date)}</td>
      <td className={td}>
        <Link to={tagSearch(c.ftag)} className="font-mono text-link hover:underline">
          {c.ftag}
          <span className="sr-only">: what the requirements say</span>
        </Link>
        <span className="block md:hidden">
          <EvidenceChip id={c.evidence_id} label={shortId(c.evidence_id)} preview={false} />
        </span>
      </td>
      <td className={`${td} hidden md:table-cell`}>
        {category(c)}
        <span className="block">
          <EvidenceChip id={c.evidence_id} label={shortId(c.evidence_id)} preview={false} />
        </span>
      </td>
      <td className={td}>
        <Severity letter={c.scope_severity} />
      </td>
      <td className={`${td} hidden lg:table-cell`}>{surveyKind(c)}</td>
      <td className={`${td} hidden whitespace-nowrap @[40rem]:table-cell`}>{fmtDate(c.correction_date)}</td>
    </tr>
  )
}

export function PenaltyTable({ penalties }: { penalties: Schemas["Penalty"][] }) {
  if (penalties.length === 0) return <p className="py-2 text-muted">No fines or payment denials in the last 36 months.</p>
  return (
    <div className="@container overflow-x-auto">
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">Penalties in the last 36 months, newest first</caption>
        <thead>
          <tr>
            <th className={th}>Date</th>
            <th className={th}>Type</th>
            <th className={`${th} text-right`}>Amount or length</th>
            {/* the full record ID, when the table's own box has room for it */}
            <th className={`${th} hidden @[40rem]:table-cell`}>Record</th>
          </tr>
        </thead>
        <tbody>
          {penalties.map((p) => (
            <PenaltyRow key={p.evidence_id} p={p} />
          ))}
        </tbody>
      </table>
    </div>
  )
}

function PenaltyRow({ p }: { p: Schemas["Penalty"] }) {
  const rec = useRecord(p.evidence_id, penaltySummary(p))
  return (
    <tr {...rec}>
      <td className={`${td} md:whitespace-nowrap`}>{fmtDate(p.penalty_date)}</td>
      <td className={td}>
        {p.penalty_type}
        {/* a payment denial's ID is too long for a phone's row; the row is still marked from the page's other chips */}
        <span className="block max-sm:hidden @[40rem]:hidden">
          <EvidenceChip id={p.evidence_id} label={shortId(p.evidence_id)} preview={false} />
        </span>
      </td>
      <td className={`${td} text-right`}>{penaltyAmount(p)}</td>
      <td className={`${td} hidden @[40rem]:table-cell`}>
        <EvidenceChip id={p.evidence_id} preview={false} />
      </td>
    </tr>
  )
}
