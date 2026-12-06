import { Download } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { Link } from "react-router"
import type { Schemas } from "@/api/client"
import { useFacilities, useOverview, useStatus } from "@/api/queries"
import { Empty, ErrorPanel, TableSkeleton } from "@/components/states"
import { button, decileColor, Kpi, PageHead, Panel } from "@/components/ui"
import { download, facilityCsv } from "@/lib/csv"
import { chanceInWords, cn, decileLabel, displayName, fmtInt, fmtPct, titleCase } from "@/lib/format"
import { useWatchlist, WATCHLIST_MAX } from "@/lib/watchlist"
import { BookBrief } from "../facilities/BookBrief"
import { FacilityTable, type FromList } from "../facilities/FacilityTable"

const TITLE = "Your watchlist"
const SUB =
  "The facilities you're tracking, with this month's scores. Star a facility anywhere in the app to add it. Saved to your account; kept 45 days after your last visit."

type Row = Schemas["FacilityRow"]

const chainOf = (r: Row) => (r.chain_name ? displayName(r.chain_name) : r.chain_id ? `Chain ${r.chain_id}` : "Independent")

export function WatchlistPage() {
  const watchlist = useWatchlist()
  if (watchlist.status === "error")
    return (
      <>
        <PageHead title={TITLE} sub={SUB} />
        <ErrorPanel error={watchlist.error} what="your watchlist" />
      </>
    )
  if (watchlist.status === "pending")
    return (
      <>
        <PageHead title={TITLE} sub={SUB} />
        <TableSkeleton rows={6} />
      </>
    )
  return watchlist.ccns.length ? <Watched ccns={watchlist.ccns} /> : <EmptyWatchlist />
}

function EmptyWatchlist() {
  const watchlist = useWatchlist()
  const riskiest = useOverview().data?.riskiest
  return (
    <>
      <PageHead title={TITLE} sub={SUB} />
      <Empty title="Your watchlist is empty">
        <p>Star facilities from their page or from the Facilities list, and they'll be summarised here.</p>
        <div className="mt-4 flex flex-wrap justify-center gap-2.5">
          <button
            type="button"
            disabled={!riskiest}
            onClick={() => riskiest && void watchlist.add(riskiest.slice(0, 5).map((r) => r.ccn))}
            className={button("primary")}
          >
            Add this month's 5 riskiest homes
          </button>
          <Link to="/facilities" className={button("line")}>
            Browse facilities
          </Link>
        </div>
      </Empty>
    </>
  )
}

function Watched({ ccns }: { ccns: string[] }) {
  const book = ccns.join(",")
  const page = useFacilities({ ccns: book, sort: "p_desc", limit: WATCHLIST_MAX })
  const base = useStatus().data?.base_rate
  // the list as it was when the brief was asked for: a star changed later doesn't ask again (a live run)
  const [briefFor, setBriefFor] = useState<string | null>(null)
  const brief = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (briefFor) brief.current?.scrollIntoView({ block: "start" })
  }, [briefFor])

  if (page.isPending)
    return (
      <>
        <PageHead title={TITLE} sub={SUB} />
        <TableSkeleton rows={Math.min(ccns.length, 10)} />
      </>
    )
  if (page.isError)
    return (
      <>
        <PageHead title={TITLE} sub={SUB} />
        <ErrorPanel error={page.error} onRetry={() => void page.refetch()} what="your watched facilities" />
      </>
    )

  const rows = page.data.items
  const asOf = page.data.data_as_of
  const missing = page.data.missing_ccns ?? []
  const actions = (
    <>
      <button
        type="button"
        onClick={() => download(`precursor-watchlist-${asOf.v}.csv`, facilityCsv(rows, asOf))}
        className={button("line")}
      >
        <Download aria-hidden className="size-4" /> Download CSV
      </button>
      <button type="button" onClick={() => setBriefFor(book)} className={button("primary")}>
        Write a book brief for these
      </button>
    </>
  )
  const notScored = missing.length > 0 && (
    <p className="mb-4 text-sm text-muted">Not scored this month: {missing.join(", ")}</p>
  )
  const worst = rows[0]
  if (!worst)
    return (
      <>
        <PageHead title={TITLE} sub={SUB} />
        {notScored}
        <Empty title="None of your watched facilities is scored this month" />
      </>
    )

  const sum = rows.reduce((a, r) => a + r.p, 0)
  const byTenth = Array.from({ length: 10 }, (_, i) => rows.filter((r) => r.risk_decile === i + 1).length)
  const byChain = new Map<string, Row[]>()
  for (const r of rows) byChain.set(r.chain_id ?? "", [...(byChain.get(r.chain_id ?? "") ?? []), r])
  const chains = [...byChain.entries()]
  const from: FromList = { back: "/watchlist", list: rows.map((r) => r.ccn) }

  return (
    <>
      <PageHead title={TITLE} sub={SUB} actions={actions} />
      {notScored}
      <div className="mb-5 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Kpi
          label="Facilities watched"
          value={rows.length}
          format={fmtInt}
          sub={`${rows.filter((r) => r.p >= 0.5).length} at 50% or more`}
          tone="teal"
        />
        <Kpi
          label="Average risk"
          value={sum / rows.length}
          format={(n) => fmtPct(n)}
          sub={base === undefined ? "the model's probability" : `vs ${fmtPct(base)} base rate`}
          tone="coral"
        />
        <Kpi
          label="In the riskiest tenth"
          value={byTenth[0] ?? 0}
          format={fmtInt}
          sub={`of ${fmtInt(rows.length)} watched`}
          tone="amber"
        />
        <Kpi
          label="Expected with a G to L citation"
          value={sum}
          format={(n) => n.toFixed(1)}
          sub="facilities, within 12 months"
          tone="rose"
        />
      </div>
      <div className="mb-5 grid gap-5 lg:grid-cols-2">
        <Panel title="Highest risk on your watchlist" i={4}>
          <Link to={`/facilities/${worst.ccn}`} state={from} className="text-lg font-semibold text-link hover:underline">
            {displayName(worst.name) || `CCN ${worst.ccn}`}
          </Link>
          <p className="text-muted">
            {titleCase(worst.city)}, {worst.state} · {chainOf(worst)}
          </p>
          <p className="mt-3 text-display font-bold text-risk">{fmtPct(worst.p)}</p>
          <p className="mt-2 text-muted">
            {decileLabel(worst.risk_decile)} · {chanceInWords(worst.p)} chance of a G to L citation within 12 months
          </p>
        </Panel>
        <Panel title="Where your watchlist sits" sub="facilities by tenth of the month, riskiest on the right" i={5}>
          <ol className="grid grid-cols-10 gap-1 text-center">
            {/* least risky tenth on the left, riskiest on the right, as the decile meter runs */}
            {byTenth
              .map((n, i) => [i + 1, n] as const)
              .reverse()
              .map(([d, n]) => (
                <li key={d} className="grid gap-1">
                  <span aria-hidden className="h-1.5 rounded-full" style={{ background: decileColor(d) }} />
                  <span aria-hidden className={cn("font-bold", !n && "text-muted")}>
                    {n}
                  </span>
                  <span aria-hidden className="text-sm text-muted">
                    {d}
                  </span>
                  <span className="sr-only">
                    {decileLabel(d)}: {n}
                  </span>
                </li>
              ))}
          </ol>
          <h3 className="mt-5 mb-2 text-sm font-bold">Chains on your watchlist</h3>
          <ul className="grid gap-1">
            {chains.map(([id, group]) => (
              <li key={id || "independent"}>
                {id ? (
                  <Link to={`/facilities?chain=${id}`} className="text-link hover:underline">
                    {chainOf(group[0]!)}
                  </Link>
                ) : (
                  <span className="text-muted">Independent</span>
                )}
                : {group.length} {group.length === 1 ? "facility" : "facilities"}
              </li>
            ))}
          </ul>
        </Panel>
      </div>
      <Panel title="Watched facilities" sub="highest probability first" i={6}>
        <FacilityTable rows={rows} caption="Watched facilities" star />
      </Panel>
      {briefFor && (
        <div ref={brief} className="mt-5 scroll-mt-20">
          <BookBrief key={briefFor} ccns={briefFor} autoStart />
        </div>
      )}
    </>
  )
}
