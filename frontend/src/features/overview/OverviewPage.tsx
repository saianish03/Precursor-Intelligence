import { useState } from "react"
import { Link } from "react-router"
import type { Schemas } from "@/api/client"
import { useFacilities, useOverview, useStatus } from "@/api/queries"
import { HoloMap } from "@/components/HoloMap"
import { ErrorPanel, Skeleton, TableSkeleton } from "@/components/states"
import { Bar, button, decileColor, Gap, Kpi, KpiSkeleton, PageHead, Panel, td, th } from "@/components/ui"
import { FacilityTable, type FromList } from "@/features/facilities/FacilityTable"
import { decileLabel, displayName, fmtDate, fmtInt, fmtMonth, fmtPct, titleCase } from "@/lib/format"
import { stateName } from "@/lib/states"
import { ExecutiveBrief } from "./ExecutiveBrief"

type StateRow = Schemas["Overview"]["states"][number] & { state: string }

const share = (s: StateRow) => s.n_top_decile / s.n
const homes = (s: StateRow) => `${fmtInt(s.n_top_decile)} of ${fmtInt(s.n)} homes in the riskiest tenth`

export function OverviewPage() {
  const overview = useOverview()
  const status = useStatus()
  const s = status.data
  const o = overview.data
  // a null state can't be named or mapped; it stays out of everything here
  const states = (o?.states ?? []).filter((r): r is StateRow => r.state !== null)
  const top = [...states].sort((a, b) => b.n_top_decile - a.n_top_decile)
  return (
    <>
      <PageHead
        title={o ? fmtMonth(o.data_as_of.score_month) : "This month"}
        tab="Portfolio overview"
        sub={
          s ? (
            `${fmtInt(s.n_facilities)} facilities scored by model v${s.model_version}. Each probability is the model's estimate of a G to L citation in the next 12 months; on the held-out test month, ${fmtPct(s.base_rate)} of facilities had one.`
          ) : status.isPending ? (
            // the same sentence with placeholder values, so it wraps the same way when they arrive
            <>
              <Gap className="w-14" /> facilities scored by model v<Gap className="w-3" />. Each probability is the model's
              estimate of a G to L citation in the next 12 months; on the held-out test month, <Gap className="w-11" /> of
              facilities had one.
            </>
          ) : (
            "The month's scores, the riskiest facilities, and where risk concentrates."
          )
        }
      />
      {overview.isError ? (
        <ErrorPanel error={overview.error} what="this month's overview" onRetry={() => overview.refetch()} />
      ) : (
        <>
          <Kpis o={o} s={s} top={top[0]} />
          <RiskOverview states={states} s={s} loading={!o} />
          <div className="mt-5 grid gap-5 lg:grid-cols-12">
            <Panel
              title="Riskiest facilities"
              sub="top 10 this month, highest probability first"
              actions={
                <Link to="/facilities" className={button("line")}>
                  Search all facilities
                </Link>
              }
              className="lg:col-span-8"
              i={1}
            >
              {o ? (
                <FacilityTable rows={o.riskiest.slice(0, 10)} caption="The 10 riskiest facilities this month" rank decile={false} />
              ) : (
                <TableSkeleton rows={10} />
              )}
            </Panel>
            <Panel title="Average probability by tenth" sub="fixed 0 to 100% scale" className="lg:col-span-4" i={2}>
              {o ? <Tenths deciles={o.deciles} /> : <TableSkeleton rows={10} />}
            </Panel>
            <Panel
              title="States with the most facilities in the riskiest tenth"
              sub="each opens its facilities in the riskiest tenth"
              className="lg:col-span-6"
              i={3}
            >
              {o ? <StatesTable rows={top.slice(0, 10)} /> : <TableSkeleton />}
            </Panel>
            <Panel
              title="Chains with the most facilities expected to get a G to L citation"
              sub="each opens its facilities"
              className="lg:col-span-6"
              i={4}
            >
              {o ? <ChainsTable rows={o.chains} /> : <TableSkeleton />}
            </Panel>
            <div className="lg:col-span-12">
              <ExecutiveBrief />
            </div>
          </div>
        </>
      )}
    </>
  )
}

function Kpis({ o, s, top }: { o?: Schemas["Overview"]; s?: Schemas["Status"]; top?: StateRow }) {
  const first = o?.deciles.find((d) => d.risk_decile === 1)
  const last = o?.deciles.find((d) => d.risk_decile === 10)
  if (!s || !first || !last || !top)
    return (
      <div className="mb-5 grid grid-cols-2 gap-4 lg:grid-cols-4">
        {Array.from({ length: 4 }, (_, i) => (
          <KpiSkeleton key={i} />
        ))}
      </div>
    )
  return (
    <div className="mb-5 grid grid-cols-2 gap-4 lg:grid-cols-4">
      <Kpi
        label="Facilities scored"
        value={s.n_facilities}
        format={fmtInt}
        sub={`model v${s.model_version}, scored ${fmtDate(s.scored_at)}`}
        tone="teal"
      />
      <Kpi
        label="Average in the riskiest tenth"
        value={first.mean_p}
        format={(n) => fmtPct(n)}
        sub={`vs ${fmtPct(last.mean_p)} in the least risky tenth`}
        tone="coral"
      />
      <Kpi
        label="Base rate, held-out month"
        value={s.base_rate}
        format={(n) => fmtPct(n)}
        sub="of facilities had a G to L citation"
        tone="amber"
      />
      <Kpi
        label={`${stateName(top.state)} homes in the riskiest tenth`}
        value={top.n_top_decile}
        format={fmtInt}
        sub={`${fmtPct(share(top))} of the ${fmtInt(top.n)} scored there`}
        note={
          // a flagged state feature (status.json: skew:state_gplus_rate_12m) bears on this figure, so say so here
          s.flags.some((f) => f.split(":")[1]?.startsWith("state_")) && (
            <Link
              to="/model#drift"
              className="mt-2 block w-fit rounded-sm bg-attn-tint px-2 py-0.5 text-[0.8125rem] font-semibold text-attn hover:underline"
            >
              State data flagged
            </Link>
          )
        }
        tone="rose"
      />
    </div>
  )
}

/**
 * The map, and beside it the 5 states with the largest share of their homes in the riskiest tenth, or a picked state's
 * 5 riskiest homes.
 */
function RiskOverview({ states, s, loading }: { states: StateRow[]; s?: Schemas["Status"]; loading: boolean }) {
  const [picked, setPicked] = useState<string | null>(null)
  const pickedRow = states.find((r) => r.state === picked)
  // a share of fewer than 20 homes swings on one home, so small states stay off the list (not off the map)
  const side = states
    .filter((r) => r.n >= 20)
    .sort((a, b) => share(b) - share(a))
    .slice(0, 5)
  return (
    <section
      aria-label="Risk overview"
      // night is a step from the navy dark page, so a faint ring frames the panel there
      className="animate-rise overflow-hidden rounded-panel bg-night text-rail-text shadow-panel dark:ring-1 dark:ring-on-navy/15"
    >
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-on-navy/10 px-5 py-3.5">
        <h2 className="text-base font-bold text-on-navy">Risk overview</h2>
        {s && (
          <span className="flex items-center gap-2 text-sm">
            <span aria-hidden className="size-1.5 rounded-full bg-accent-amber" />
            Model v{s.model_version}
            {s.flags.length > 0 && ` · ${s.flags.length} data flag${s.flags.length > 1 ? "s" : ""}`}
          </span>
        )}
      </header>
      <div className="grid lg:grid-cols-[minmax(0,1fr)_340px]">
        <HoloMap
          states={states.map((r) => ({ state: r.state, value: share(r), label: homes(r) }))}
          onPickState={setPicked}
          selected={picked}
          autoSway
          ctrlZoom
          className="rounded-none"
        />
        <div className="border-t border-on-navy/10 p-5 lg:border-t-0 lg:border-l">
          {pickedRow ? (
            <StateTop row={pickedRow} onBack={() => setPicked(null)} />
          ) : (
            <>
              <p className="mb-2 font-mono text-[0.625rem] tracking-[0.13em] text-rail-text/80 uppercase">Highest share</p>
              <ul aria-label="Highest share" className="grid gap-1">
                {side.map((r) => (
                  <li key={r.state}>
                    <button
                      type="button"
                      onClick={() => setPicked(r.state)}
                      className="grid w-full grid-cols-[1fr_auto] gap-x-3 gap-y-1 rounded-md px-2 py-2 text-left hover:bg-on-navy/5"
                    >
                      <span className="font-semibold text-on-navy">{stateName(r.state)}</span>
                      <span className="font-bold text-accent-coral">{fmtPct(share(r))}</span>
                      <SideBar value={share(r)} />
                      <span className="col-span-2 text-sm">{homes(r)}</span>
                    </button>
                  </li>
                ))}
                {/* five rows the size of the real ones while the month loads, so the panel keeps its height */}
                {loading &&
                  Array.from({ length: 5 }, (_, i) => (
                    <li key={i} aria-hidden className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 px-2 py-2">
                      <span className="font-semibold">
                        <Gap className="w-28 bg-on-navy/10" />
                      </span>
                      <span className="font-bold">
                        <Gap className="w-12 bg-on-navy/10" />
                      </span>
                      <SideBar value={0} />
                      <span className="col-span-2 text-sm">
                        <Gap className="w-48 bg-on-navy/10" />
                      </span>
                    </li>
                  ))}
              </ul>
              <p className="mt-4 text-sm">
                <b className="text-on-navy">Read it:</b> a state's share of homes in the national riskiest tenth. Click a
                state on the map or here to see its 5 riskiest homes.
              </p>
            </>
          )}
        </div>
      </div>
    </section>
  )
}

const SideBar = ({ value }: { value: number }) => (
  <span aria-hidden className="col-span-2 block h-1 overflow-hidden rounded-full bg-on-navy/10">
    <span
      className="block h-full rounded-full bg-linear-90 from-accent-amber to-accent-coral"
      style={{ width: `${Math.round(Math.min(1, value) * 100)}%` }}
    />
  </span>
)

function StateTop({ row, onBack }: { row: StateRow; onBack: () => void }) {
  const result = useFacilities({ state: row.state, sort: "p_desc", limit: 5 })
  const items = result.data?.items ?? []
  const from: FromList = { back: "/", list: items.map((r) => r.ccn) }
  return (
    <>
      <div className="flex items-baseline justify-between gap-2">
        <p className="font-bold text-on-navy">Top 5 in {stateName(row.state)}</p>
        <button type="button" onClick={onBack} className="text-sm font-semibold text-accent-teal hover:underline">
          ‹ All states
        </button>
      </div>
      <p className="mt-0.5 mb-3 text-sm">
        {fmtPct(share(row))} of {fmtInt(row.n)} homes in the riskiest tenth · average {fmtPct(row.mean_p)}
      </p>
      {result.isError ? (
        <p className="text-sm">These homes couldn't be loaded. Pick the state again to retry.</p>
      ) : result.isPending ? (
        <Skeleton className="h-40 bg-on-navy/10" />
      ) : (
        <ul className="grid gap-1">
          {items.map((r) => (
            <li key={r.ccn} className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 px-2 py-1.5">
              <Link to={`/facilities/${r.ccn}`} state={from} className="font-semibold text-on-navy hover:underline">
                {displayName(r.name) || `CCN ${r.ccn}`}
              </Link>
              <span className="font-bold text-accent-coral">{fmtPct(r.p)}</span>
              <SideBar value={r.p} />
              <span className="col-span-2 text-sm">
                {titleCase(r.city)} · {r.chain_name ? displayName(r.chain_name) : r.chain_id ? `Chain ${r.chain_id}` : "Independent"}
              </span>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-4 text-sm">
        <b className="text-on-navy">Read it:</b> click a home to open its page.
      </p>
    </>
  )
}

function Tenths({ deciles }: { deciles: Schemas["Overview"]["deciles"] }) {
  return (
    <table className="w-full border-collapse text-sm">
      <caption className="sr-only">Average model probability in each tenth of the month's facilities</caption>
      <thead>
        <tr>
          <th className={th}>Tenth</th>
          <th className={`${th} w-1/2`}>
            <span className="sr-only">Bar</span>
          </th>
          <th className={`${th} text-right`}>Average</th>
        </tr>
      </thead>
      <tbody>
        {deciles.map((d) => (
          <tr key={d.risk_decile}>
            <td className={`${td} whitespace-nowrap`}>{decileLabel(d.risk_decile)}</td>
            <td className={`${td} align-middle`}>
              <Bar value={d.mean_p} max={1} color={decileColor(d.risk_decile)} />
            </td>
            <td className={`${td} text-right font-semibold`}>{fmtPct(d.mean_p)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function StatesTable({ rows }: { rows: StateRow[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">States ranked by facilities in the riskiest tenth</caption>
        <thead>
          <tr>
            <th className={th}>State</th>
            <th className={`${th} text-right`}>Scored</th>
            <th className={`${th} text-right`}>In riskiest tenth</th>
            <th className={`${th} text-right`}>Share</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.state}>
              <td className={td}>
                <Link to={`/facilities?state=${r.state}&decile=1`} className="font-semibold text-link hover:underline">
                  {stateName(r.state)}
                </Link>
              </td>
              <td className={`${td} text-right`}>{fmtInt(r.n)}</td>
              <td className={`${td} text-right`}>{fmtInt(r.n_top_decile)}</td>
              <td className={`${td} text-right`}>{fmtPct(share(r))}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function ChainsTable({ rows }: { rows: Schemas["Overview"]["chains"] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">Chains ranked by the expected number of facilities with a G to L citation</caption>
        <thead>
          <tr>
            <th className={th}>Chain</th>
            <th className={`${th} text-right`}>Facilities</th>
            <th className={`${th} text-right`} title="The sum of the facilities' probabilities">
              Expected with a G to L
            </th>
            <th className={`${th} text-right`}>In riskiest tenth</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((c) => (
            <tr key={c.chain_id}>
              <td className={td}>
                <Link to={`/facilities?chain=${c.chain_id}`} className="font-semibold text-link hover:underline">
                  {c.chain_name ? displayName(c.chain_name) : `Chain ${c.chain_id}`}
                </Link>
              </td>
              <td className={`${td} text-right`}>{fmtInt(c.n_facilities)}</td>
              <td className={`${td} text-right`}>{c.expected_facilities_with_event.toFixed(1)}</td>
              <td className={`${td} text-right`}>{fmtPct(c.share_top_decile, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
