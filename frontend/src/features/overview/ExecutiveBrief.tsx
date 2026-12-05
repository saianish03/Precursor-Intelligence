import { Link } from "react-router"
import type { Schemas } from "@/api/client"
import { useOverview, useStatus } from "@/api/queries"
import { Skeleton } from "@/components/states"
import { Panel, Pill } from "@/components/ui"
import { displayName, fmtInt, fmtMonth, fmtPct } from "@/lib/format"
import { stateName } from "@/lib/states"

type Overview = Schemas["Overview"]

/**
 * The month in two short sections, written by the code from `overview` and `status` (no agent writes it, so a white
 * panel, not an AiPanel): the book's position, and where risk is concentrated.
 */
export function ExecutiveBrief({ i }: { i?: number }) {
  const overview = useOverview()
  const status = useStatus()
  const o = overview.data
  const s = status.data
  const failed = overview.isError || status.isError
  return (
    <Panel title="Executive brief" sub="from this month's numbers, no AI" i={i}>
      {failed ? (
        <p className="text-muted">This month's numbers can't be read right now, so there is no brief.</p>
      ) : o && s ? (
        <>
          <BriefSection title="Book position">{position(o, s.n_facilities, s.base_rate)}</BriefSection>
          {concentration(o) && <BriefSection title="Where risk is concentrated">{concentration(o)}</BriefSection>}
          <p className="mt-4 border-t border-rule-soft pt-3 text-sm text-muted">
            For a book of your own, paste CCNs on{" "}
            <Link to="/facilities" className="font-semibold text-link hover:underline">
              Facilities
            </Link>
            .
          </p>
        </>
      ) : (
        <div aria-hidden className="grid gap-2.5">
          <Skeleton className="h-4 w-40" />
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-11/12" />
          <Skeleton className="mt-3 h-4 w-48" />
          <Skeleton className="h-4 w-full" />
        </div>
      )}
    </Panel>
  )
}

function BriefSection({ title, children }: { title: string; children: string }) {
  return (
    <section className="mt-4 first:mt-0">
      <h3 className="flex flex-wrap items-center gap-2 text-base font-bold">
        {title} <Pill tone="neutral">From the data</Pill>
      </h3>
      <p className="mt-1.5 max-w-[860px] leading-relaxed">{children}</p>
    </section>
  )
}

/** "14,681 facilities scored for November 2026. The riskiest tenth averages ..." */
function position(o: Overview, n: number, baseRate: number) {
  const top = o.deciles.find((d) => d.risk_decile === 1)
  const low = o.deciles.find((d) => d.risk_decile === 10)
  const parts = [`${fmtInt(n)} facilities scored for ${fmtMonth(o.data_as_of.score_month)}.`]
  if (top && low) {
    const times =
      low.mean_p > 0
        ? `, ${Math.round(top.mean_p / low.mean_p)} times the least risky tenth (${fmtPct(low.mean_p)})`
        : ""
    parts.push(`The riskiest tenth averages a ${fmtPct(top.mean_p)} chance of a serious citation${times}.`)
  }
  parts.push(`On the held-out month, ${fmtPct(baseRate)} of facilities were cited.`)
  return parts.join(" ")
}

/** The two states with the most facilities in the riskiest tenth, and the chain with the most expected citations. */
function concentration(o: Overview) {
  const states = o.states
    .filter((x): x is typeof x & { state: string } => x.state !== null && x.n_top_decile > 0)
    .sort((a, b) => b.n_top_decile - a.n_top_decile)
    .slice(0, 2)
  const chain = o.chains.reduce<Overview["chains"][number] | undefined>(
    (best, c) => (!best || c.expected_facilities_with_event > best.expected_facilities_with_event ? c : best),
    undefined,
  )
  const parts: string[] = []
  const [a, b] = states
  if (a) {
    const share = (x: typeof a) =>
      `${fmtInt(x.n_top_decile)} of its ${fmtInt(x.n)} homes (${fmtPct(x.n_top_decile / x.n)})`
    parts.push(`${stateName(a.state)} has the most facilities in the national riskiest tenth: ${share(a)}.`)
    if (b) parts.push(`${stateName(b.state)} follows with ${share(b)}.`)
  }
  if (chain) {
    const name = chain.chain_name ? displayName(chain.chain_name) : `Chain ${chain.chain_id}`
    parts.push(
      `${name} carries the most expected citations (${chain.expected_facilities_with_event.toFixed(1)} across ${fmtInt(chain.n_facilities)} homes).`,
    )
  }
  return parts.join(" ")
}
