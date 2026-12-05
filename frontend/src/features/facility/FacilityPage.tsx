import { useContext, useMemo, useState } from "react"
import { ChevronLeft, ChevronRight, Printer } from "lucide-react"
import { Link, useLocation, useParams } from "react-router"
import { ApiError, type Schemas } from "@/api/client"
import { useFacility, useStatus } from "@/api/queries"
import { EvidenceChip, EvidenceProvider, MarkBar, useRecord } from "@/components/evidence"
import { Empty, ErrorPanel, Skeleton, TableSkeleton } from "@/components/states"
import { Bar, button, DecileMeter, ExpandAll, Section, td, useDocumentTitle, usePrinting } from "@/components/ui"
import { chanceInWords, cn, decileLabel, displayName, fmtInt, fmtMonth, fmtP, fmtPct, fmtSigned, titleCase } from "@/lib/format"
import type { FromList } from "../facilities/FacilityTable"
import { Citations, PenaltyTable } from "./Citations"
import { BriefPanel } from "./BriefPanel"
import { CaseBrief } from "./CaseBrief"
import { WatchButton } from "../watchlist/WatchButtons"
import { driverRecords, driverText, firstCited, type Cited } from "./driverRecords"

export function FacilityPage() {
  const { ccn = "" } = useParams()
  const valid = /^[0-9A-Z]{6}$/.test(ccn)
  const profile = useFacility(ccn, valid)
  const printing = usePrinting()
  const records = useMemo(() => profile.data && recordIds(profile.data), [profile.data])
  if (!valid) return <Empty title={`"${ccn}" isn't a CCN`}>A CCN is 6 characters, digits and capital letters.</Empty>
  if (profile.error instanceof ApiError && profile.error.status === 404)
    return (
      <Empty title={`No scored facility with CCN ${ccn} this month`}>
        It may have closed or not been scored. <Link to="/facilities" className="text-link underline">Search facilities</Link>
      </Empty>
    )
  if (profile.isError) return <ErrorPanel error={profile.error} what="this facility" onRetry={() => profile.refetch()} />
  if (!profile.data) return <ProfileSkeleton />
  return (
    // keyed by facility: stepping to the next one starts with no mark and no brief asked (a live Agent 1 run)
    <EvidenceProvider key={ccn} records={records}>
      <ExpandAll.Provider value={printing}>
        <Profile p={profile.data} />
      </ExpandAll.Provider>
      <MarkBar />
    </EvidenceProvider>
  )
}

/** Every evidence id the profile holds: a #mark= link to any other one says it isn't on this page. */
const recordIds = (p: Schemas["FacilityProfile"]) =>
  new Set([
    p.score.evidence_id,
    ...p.reasons.map((r) => r.evidence_id),
    ...p.citations.map((c) => c.evidence_id),
    ...p.penalties.map((x) => x.evidence_id),
    ...(p.chain ? [p.chain.evidence_id ?? `chain:${p.chain.chain_id}`] : []),
  ])

function Profile({ p }: { p: Schemas["FacilityProfile"] }) {
  const f = p.facility
  const base = useStatus().data?.base_rate
  const month = fmtMonth(p.data_as_of.score_month)
  const from = useLocation().state as FromList | null
  useDocumentTitle(displayName(f.name) || `CCN ${f.ccn}`)
  const scoreRec = useRecord(p.score.evidence_id, `Probability ${fmtP(p.score.p)}, ${decileLabel(p.score.risk_decile).toLowerCase()}`)
  return (
    <>
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 text-sm print:hidden">
        <nav aria-label="Breadcrumb">
          {/* back to the list this facility was opened from, with its search, or else all facilities */}
          <Link to={from?.back ?? "/facilities"} className="font-semibold text-link hover:underline">
            ‹ {backLabel(from?.back)}
          </Link>
        </nav>
        {from && <Steps from={from} ccn={f.ccn} />}
      </div>
      <header className="mb-5 grid animate-rise gap-5 rounded-panel border border-rule-soft bg-paper p-5 shadow-panel md:grid-cols-[1fr_auto] md:p-6">
        <div className="min-w-0">
          <h1 className="text-3xl font-bold tracking-[-0.02em]">{displayName(f.name) || `CCN ${f.ccn}`}</h1>
          <p className="mt-1.5 flex flex-wrap gap-x-5 gap-y-1 text-muted">
            <span>
              CCN <code className="text-ink">{f.ccn}</code>
            </span>
            <span>
              {titleCase(f.address)}, {titleCase(f.city)}, {f.state} {f.zip}
            </span>
            {f.beds !== null && <span>{fmtInt(f.beds)} certified beds</span>}
            <span>
              {f.chain_id ? (
                <>
                  Chain:{" "}
                  <Link to={`/facilities?chain=${f.chain_id}`} className="text-link hover:underline">
                    {f.chain_name ? displayName(f.chain_name) : f.chain_id}
                  </Link>
                </>
              ) : (
                "Independent"
              )}
            </span>
          </p>
          <div className="mt-4 flex flex-wrap gap-2.5 print:hidden">
            <WatchButton ccn={f.ccn} />
            <button type="button" onClick={() => window.print()} className={cn(button("line"), "px-3 py-1.5 text-sm")}>
              <Printer aria-hidden className="size-4" />
              Print or save as PDF
            </button>
          </div>
        </div>
        <div {...scoreRec} className={`${scoreRec.className} md:max-w-xs md:text-right`}>
          <div className="bg-linear-135 from-attn to-risk bg-clip-text text-[2.875rem] leading-none font-bold tracking-[-0.03em] text-transparent">
            {fmtPct(p.score.p)}
          </div>
          <p className="mt-1.5 text-sm text-muted">
            Model probability of a G to L citation in the next 12 months.
            {base !== undefined &&
              ` ${chanceInWords(p.score.p)}, ${(p.score.p / base).toFixed(1)}× the base rate of ${fmtPct(base)}.`}
            {/* below xl the "About this score" caveat stacks far below, so it also sits here */}
            <span className="mt-1 block xl:hidden">
              An estimate from CMS data as of {month}, not a prediction that a citation will occur.
            </span>
          </p>
          <div className="mt-2 flex items-center gap-2 text-sm md:justify-end">
            <DecileMeter decile={p.score.risk_decile} showLabel={false} />
            <span>
              {decileLabel(p.score.risk_decile)}, percentile {p.score.risk_percentile.toFixed(1)}
            </span>
          </div>
        </div>
      </header>

      {/* reading order (phones and paper): the case, the evidence, then the AI's brief of it. On wide screens the
          case and the brief head the right column. Two columns from xl: at lg the rail leaves the left one 246px, too
          narrow for the citation and penalty tables */}
      <div className="grid gap-8 xl:grid-cols-[minmax(0,1fr)_400px] xl:grid-rows-[auto_auto_1fr]">
        <CaseBrief p={p} className="xl:col-start-2 xl:row-start-1" />
        <div className="grid min-w-0 content-start gap-8 xl:col-start-1 xl:row-span-3 xl:row-start-1">
          <Section title="What moves the score" note="contribution to the model's log-odds">
            <p className="mb-3 max-w-prose text-sm text-muted">
              Associations, not causes: the model learned them from past CMS data, so a factor can lower the estimate
              even when it looks bad, such as a large fine.
            </p>
            <Drivers p={p} />
          </Section>
          <Section title="Citations, last 36 months" note={`to ${month}`}>
            <Citations citations={p.citations} scoreMonth={p.data_as_of.score_month} />
          </Section>
          <Section title="Penalties, last 36 months">
            <PenaltyTable penalties={p.penalties} />
          </Section>
        </div>
        <BriefPanel ccn={f.ccn} className="xl:col-start-2 xl:row-start-2" />
        <aside className="grid content-start gap-8 xl:col-start-2 xl:row-start-3">
          <Section title="About this score">
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
              <dt className="text-muted">Month</dt>
              <dd>{month}</dd>
              <dt className="text-muted">Standing</dt>
              <dd>
                {decileLabel(p.score.risk_decile)}, percentile {p.score.risk_percentile.toFixed(1)}
              </dd>
              <dt className="text-muted">Model</dt>
              <dd>Version {p.data_as_of.model_version}</dd>
              <dt className="text-muted">Gold run</dt>
              <dd>
                <code>{p.data_as_of.gold_run_id}</code>
              </dd>
              <dt className="text-muted">Record</dt>
              <dd>
                <EvidenceChip id={p.score.evidence_id} />
              </dd>
            </dl>
            <p className="mt-3 text-sm text-muted">
              A model estimate from CMS data published by {month}, not a prediction that a citation will occur.
            </p>
          </Section>
          {p.chain && <ChainPanel chain={p.chain} ccn={f.ccn} name={f.chain_name} />}
        </aside>
      </div>
      {/* on paper, in every page's bottom margin (CSS page margin boxes): what this is, and from when. The colour is
          --color-muted written out: a page margin box doesn't see the page's custom properties. */}
      <style media="print">
        {`@page { @bottom-left { content: ${JSON.stringify(
          `${displayName(f.name) || `CCN ${f.ccn}`} · CCN ${f.ccn} · data as of ${month} · model v${p.data_as_of.model_version} · A model estimate from CMS data, not a prediction that a citation will occur.`,
        )}; font: 8pt "Public Sans Variable", sans-serif; color: #55606e } }`}
      </style>
    </>
  )
}

// The pipeline's data flags (monitoring/status.py), as a driver's flag; the model page explains each one.
const FLAG_TEXT: Record<string, string> = {
  skew: "Differs from the training data",
  psi: "Differs from the training data",
  drift: "Moved since last month",
  regime: "Measured differently in training",
}

function Drivers({ p }: { p: Schemas["FacilityProfile"] }) {
  const flags = useStatus().data?.flags ?? []
  const flagOf = (feature: string) => {
    const kind = flags.map((f) => f.split(":")).find(([, f]) => f === feature)?.[0]
    return kind ? (FLAG_TEXT[kind] ?? "Flagged by the pipeline") : null
  }
  const reasons = p.reasons.map((r) => ({ ...r, cited: driverRecords(r, p), flag: flagOf(r.feature) }))
  const max = Math.max(...reasons.map((r) => Math.abs(r.contribution_logodds)), 1e-9)
  const raises = reasons.filter((r) => r.direction === "raises")
  const lowers = reasons.filter((r) => r.direction === "lowers")
  return (
    // one column, raises then lowers, as in the prototype: side by side, the lists wrapped each label to 3 or 4 lines
    <div className="grid gap-6">
      <DriverList title="Raises risk" rows={raises} max={max} color="var(--color-accent-coral)" />
      <DriverList title="Lowers risk" rows={lowers} max={max} color="var(--color-lowers)" />
    </div>
  )
}

type Driver = Schemas["Reason"] & { cited: Cited[]; flag: string | null }

function DriverList({ title, rows, max, color }: { title: string; rows: Driver[]; max: number; color: string }) {
  return (
    <div>
      <h3 className="mb-1 text-sm font-semibold text-muted">{title}</h3>
      {rows.length === 0 ? (
        <p className="text-sm text-muted">None among the top reasons.</p>
      ) : (
        <ol>
          {rows.map((r) => (
            <DriverRow key={r.evidence_id} r={r} max={max} color={color} />
          ))}
        </ol>
      )}
    </div>
  )
}

function DriverRow({ r, max, color }: { r: Driver; max: number; color: string }) {
  const { label, value } = driverText(r)
  const rec = useRecord(r.evidence_id, `${label} ${value}`)
  const [all, setAll] = useState(false)
  const expand = useContext(ExpandAll)
  const cited = firstCited(r.cited, all || expand)
  return (
    <li
      {...rec}
      className={`${rec.className} grid grid-cols-[1fr_auto] items-baseline gap-x-3 gap-y-1.5 border-b border-rule-soft py-2.5`}
    >
      <span className="text-sm">
        {label} <span className="font-semibold">{value}</span>
        {r.flag && (
          <Link
            to="/model#drift"
            className="mt-1 block w-fit rounded-sm bg-attn-tint px-2 py-0.5 text-[0.8125rem] font-semibold text-attn hover:underline"
          >
            {r.flag}
          </Link>
        )}
      </span>
      <span className="text-sm tabular-nums text-muted">{fmtSigned(r.contribution_logodds)}</span>
      {r.cited.length > 0 && (
        <span className="col-span-2 flex flex-wrap items-baseline gap-1">
          {cited.map((c) => (
            <EvidenceChip key={c.id} id={c.id} label={c.label} summary={c.summary} />
          ))}
          {r.cited.length > cited.length && (
            <button type="button" onClick={() => setAll(true)} className="text-sm font-semibold text-link hover:underline">
              {r.cited.length - cited.length} more
            </button>
          )}
        </span>
      )}
      {/* the bar last and full width, on the shared scale */}
      <span className="col-span-2">
        <Bar value={r.contribution_logodds} max={max} color={color} />
      </span>
    </li>
  )
}

function ChainPanel({ chain, ccn, name }: { chain: Schemas["Chain"]; ccn: string; name: string | null }) {
  const rec = useRecord(
    chain.evidence_id ?? `chain:${chain.chain_id}`,
    `${name ? displayName(name) : `Chain ${chain.chain_id}`}: ${fmtInt(chain.n_facilities)} facilities, ${fmtPct(chain.share_top_decile, 0)} in the riskiest tenth`,
  )
  const rows: [string, string][] = [
    ["Facilities", fmtInt(chain.n_facilities)],
    ["Certified beds", fmtInt(chain.beds)],
    ["Expected with a G to L citation", chain.expected_facilities_with_event.toFixed(1)],
    ["Chance of at least one, if facilities were independent", chain.p_any_event > 0.999 ? "Over 99.9%" : fmtPct(chain.p_any_event)],
    ["In the riskiest tenth", fmtPct(chain.share_top_decile, 0)],
  ]
  return (
    <Section title={name ? `Chain: ${displayName(name)}` : `Chain ${chain.chain_id}`}>
      <table {...rec} className={`${rec.className} w-full border-collapse text-sm`}>
        <caption className="sr-only">{`Chain ${name ? displayName(name) : chain.chain_id} this month`}</caption>
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}>
              <th scope="row" className={`${td} text-left font-normal text-muted`}>
                {k}
              </th>
              <td className={`${td} text-right font-semibold`}>{v}</td>
            </tr>
          ))}
          <tr>
            <th scope="row" className={`${td} text-left font-normal text-muted`}>
              Riskiest facility
            </th>
            <td className={`${td} text-right`}>
              {chain.worst_ccn === ccn ? (
                "This facility"
              ) : (
                <Link to={`/facilities/${chain.worst_ccn}`} className="font-semibold text-link hover:underline">
                  <code>{chain.worst_ccn}</code>
                </Link>
              )}
            </td>
          </tr>
        </tbody>
      </table>
      <p className="mt-2 flex flex-wrap items-baseline justify-between gap-2 text-sm">
        <Link to={`/facilities?chain=${chain.chain_id}`} className={button("line")}>
          All {fmtInt(chain.n_facilities)} facilities in this chain
        </Link>
        {chain.evidence_id && <EvidenceChip id={chain.evidence_id} />}
      </p>
    </Section>
  )
}

/** The way back names the list the facility was opened from. */
const backLabel = (back?: string) =>
  back === "/" ? "Portfolio overview" : back?.startsWith("/watchlist") ? "Your watchlist" : "Facilities"

/** Previous and next in the list the facility was opened from (one page of it), carrying the list along. */
function Steps({ from, ccn }: { from: FromList; ccn: string }) {
  const at = from.list.indexOf(ccn)
  if (at < 0) return null
  const step = (to: string | undefined, label: string, icon: "prev" | "next") =>
    to ? (
      <Link to={`/facilities/${to}`} state={from} className="inline-flex items-center gap-1 font-semibold text-link hover:underline">
        {icon === "prev" && <ChevronLeft aria-hidden className="size-4" />}
        {label} <code className="font-normal">{to}</code>
        {icon === "next" && <ChevronRight aria-hidden className="size-4" />}
      </Link>
    ) : (
      <span />
    )
  if (from.list.length < 2) return null
  return (
    <nav aria-label="Facilities in this list" className="flex items-baseline gap-4">
      {step(from.list[at - 1], "Previous", "prev")}
      <span className="text-muted">
        {at + 1} of {from.list.length}
      </span>
      {step(from.list[at + 1], "Next", "next")}
    </nav>
  )
}

function ProfileSkeleton() {
  return (
    <div role="status" aria-label="Loading the facility">
      <Skeleton className="mb-2 h-7 w-80" />
      <Skeleton className="mb-8 h-4 w-[32rem] max-w-full" />
      <TableSkeleton rows={10} />
    </div>
  )
}
