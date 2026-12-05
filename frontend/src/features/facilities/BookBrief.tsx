import { useMemo, useState, type ReactNode } from "react"
import { Link } from "react-router"
import type { Schemas } from "@/api/client"
import { useFacilities, usePortfolioBrief } from "@/api/queries"
import { AgentError, AnswerFoot, AnswerText, Prose, TemplateNote, Writing } from "@/components/agent"
import { AiPanel } from "@/components/AiPanel"
import { EvidenceProvider, MarkBar, useRecord } from "@/components/evidence"
import { cn, decileLabel, displayName, fmtMonth, fmtPct } from "@/lib/format"

type Brief = Schemas["PortfolioBrief"]
type Row = Schemas["FacilityRow"]

/** A chip's name for a record the brief cites: the book, a facility's score (its CCN), its brief, or a chain. */
const chipLabel = (id: string) => {
  const [kind, key] = id.split(":")
  return kind === "portfolio" ? "book" : kind === "chain" || kind === "brief" ? `${kind} ${key}` : (key ?? id)
}

/**
 * Agent 4's brief of the pasted book: the book's records (its mix, its riskiest facilities, its chains, its movers),
 * then the AI's reading of them. Asked for, never fetched on load: a book that isn't prepared is a live run against
 * the daily cap. Keyed by the book, so a new book starts over. `autoStart` asks at once, for a reader who already chose
 * to write it (Your watchlist's "Write a book brief for these").
 */
export function BookBrief({ ccns, autoStart = false }: { ccns: string; autoStart?: boolean }) {
  const [asked, setAsked] = useState(autoStart)
  const brief = usePortfolioBrief(ccns, asked)
  return (
    <AiPanel
      title="Book brief"
      source="AI, from this book's records"
      className={cn("mb-6", !brief.data && "print:hidden")}
      actions={
        // one question, so a written brief needs no second ask; an error has its own retry
        !brief.data &&
        !brief.error && (
          <button
            type="button"
            disabled={brief.isFetching}
            onClick={() => setAsked(true)}
            className="ai-button print:hidden"
          >
            Write the book brief
          </button>
        )
      }
    >
      {!asked ? (
        <p className="max-w-prose text-muted">
          The Portfolio Briefing agent reads this book's scores, its chains and the brief of each of its riskiest
          facilities, and sums up its risk, citing each record. Decisions about the book stay with a person. A brief
          already prepared returns at once; a new one takes up to a minute.
        </p>
      ) : brief.isFetching ? (
        <Writing title="Writing the book brief" note="A new brief takes up to a minute." />
      ) : brief.error ? (
        <AgentError error={brief.error} what="the book brief" answers="briefs" onRetry={() => void brief.refetch()} />
      ) : (
        brief.data && <Answer b={brief.data} ccns={ccns} />
      )}
    </AiPanel>
  )
}

function Answer({ b, ccns }: { b: Brief; ccns: string }) {
  // names and chain names: the brief carries CCNs only. The book's riskiest are on its first page, and this is the
  // list's own default query, so it is usually cached already.
  const rows = useFacilities({ ccns, sort: "p_desc", offset: 0, limit: 50 }).data?.items
  const byCcn = useMemo(() => new Map(rows?.map((r) => [r.ccn, r])), [rows])
  const records = useMemo(
    () =>
      new Set([
        ...(b.book ? [b.book.evidence_id] : []),
        ...b.top.flatMap((t) => (t.brief_id ? [t.evidence_id, t.brief_id] : [t.evidence_id])),
        ...b.chains.map((c) => c.evidence_id),
        ...b.movers.map((m) => m.evidence_id),
      ]),
    [b],
  )
  const name = (ccn: string) => displayName(byCcn.get(ccn)?.name) || ccn
  return (
    <EvidenceProvider records={records}>
      <div>
        {b.fallback && <TemplateNote />}
        <div className="grid gap-x-10 gap-y-6 lg:grid-cols-2">
          <div className="grid content-start gap-5">
            {b.book && <Book book={b.book} />}
            <Part title="Riskiest in the book">
              <ol className="divide-y divide-rule-soft">
                {b.top.map((t) => (
                  <Rec
                    as="li"
                    key={t.ccn}
                    id={t.evidence_id}
                    summary={`${name(t.ccn)}: ${fmtPct(t.p, 0)} estimated probability, ${decileLabel(t.risk_decile).toLowerCase()}.`}
                    className="py-1.5"
                  >
                    <p className="flex flex-wrap items-baseline justify-between gap-x-3">
                      <Link to={`/facilities/${t.ccn}`} className="font-semibold text-link hover:underline">
                        {name(t.ccn)}
                      </Link>
                      <span className="tabular-nums">
                        {fmtPct(t.p, 0)} · {decileLabel(t.risk_decile)}
                      </span>
                    </p>
                    {t.summary && t.brief_id ? (
                      <Rec as="div" id={t.brief_id} summary={`${name(t.ccn)}'s brief: ${t.summary}`} className="mt-0.5">
                        <AnswerText text={t.summary} />
                      </Rec>
                    ) : t.summary ? (
                      <AnswerText text={t.summary} className="mt-0.5" />
                    ) : (
                      <p className="mt-0.5 text-muted">Not briefed yet.</p>
                    )}
                  </Rec>
                ))}
              </ol>
            </Part>
            {b.chains.length > 0 && (
              <Part title="Largest chains in the book">
                <ul className="grid gap-1">
                  {b.chains.map((c) => (
                    <Chain key={c.chain_id} chain={c} row={rows?.find((r) => r.chain_id === c.chain_id)} />
                  ))}
                </ul>
              </Part>
            )}
            <Part title="Movers">
              {b.movers.length > 0 ? (
                <ul className="grid gap-1">
                  {b.movers.map((m) => (
                    <Rec
                      as="li"
                      key={m.ccn}
                      id={m.evidence_id}
                      summary={`${name(m.ccn)}: up from ${fmtPct(m.p_prev, 0)} to ${fmtPct(m.p, 0)}.`}
                    >
                      <Link to={`/facilities/${m.ccn}`} className="font-semibold text-link hover:underline">
                        {name(m.ccn)}
                      </Link>{" "}
                      up from {fmtPct(m.p_prev, 0)} to {fmtPct(m.p, 0)}
                    </Rec>
                  ))}
                </ul>
              ) : (
                <p className="text-muted">
                  {b.book?.prev_v
                    ? `No facility in the book rose by a point or more since ${fmtMonth(`${b.book.prev_v}-01`)}.`
                    : "None: last month was scored by another model, so there is nothing to compare with."}
                </p>
              )}
            </Part>
          </div>
          <article>
            <Prose summary={b.summary} evidenceIds={b.evidence_ids} sections={b.sections} label={chipLabel} />
            <AnswerFoot>
              {b.caveat} From the records of {fmtMonth(b.data_as_of.score_month)}, model version{" "}
              {b.data_as_of.model_version}.
            </AnswerFoot>
          </article>
        </div>
      </div>
      <MarkBar />
    </EvidenceProvider>
  )
}

function Book({ book }: { book: NonNullable<Brief["book"]> }) {
  return (
    <Rec as="div" id={book.evidence_id} summary="The book's size and its mix by tenth this month.">
      <h3 className="mb-1.5 text-base font-bold">The book</h3>
      <dl className="mt-1 grid grid-cols-[auto_1fr] gap-x-4 gap-y-0.5">
        <dt className="text-muted">Scored this month</dt>
        <dd className="tabular-nums">
          {book.n_scored} of {book.n_requested}
          {book.n_unscored > 0 && `; not scored: ${book.unscored_ccns.join(", ")}`}
        </dd>
        {book.mean_p != null && (
          <>
            <dt className="text-muted">Mean estimated probability</dt>
            <dd className="tabular-nums">{fmtPct(book.mean_p, 0)}</dd>
          </>
        )}
        <dt className="text-muted">Expected with a serious citation</dt>
        <dd className="tabular-nums">{book.expected_facilities_with_event.toFixed(1)} facilities, within 12 months</dd>
      </dl>
      <p className="mt-2 text-muted">Facilities by tenth of the month, 1 the riskiest</p>
      <ol className="mt-1.5 grid grid-cols-10 gap-[3px] text-center tabular-nums">
        {Array.from({ length: 10 }, (_, i) => i + 1).map((d) => (
          <li
            key={d}
            aria-label={`${decileLabel(d)}: ${book.decile_counts[d] ?? 0}`}
            // shaded by tenth, the riskiest darkest; the count and the tenth's number carry the meaning
            style={{ backgroundColor: `color-mix(in srgb, var(--color-accent-red) ${Math.max(8, (11 - d) * 10) * 0.7}%, transparent)` }}
            className="rounded pt-1.5 pb-0.5"
          >
            <span className="block text-base font-semibold">{book.decile_counts[d] ?? 0}</span>
            <span className="block text-[0.65625rem] text-muted">{d}</span>
          </li>
        ))}
      </ol>
    </Rec>
  )
}

function Chain({ chain, row }: { chain: Brief["chains"][number]; row?: Row }) {
  const label = displayName(row?.chain_name) || `Chain ${chain.chain_id}`
  const whole = chain.n_facilities != null ? `, of ${chain.n_facilities} in the chain` : ""
  return (
    <Rec as="li" id={chain.evidence_id} summary={`${label}: ${chain.facilities_in_book} of the book's facilities${whole}.`}>
      <Link to={`/facilities?chain=${chain.chain_id}`} className="font-semibold text-link hover:underline">
        {label}
      </Link>
      : {chain.facilities_in_book} of the book's facilities{whole}
    </Rec>
  )
}

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <h3 className="mb-1.5 text-base font-bold">{title}</h3>
      {children}
    </div>
  )
}

/** One record of the brief, so its chips can mark it. */
function Rec({
  as: Tag,
  id,
  summary,
  className,
  children,
}: {
  as: "li" | "div"
  id: string
  summary: string
  className?: string
  children: ReactNode
}) {
  const props = useRecord(id, summary)
  return (
    <Tag {...props} className={cn("text-sm", className, props.className)}>
      {children}
    </Tag>
  )
}
