import { useState } from "react"
import type { Schemas } from "@/api/client"
import { useOpsReport } from "@/api/queries"
import { AgentError, Cites, TemplateNote, Writing } from "@/components/agent"
import { Section } from "@/components/ui"
import { cn, fmtMonth } from "@/lib/format"

type OpsKind = "status" | "gates" | "card" | "drift"

/** The four ops records the report cites (agents/tools/ops.py: ops:<kind>:<v>), each shown by one section of this
 * page: the chip's name, and the line its preview reads. */
const OPS_RECORDS: Record<OpsKind, { label: string; summary: string }> = {
  status: { label: "status", summary: "The monitor's status for this month: its decision and the data behind it." },
  gates: { label: "gates", summary: "The promotion gates of the run that registered this model." },
  card: { label: "model card", summary: "The scoring model's test-month ranking and calibration." },
  drift: { label: "drift", summary: "The drift and skew flags the monitor raised this month." },
}

/** A section's record props for the ops record of `kind` in month `v` (none until the month is known). */
export const opsRecord = (kind: OpsKind, v: string | undefined) =>
  v ? { id: `ops:${kind}:${v}`, summary: OPS_RECORDS[kind].summary } : undefined

export const opsRecordIds = (v: string) => new Set(Object.keys(OPS_RECORDS).map((kind) => `ops:${kind}:${v}`))

const chipLabel = (id: string) => OPS_RECORDS[id.split(":")[1] as OpsKind]?.label ?? id

const MISSING: Record<Schemas["OpsReport"]["missing"][number], string> = {
  status: "monitor status, so drift wasn't checked",
  gates: "promotion gates",
  evaluation: "test-month evaluation",
}

/**
 * Agent 3's report: the AI's reading of the records on this page, kept apart from them. Asked for, never fetched on
 * load: a report that isn't prepared is a live run against the daily cap.
 */
export function ModelReport({ className }: { className?: string }) {
  const [asked, setAsked] = useState(false)
  const report = useOpsReport(asked)
  return (
    <Section
      title="Model report"
      note="AI, from this page's records"
      className={cn(!report.data && "print:hidden", className)}
    >
      {/* one question, so a written report needs no second ask; an error has its own retry */}
      {!report.data && !report.error && (
        <button
          type="button"
          disabled={report.isFetching}
          onClick={() => setAsked(true)}
          className="rounded border border-navy bg-navy px-3 py-1.5 text-sm font-semibold text-paper disabled:opacity-60 print:hidden"
        >
          Write the report
        </button>
      )}
      {!asked ? (
        <p className="mt-3 text-sm text-muted">
          The Model Ops agent reads this month's monitor status, promotion gates, model card and data flags, and explains
          them, citing each record. Decisions about the model stay with a person. A report already prepared returns at
          once; a new one takes up to a minute.
        </p>
      ) : report.isFetching ? (
        <Writing title="Writing the model report" note="A new report takes up to a minute." />
      ) : report.error ? (
        <AgentError error={report.error} what="the model report" answers="reports" onRetry={() => void report.refetch()} />
      ) : (
        report.data && <Report r={report.data} />
      )}
    </Section>
  )
}

function Report({ r }: { r: Schemas["OpsReport"] }) {
  return (
    <article className="mt-4">
      {r.fallback && <TemplateNote />}
      {r.missing.length > 0 && (
        <p className="mb-3 text-sm">
          <span className="rounded-sm bg-attn-tint px-2 py-0.5 font-semibold text-attn">Not checked.</span> This month's
          evidence has no {r.missing.map((m) => MISSING[m]).join("; no ")}.
        </p>
      )}
      <p className="font-serif text-sm leading-relaxed">{r.summary}</p>
      <Cites ids={r.evidence_ids} label={chipLabel} />
      {r.sections.map((s) => (
        <section key={s.title} className="mt-4">
          <h3 className="text-sm font-bold">{s.title}</h3>
          <p className="mt-1 font-serif text-sm leading-relaxed">{s.body}</p>
          <Cites ids={s.evidence_ids} label={chipLabel} />
        </section>
      ))}
      <p className="mt-4 border-t border-rule-soft pt-2 text-sm text-muted">
        {r.caveat} From the ops evidence of {fmtMonth(r.data_as_of.score_month)}, model version{" "}
        {r.data_as_of.model_version}.
      </p>
    </article>
  )
}
