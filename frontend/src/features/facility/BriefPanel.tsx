import { useState } from "react"
import type { Schemas } from "@/api/client"
import { type QuestionType, useBrief } from "@/api/queries"
import { AgentError, Cites, TemplateNote, Writing } from "@/components/agent"
import { shortId } from "@/components/evidence"
import { Section } from "@/components/ui"
import { cn, fmtMonth } from "@/lib/format"

export const QUESTIONS: Record<QuestionType, string> = {
  overview: "Overview",
  citations: "Recent citations, in depth",
  penalties: "Penalties, in depth",
}

/**
 * Agent 1's brief: the AI's reading of the records on this page, kept apart from them (the Case in brief above is the
 * records alone). Asked for, never fetched on load: a brief that isn't pre-built is a live run against the daily cap.
 */
export function BriefPanel({ ccn, className }: { ccn: string; className?: string }) {
  const [choice, setChoice] = useState<QuestionType>("overview")
  const [asked, setAsked] = useState<QuestionType | null>(null)
  const brief = useBrief(ccn, asked)
  return (
    <Section
      title="Investigation brief"
      note="AI, from this page's records"
      // on paper only once there is a brief to print
      className={cn(!brief.data && "print:hidden", className)}
    >
      <form
        className="flex flex-wrap items-end gap-2 print:hidden"
        onSubmit={(e) => {
          e.preventDefault()
          if (asked === choice) void brief.refetch()
          else setAsked(choice)
        }}
      >
        <label className="grid gap-1 text-sm font-semibold">
          Question
          <select
            value={choice}
            onChange={(e) => setChoice(e.target.value as QuestionType)}
            className="rounded border border-rule bg-paper px-2.5 py-1.5 font-normal"
          >
            {Object.entries(QUESTIONS).map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <button
          type="submit"
          disabled={brief.isFetching}
          className="rounded border border-navy bg-navy px-3 py-1.5 text-sm font-semibold text-paper disabled:opacity-60"
        >
          Write the brief
        </button>
      </form>
      {asked === null ? (
        <p className="mt-3 text-sm text-muted">
          The Facility Investigation agent reads this facility's score, drivers, citations and penalties and writes a
          brief that cites each record. A brief already prepared returns at once; a new one takes up to a minute.
        </p>
      ) : brief.isFetching ? (
        <Writing
          title={`Writing the brief: ${QUESTIONS[asked].toLowerCase()}`}
          note="A new brief takes up to a minute."
        />
      ) : brief.error ? (
        <AgentError error={brief.error} what="the brief" answers="briefs" onRetry={() => void brief.refetch()} />
      ) : (
        brief.data && <Brief b={brief.data} />
      )}
    </Section>
  )
}

function Brief({ b }: { b: Schemas["FacilityBrief"] }) {
  return (
    <article className="mt-4">
      {b.fallback && <TemplateNote />}
      <p className="font-serif text-sm leading-relaxed">{b.summary}</p>
      {b.sections.map((s) => (
        <section key={s.title} className="mt-4">
          <h3 className="text-sm font-bold">{s.title}</h3>
          <p className="mt-1 font-serif text-sm leading-relaxed">{s.body}</p>
          <Cites ids={s.evidence_ids} label={chipLabel} />
        </section>
      ))}
      <p className="mt-4 border-t border-rule-soft pt-2 text-sm text-muted">
        {b.caveat} {QUESTIONS[b.question_type]}, from CMS data as of {fmtMonth(b.data_as_of.score_month)}, model
        version {b.data_as_of.model_version}.
      </p>
    </article>
  )
}

/** A chip's short name (its preview reads the record's own line from the page): the kind for the one score and
 * chain, direction and rank for a driver, else the id without kind and CCN. */
const chipLabel = (id: string) => {
  const kind = id.split(":")[0]
  return kind === "score" || kind === "chain" ? kind : kind === "reason" ? reasonLabel(id) : shortId(id)
}

/** reason:<ccn>:<v>:raises:1 as "raises #1". */
function reasonLabel(id: string) {
  const [, , , direction, rank] = id.split(":")
  return `${direction} #${rank}`
}
