import { useId, useState } from "react"
import type { Schemas } from "@/api/client"
import { type QuestionType, useBrief } from "@/api/queries"
import { AgentError, AnswerFoot, AnswerHeading, AnswerText, Cites, TemplateNote, Writing } from "@/components/agent"
import { AiPanel } from "@/components/AiPanel"
import { shortId } from "@/components/evidence"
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
  const selectId = useId()
  return (
    <AiPanel
      title="Investigation brief"
      source="AI, from this page's records"
      // on paper only once there is a brief to print
      className={cn(!brief.data && "print:hidden", className)}
    >
      <form
        className="mb-3 flex flex-wrap items-center gap-2.5 print:hidden"
        onSubmit={(e) => {
          e.preventDefault()
          if (asked === choice) void brief.refetch()
          else setAsked(choice)
        }}
      >
        <label htmlFor={selectId} className="text-sm font-semibold">
          Question
        </label>
        <select
          id={selectId}
          value={choice}
          onChange={(e) => setChoice(e.target.value as QuestionType)}
          className="rounded-lg border border-rule bg-paper px-2.5 py-1.5"
        >
          {Object.entries(QUESTIONS).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
        <button type="submit" disabled={brief.isFetching} className="ai-button">
          Write the brief
        </button>
      </form>
      {asked === null ? (
        <p className="text-muted">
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
    </AiPanel>
  )
}

function Brief({ b }: { b: Schemas["FacilityBrief"] }) {
  return (
    <article>
      {b.fallback && <TemplateNote />}
      <AnswerText text={b.summary} lead />
      {b.sections.map((s) => (
        <section key={s.title}>
          <AnswerHeading>{s.title}</AnswerHeading>
          <AnswerText text={s.body} />
          <Cites ids={s.evidence_ids} label={chipLabel} />
        </section>
      ))}
      <AnswerFoot>
        {b.caveat} {QUESTIONS[b.question_type]}, from CMS data as of {fmtMonth(b.data_as_of.score_month)}, model
        version {b.data_as_of.model_version}.
      </AnswerFoot>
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
