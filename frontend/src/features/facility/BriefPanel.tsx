import { useEffect, useState } from "react"
import { ApiError, type Schemas } from "@/api/client"
import { type QuestionType, useBrief } from "@/api/queries"
import { EvidenceChip, shortId } from "@/components/evidence"
import { ErrorPanel, Skeleton } from "@/components/states"
import { Section } from "@/components/ui"
import { cn, fmtMonth, fmtWait } from "@/lib/format"
import { FIRST_CITED } from "./driverRecords"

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
        <Writing question={asked} />
      ) : brief.error ? (
        <BriefError error={brief.error} onRetry={() => void brief.refetch()} />
      ) : (
        brief.data && <Brief b={brief.data} />
      )}
    </Section>
  )
}

function Writing({ question }: { question: QuestionType }) {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const t = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(t)
  }, [])
  return (
    <div className="mt-4">
      <p role="status" className="text-sm font-semibold">
        Writing the brief: {QUESTIONS[question].toLowerCase()}
      </p>
      <p className="mt-1 text-sm text-muted">
        {/* not announced: a screen reader would read out every second */}
        <span aria-hidden>{seconds} s. </span>A new brief takes up to a minute.
      </p>
      <div aria-hidden className="mt-3 grid gap-2">
        {["w-full", "w-11/12", "w-4/5", "w-full", "w-2/3"].map((w, i) => (
          <Skeleton key={i} className={cn("h-3.5", w)} />
        ))}
      </div>
    </div>
  )
}

function BriefError({ error, onRetry }: { error: unknown; onRetry: () => void }) {
  if (error instanceof ApiError && error.status === 429)
    // the daily cap is a normal state, not a failure (PRODUCT.md): say when it lifts, no retry button
    return (
      <div role="status" className="mt-4 rounded border border-attn/40 bg-attn-tint p-3 text-sm">
        <p className="font-semibold text-attn">No more AI briefs today</p>
        <p className="mt-1">
          {error.message}
          {error.retryAfterS != null && ` That's in ${fmtWait(error.retryAfterS)}.`} The records on this page are
          unaffected.
        </p>
      </div>
    )
  return (
    <div className="mt-4">
      <ErrorPanel error={error} what="the brief" onRetry={onRetry} />
    </div>
  )
}

function Brief({ b }: { b: Schemas["FacilityBrief"] }) {
  return (
    <article className="mt-4">
      {b.fallback && (
        <div className="mb-3 text-sm">
          <p className="inline-block rounded-sm bg-attn-tint px-2 py-0.5 font-semibold text-attn">
            Written by the fixed template
          </p>
          <p className="mt-1 text-muted">
            The AI's answer didn't pass the checks, so this is the template's: the same records in fixed sentences.
          </p>
        </div>
      )}
      <p className="font-serif text-sm leading-relaxed">{b.summary}</p>
      {b.sections.map((s) => (
        <section key={s.title} className="mt-4">
          <h3 className="text-sm font-bold">{s.title}</h3>
          <p className="mt-1 font-serif text-sm leading-relaxed">{s.body}</p>
          <Cites ids={s.evidence_ids} />
        </section>
      ))}
      <p className="mt-4 border-t border-rule-soft pt-2 text-sm text-muted">
        {b.caveat} {QUESTIONS[b.question_type]}, from CMS data as of {fmtMonth(b.data_as_of.score_month)}, model
        version {b.data_as_of.model_version}.
      </p>
    </article>
  )
}

function Cites({ ids }: { ids: string[] }) {
  const [all, setAll] = useState(false)
  if (!ids.length) return null
  const shown = all ? ids : ids.slice(0, FIRST_CITED)
  return (
    <p className="mt-1.5 flex flex-wrap items-center gap-1.5 text-sm">
      {shown.map((id) => (
        <EvidenceChip key={id} id={id} label={chipLabel(id)} />
      ))}
      {ids.length > shown.length && (
        <button type="button" onClick={() => setAll(true)} className="font-semibold text-link hover:underline">
          {ids.length - shown.length} more
        </button>
      )}
    </p>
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
