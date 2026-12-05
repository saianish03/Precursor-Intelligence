import { useEffect, useState } from "react"
import { ApiError } from "@/api/client"
import { EvidenceChip, shortId } from "@/components/evidence"
import { ErrorPanel, Skeleton } from "@/components/states"
import { cn, fmtWait } from "@/lib/format"

/** Citations shown before "n more", everywhere a list of them can run long: one driver can count 19 surveys. */
export const FIRST_CITED = 3

/** The citations shown before "n more" (all once asked): never a "1 more" that stands in for the one chip it hides. */
export const firstCited = <T,>(items: T[], all: boolean) =>
  all || items.length <= FIRST_CITED + 1 ? items : items.slice(0, FIRST_CITED)

/** An agent's answer on its way: what is being written, the seconds so far, and a skeleton of the prose. */
export function Writing({ title, note }: { title: string; note: string }) {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const t = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(t)
  }, [])
  return (
    <div className="mt-4">
      <p role="status" className="text-sm font-semibold">
        {title}
      </p>
      <p className="mt-1 text-sm text-muted">
        {/* not announced: a screen reader would read out every second */}
        <span aria-hidden>{seconds} s. </span>
        {note}
      </p>
      <div aria-hidden className="mt-3 grid gap-2">
        {["w-full", "w-11/12", "w-4/5", "w-full", "w-2/3"].map((w, i) => (
          <Skeleton key={i} className={cn("h-3.5", w)} />
        ))}
      </div>
    </div>
  )
}

/**
 * An agent call that failed. The daily cap is a normal state, not a failure (PRODUCT.md): it says when the cap lifts,
 * with no retry. `what` is the answer ("the brief"), `answers` its plural ("briefs").
 */
export function AgentError({
  error,
  what,
  answers,
  onRetry,
}: {
  error: unknown
  what: string
  answers: string
  onRetry: () => void
}) {
  if (error instanceof ApiError && error.status === 429)
    return (
      <div role="status" className="mt-4 rounded border border-attn/40 bg-attn-tint p-3 text-sm">
        <p className="font-semibold text-attn">No more AI {answers} today</p>
        <p className="mt-1">
          {error.message}
          {error.retryAfterS != null && ` That's in ${fmtWait(error.retryAfterS)}.`} The records on this page are
          unaffected.
        </p>
      </div>
    )
  return (
    <div className="mt-4">
      <ErrorPanel error={error} what={what} onRetry={onRetry} />
    </div>
  )
}

/** Marks an answer the fallback template wrote: a normal state, shown as what it is. */
export function TemplateNote() {
  return (
    <div className="mb-3 text-sm">
      <p className="inline-block rounded-sm bg-attn-tint px-2 py-0.5 font-semibold text-attn">
        Written by the fixed template
      </p>
      <p className="mt-1 text-muted">
        The AI's answer didn't pass the checks, so this is the template's: the same records in fixed sentences.
      </p>
    </div>
  )
}

/** An answer's citations as chips: the first few, and the rest on request. */
export function Cites({ ids, label = shortId }: { ids: string[]; label?: (id: string) => string }) {
  const [all, setAll] = useState(false)
  if (!ids.length) return null
  const shown = firstCited(ids, all)
  return (
    <p className="mt-1.5 flex flex-wrap items-center gap-1.5 text-sm">
      {shown.map((id) => (
        <EvidenceChip key={id} id={id} label={label(id)} />
      ))}
      {ids.length > shown.length && (
        <button type="button" onClick={() => setAll(true)} className="font-semibold text-link hover:underline">
          {ids.length - shown.length} more
        </button>
      )}
    </p>
  )
}

// One evidence ID, of the kinds the agents' tools give (score:145584:2026-11, ops:drift:2026-11, chain:311:2026-11...)
const ID = String.raw`(?:brief|chain|citation|ops|passage|penalty|portfolio|reason|score):[^\s,;()\[\]【】]+`
// Brackets that hold only evidence IDs: the model sometimes writes them into its prose, in ( ), [ ] or gpt-oss's own
// 【 】, and the chips show them already
const CITED_IDS = new RegExp(String.raw`\s*[(\[【]\s*${ID}(?:\s*[,;]\s*${ID})*\s*[)\]】]`, "g")

/**
 * The answer as it is shown, never as it is stored or checked. gpt-oss puts a narrow no-break space (U+202F) between
 * a number and its word ("24 months", "scope G"), which at this size reads as no space at all, so it shows a normal
 * one; and it drops bracketed evidence IDs, which the answer's chips already show.
 */
export const readable = (text: string) => text.replace(/\u202F/g, " ").replace(CITED_IDS, "")

/** One paragraph of an agent's prose, its own line breaks kept: an answer can be a list of "- " lines. */
export function AnswerText({ text, className }: { text: string; className?: string }) {
  return <p className={cn("font-serif text-sm leading-relaxed whitespace-pre-line", className)}>{readable(text)}</p>
}

/** An answer's prose in the agent's type: its summary and its sections, each followed by the records it cites. */
export function Prose({
  summary,
  evidenceIds,
  sections,
  label,
}: {
  summary: string
  evidenceIds: string[]
  sections: { title: string; body: string; evidence_ids: string[] }[]
  label?: (id: string) => string
}) {
  return (
    <>
      <AnswerText text={summary} />
      <Cites ids={evidenceIds} label={label} />
      {sections.map((s) => (
        <section key={s.title} className="mt-4">
          <h3 className="text-sm font-bold">{s.title}</h3>
          <AnswerText text={s.body} className="mt-1" />
          <Cites ids={s.evidence_ids} label={label} />
        </section>
      ))}
    </>
  )
}
