import { useEffect, useState, type ReactNode } from "react"
import { ApiError } from "@/api/client"
import { EvidenceChip, shortId } from "@/components/evidence"
import { ErrorPanel } from "@/components/states"
import { cn, fmtWait } from "@/lib/format"

/** Citations shown before "n more", everywhere a list of them can run long: one driver can count 19 surveys. */
export const FIRST_CITED = 3

/** The citations shown before "n more" (all once asked): never a "1 more" that stands in for the one chip it hides. */
export const firstCited = <T,>(items: T[], all: boolean) =>
  all || items.length <= FIRST_CITED + 1 ? items : items.slice(0, FIRST_CITED)

/**
 * An agent's answer on its way, inside its AiPanel: what is being written (with a blinking cursor), the seconds so far,
 * and five lines that shimmer in light blue where the prose will be. The cursor and the shimmer stop under reduced
 * motion (styles/index.css).
 */
export function Writing({ title, note }: { title: string; note: string }) {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const t = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(t)
  }, [])
  return (
    <div className="grid gap-2">
      <p role="status" className="ai-cursor font-bold text-ink">
        {title}
      </p>
      <p className="text-sm text-muted">
        {/* not announced: a screen reader would read out every second */}
        <span aria-hidden>{seconds} s. </span>
        {note}
      </p>
      {["w-full", "w-[92%]", "w-[85%]", "w-[95%]", "w-[60%]"].map((w, i) => (
        <span key={i} aria-hidden className={cn("ai-skeleton block", w)} />
      ))}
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
      <div role="status" className="rounded border border-attn/40 bg-attn-tint p-3 text-sm">
        <p className="font-semibold text-attn">No more AI {answers} today</p>
        <p className="mt-1">
          {error.message}
          {error.retryAfterS != null && ` That's in ${fmtWait(error.retryAfterS)}.`} The records on this page are
          unaffected.
        </p>
      </div>
    )
  return <ErrorPanel error={error} what={what} onRetry={onRetry} />
}

/** A small amber label at the start of a note: "Written by the fixed template", "Not checked." */
export function NotePill({ children }: { children: ReactNode }) {
  return (
    <span className="mr-1.5 inline-block rounded-full border border-attn/40 bg-attn-tint px-2 py-px text-[0.71875rem] font-semibold whitespace-nowrap text-attn">
      {children}
    </span>
  )
}

/** Marks an answer the fallback template wrote: a normal state, shown as what it is. */
export function TemplateNote() {
  return (
    <p className="mb-2.5 text-sm text-muted">
      <NotePill>Written by the fixed template</NotePill>{" "}
      The records in fixed sentences, with nothing added. The AI's answer wasn't used this time: it didn't pass the
      checks or didn't finish in time.
    </p>
  )
}

/** The line under an answer: its caveat, and the month and model it is from. */
export function AnswerFoot({ children }: { children: ReactNode }) {
  return <p className="mt-3.5 border-t border-rule-soft pt-2.5 text-[0.78125rem] text-muted">{children}</p>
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

/**
 * One paragraph of an agent's prose in Merriweather, its own line breaks kept: an answer can be a list of "- " lines.
 * `lead` is the answer's summary, a step larger.
 */
export function AnswerText({ text, lead, className }: { text: string; lead?: boolean; className?: string }) {
  return (
    <p
      className={cn(
        "font-serif leading-[1.7] whitespace-pre-line",
        lead ? "text-[0.96875rem]" : "text-[0.90625rem]",
        className,
      )}
    >
      {readable(text)}
    </p>
  )
}

/** A section title inside an answer. */
export function AnswerHeading({ children }: { children: ReactNode }) {
  return <h3 className="mt-3.5 mb-1.5 text-base font-bold">{children}</h3>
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
      <AnswerText text={summary} lead />
      <Cites ids={evidenceIds} label={label} />
      {sections.map((s) => (
        <section key={s.title}>
          <AnswerHeading>{s.title}</AnswerHeading>
          <AnswerText text={s.body} />
          <Cites ids={s.evidence_ids} label={label} />
        </section>
      ))}
    </>
  )
}
