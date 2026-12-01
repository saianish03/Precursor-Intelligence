import { Printer } from "lucide-react"
import { useMemo, useState } from "react"
import type { Schemas } from "@/api/client"
import { EvidenceChip } from "@/components/evidence"
import { Section } from "@/components/ui"
import { caseBrief, type Clause } from "./caseSentences"
import { FIRST_CITED } from "./driverRecords"

/**
 * The facility's case in a few cited sentences, from this month's records and nothing else (no AI). It is the record
 * side of the page; an agent's brief, when it ships, sits below it as the reading of that record.
 */
export function CaseBrief({ p, className }: { p: Schemas["FacilityProfile"]; className?: string }) {
  const sentences = useMemo(() => caseBrief(p), [p])
  return (
    <Section title="Case in brief" note="from this month's records, no AI" className={className}>
      <div className="grid gap-2.5 text-sm">
        {sentences.map((s, i) => (
          <p key={i}>
            {s.lead}
            {s.clauses.map((c, j) => (
              <span key={j}>
                {j > 0 && "; "}
                <ClauseText c={c} />
              </span>
            ))}
            .
          </p>
        ))}
      </div>
      <p className="mt-3 text-sm text-muted">
        A summary of the records on this page, not the model's reasoning or a prediction.
      </p>
      <button
        type="button"
        onClick={() => window.print()}
        className="mt-2 inline-flex items-center gap-1.5 text-sm font-semibold text-link hover:underline print:hidden"
      >
        <Printer aria-hidden className="size-3.5" />
        Print or save as PDF
      </button>
    </Section>
  )
}

function ClauseText({ c }: { c: Clause }) {
  const [all, setAll] = useState(false)
  // not expanded for print: the drivers section below prints every record, and here 27 dates would bury the sentence
  const cites = all ? c.cites : c.cites.slice(0, FIRST_CITED)
  return (
    <>
      {c.text}
      {cites.map((r) => (
        <span key={r.id}>
          {" "}
          <EvidenceChip id={r.id} label={r.label} summary={r.summary} />
        </span>
      ))}
      {c.cites.length > cites.length && (
        <>
          {" "}
          <button type="button" onClick={() => setAll(true)} className="font-semibold text-link hover:underline">
            {c.cites.length - cites.length} more
          </button>
        </>
      )}
    </>
  )
}
