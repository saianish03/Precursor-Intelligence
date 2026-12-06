import { useMemo, useState } from "react"
import { useSearchParams } from "react-router"
import type { Schemas } from "@/api/client"
import { useEvidenceSearch } from "@/api/queries"
import { AgentError, AnswerFoot, AnswerHeading, AnswerText, Cites, NotePill, readable, Writing } from "@/components/agent"
import { AiPanel } from "@/components/AiPanel"
import { EvidenceProvider, MarkBar, useRecord } from "@/components/evidence"
import { button, PageHead, Panel } from "@/components/ui"
import { cn, fmtMonth } from "@/lib/format"
import { passageOf } from "./links"

type Answer = Schemas["EvidenceSearchResponse"]

const MAX = 500 // the API's question limit (src/api/openapi.yaml)

/** Each one answered and cached for the demo, so it returns at once: two questions and a claim to check. */
export const EXAMPLES = [
  "What does F689 say about supervision to prevent accidents?",
  "What does F0880 require for an infection prevention and control program?",
  "A nursing home must protect each resident from abuse and neglect by anybody.",
]

const passageLabel = (id: string) => passageOf(id).tag

/**
 * Agent 2: what the CMS requirements say about one question or claim, quoted word for word. A question in the URL
 * (a link from a citation's F-tag) fills the box but isn't asked: a search that isn't cached is a live run against
 * the daily cap, so only the reader's own submit asks.
 */
export function RegulationsPage() {
  const [params, setParams] = useSearchParams()
  const [draft, setDraft] = useState(params.get("q") ?? "")
  const [asked, setAsked] = useState<string | null>(null)
  const search = useEvidenceSearch(asked)
  const ask = (question: string) => {
    const q = question.trim()
    if (!q) return
    setDraft(q)
    setParams({ q }, { replace: true })
    if (q === asked) void search.refetch()
    else setAsked(q)
  }
  return (
    <>
      <PageHead
        title="Regulations"
        sub={
          <p className="max-w-[760px] text-[0.9375rem]">
            Ask what the CMS nursing-home requirements say about a question or a claim. The answer quotes CMS's
            deficiency-tag descriptions word for word, or says they don't answer it.
          </p>
        }
      />
      <Panel>
        <form
          role="search"
          onSubmit={(e) => {
            e.preventDefault()
            ask(draft)
          }}
        >
          <label className="grid gap-1.5 text-sm font-semibold">
            Question or claim
            <textarea
              name="q"
              rows={2}
              maxLength={MAX}
              required
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                // Enter asks; Shift+Enter adds a line
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault()
                  e.currentTarget.form?.requestSubmit()
                }
              }}
              className="w-full resize-y rounded-lg border border-rule bg-paper px-3 py-2.5 text-base font-normal"
            />
          </label>
          <button
            type="submit"
            disabled={search.isFetching}
            className={cn(button("primary"), "mt-2.5")}
          >
            Search the requirements
          </button>
        </form>
        <p className="mt-3.5 text-muted">Or try one:</p>
        <ul className="mt-1.5 grid justify-items-start gap-1.5">
          {EXAMPLES.map((q) => (
            <li key={q}>
              <button
                type="button"
                disabled={search.isFetching}
                onClick={() => ask(q)}
                className="text-left font-semibold text-link hover:underline disabled:opacity-60"
              >
                {q}
              </button>
            </li>
          ))}
        </ul>
      </Panel>
      {asked !== null && (
        <AiPanel title="Answer" source="AI, quoting the CMS requirements" className="mt-[18px] animate-rise">
          {search.isFetching ? (
            <Writing title="Searching the requirements" note="A new search takes up to half a minute." />
          ) : search.error ? (
            <AgentError error={search.error} what="the answer" answers="searches" onRetry={() => void search.refetch()} />
          ) : (
            search.data && <Found a={search.data} />
          )}
        </AiPanel>
      )}
    </>
  )
}

function Found({ a }: { a: Answer }) {
  const records = useMemo(() => new Set((a.quotes ?? []).map((q) => q.evidence_id)), [a])
  const quotes = a.quotes ?? []
  const claims = a.claims ?? []
  return (
    <EvidenceProvider records={records}>
      <article>
        <p>Asked: “{a.question}”</p>
        {a.abstained ? (
          <div className="mt-2.5 grid max-w-prose gap-1.5 border-l-[3px] border-accent-amber py-1.5 pl-3.5">
            <p className="font-bold">The requirements don't answer this.</p>
            {a.abstain_reason && <p>{readable(a.abstain_reason)}</p>}
            <p className="text-muted">
              The search answers only what CMS's requirements say. It doesn't predict, price or decide.
            </p>
          </div>
        ) : (
          <div className="mt-3 grid gap-7 lg:grid-cols-2">
            <div className="min-w-0">
              <AnswerHeading>What CMS says</AnswerHeading>
              <ul className="grid gap-4">
                {quotes.map((q) => (
                  <Quote key={q.evidence_id} q={q} />
                ))}
              </ul>
            </div>
            <div className="min-w-0">
              <AnswerHeading>What it says, in plain words</AnswerHeading>
              {a.fallback ? (
                <p className="text-sm text-muted">
                  <NotePill>Built from the search alone</NotePill> The closest passages, quoted whole, with no claims drawn
                  from them. The AI's reading wasn't used this time: it didn't pass the checks or didn't finish in time.
                </p>
              ) : (
                <ul className="grid gap-3">
                  {claims.map((c) => (
                    <li key={c.claim}>
                      <AnswerText text={c.claim} />
                      <Cites ids={c.evidence_ids} label={passageLabel} />
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        )}
        <AnswerFoot>
          {a.caveat}
          {a.data_as_of && ` Tag descriptions as of ${fmtMonth(a.data_as_of)}.`}
        </AnswerFoot>
      </article>
      <MarkBar />
    </EvidenceProvider>
  )
}

function Quote({ q }: { q: Schemas["Quote"] }) {
  const { tag, month } = passageOf(q.evidence_id)
  const source = month ? `${tag}, wording of ${fmtMonth(month)}` : tag
  const props = useRecord(q.evidence_id, `${source}: ${q.text}`)
  return (
    <li {...props} className={cn("rounded-r border-l-[3px] border-ai-accent py-1 pl-4", props.className)}>
      <blockquote className="text-[1rem] leading-relaxed">
        <q>{q.text}</q>
      </blockquote>
      <p className="mt-2 font-mono text-xs text-muted">{source}</p>
    </li>
  )
}
