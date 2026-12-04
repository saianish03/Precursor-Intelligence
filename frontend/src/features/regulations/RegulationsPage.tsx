import { useMemo, useState } from "react"
import { useSearchParams } from "react-router"
import type { Schemas } from "@/api/client"
import { useEvidenceSearch } from "@/api/queries"
import { AgentError, Cites, Writing } from "@/components/agent"
import { EvidenceProvider, MarkBar, useRecord } from "@/components/evidence"
import { PageTitle, Section } from "@/components/ui"
import { fmtMonth } from "@/lib/format"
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
      <PageTitle title="Regulations">
        Ask what the CMS nursing-home requirements say about a question or a claim. The answer quotes CMS's
        deficiency-tag descriptions word for word, or says they don't answer it.
      </PageTitle>
      <form
        role="search"
        className="grid max-w-2xl gap-2"
        onSubmit={(e) => {
          e.preventDefault()
          ask(draft)
        }}
      >
        <label className="grid gap-1 text-sm font-semibold">
          Question or claim
          <textarea
            name="q"
            rows={2}
            maxLength={MAX}
            required
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault()
                e.currentTarget.form?.requestSubmit()
              }
            }}
            className="rounded border border-rule bg-paper px-2.5 py-1.5 font-normal"
          />
        </label>
        <span>
          <button
            type="submit"
            disabled={search.isFetching}
            className="rounded border border-navy bg-navy px-3 py-1.5 text-sm font-semibold text-paper disabled:opacity-60"
          >
            Search the requirements
          </button>
        </span>
      </form>
      <div className="mt-3 max-w-2xl text-sm">
        <p className="text-muted">Or try one:</p>
        <ul className="mt-1 grid gap-1">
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
      </div>
      {asked !== null && (
        <Section title="Answer" note="AI, quoting the CMS requirements" className="mt-8">
          {search.isFetching ? (
            <Writing title="Searching the requirements" note="A new search takes up to half a minute." />
          ) : search.error ? (
            <AgentError error={search.error} what="the answer" answers="searches" onRetry={() => void search.refetch()} />
          ) : (
            search.data && <Found a={search.data} />
          )}
        </Section>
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
        <p className="text-sm text-muted">Asked: “{a.question}”</p>
        {a.abstained ? (
          <div className="mt-3 max-w-prose text-sm">
            <p className="font-semibold">The requirements don't answer this.</p>
            {a.abstain_reason && <p className="mt-1">{a.abstain_reason}</p>}
            <p className="mt-1 text-muted">
              The search answers only what CMS's requirements say. It doesn't predict, price or decide.
            </p>
          </div>
        ) : (
          <div className="mt-3 grid gap-x-10 gap-y-6 lg:grid-cols-2">
            <div>
              <h3 className="mb-1 text-sm font-bold">What CMS says</h3>
              <ul className="grid gap-3">
                {quotes.map((q) => (
                  <Quote key={q.evidence_id} q={q} />
                ))}
              </ul>
            </div>
            <div>
              {a.fallback ? (
                <div className="text-sm">
                  <p className="inline-block rounded-sm bg-attn-tint px-2 py-0.5 font-semibold text-attn">
                    Built from the search alone
                  </p>
                  <p className="mt-1 text-muted">
                    The AI's reading didn't pass the checks, so these are the closest passages, quoted whole, with no
                    claims drawn from them.
                  </p>
                </div>
              ) : (
                <>
                  <h3 className="mb-1 text-sm font-bold">What it says, in plain words</h3>
                  <ul className="grid gap-3">
                    {claims.map((c) => (
                      <li key={c.claim}>
                        <p className="font-serif text-sm leading-relaxed">{c.claim}</p>
                        <Cites ids={c.evidence_ids} label={passageLabel} />
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </div>
          </div>
        )}
        <p className="mt-4 border-t border-rule-soft pt-2 text-sm text-muted">
          {a.caveat}
          {a.data_as_of && ` Tag descriptions as of ${fmtMonth(a.data_as_of)}.`}
        </p>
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
    <li {...props} className={props.className}>
      <blockquote className="border-l-2 border-rule pl-3 font-serif text-sm leading-relaxed">{q.text}</blockquote>
      <p className="mt-0.5 pl-3.5 text-sm text-muted">{source}</p>
    </li>
  )
}
