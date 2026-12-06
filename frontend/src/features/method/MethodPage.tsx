import { PageHead, Panel } from "@/components/ui"

const SOURCES = [
  ["CMS Provider Information", "Ownership, chain, beds"],
  ["CMS Health Deficiencies", "Survey citations, scope and severity, dates"],
  ["CMS Inspection Dates", "Standard surveys and complaint investigations"],
  ["CMS Penalties", "Civil money penalties and payment denials"],
  ["CMS Payroll-Based Journal", "Daily nurse staffing hours"],
  ["CMS Quality Measures", "Resident outcome measures"],
  ["U.S. Census Bureau boundaries", "State shapes on the risk maps, via the open-source us-atlas package"],
] as const

const prose = "text-[0.9375rem] leading-[1.65]"

/** What the score is built from, what it means, and what it does not mean (the prototype's text, with the star-rating sentence corrected to match the model). */
export function MethodPage() {
  return (
    <>
      <PageHead title="Methodology" sub="What the score is built from, what it means, and what it does not mean." />
      <div className="grid items-start gap-[18px] lg:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
        <div className="grid gap-[18px]">
          <Panel title="What the score is" i={1}>
            <p className={prose}>
              For every U.S. nursing home, the model estimates the probability of a serious health inspection citation,
              CMS scope and severity G to L, within the next 12 months. Scores refresh monthly from public CMS data and
              roll up to chains and books. The overall and health-inspection
              star ratings are never used as inputs; the staffing and quality-measure ratings are.
            </p>
          </Panel>
          <Panel title="What the score is not" i={2}>
            <ul className={`${prose} list-disc pl-5 leading-[1.7]`}>
              <li>It is not a prediction of an insurance claim. It predicts a regulatory event, not a loss.</li>
              <li>A low score does not mean care is good; it means a serious citation is less likely.</li>
              <li>It is not endorsed by CMS and does not replace the underwriter's judgement.</li>
            </ul>
          </Panel>
        </div>
        <Panel title="Data sources" i={3}>
          <dl>
            {SOURCES.map(([name, what]) => (
              <div key={name} className="border-b border-rule-soft py-3 first:pt-0 last:border-b-0 last:pb-0">
                <dt className="font-bold">{name}</dt>
                <dd className="text-[0.84375rem] text-muted">{what}</dd>
              </div>
            ))}
          </dl>
        </Panel>
      </div>
    </>
  )
}
