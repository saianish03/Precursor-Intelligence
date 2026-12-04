import { useEffect, useState, type ReactNode, type RefObject } from "react"
import type { Schemas } from "@/api/client"
import { usePublicSummary } from "@/api/queries"
import { LogoMark } from "@/app/Wordmark"
import { Skeleton } from "@/components/states"
import { decileColor } from "@/components/ui"
import { cn, decileLabel, fmtDate, fmtInt, fmtMonth, fmtP, fmtPct } from "@/lib/format"

type Summary = Schemas["PublicSummary"]

/** The simple rules the model is tested against (ml configs), in words an underwriter uses. */
const BASELINES: Record<string, string> = {
  severity_24m: "Severity of the last 24 months' citations",
  star_rating: "CMS star rating",
  prior_gplus_rule: "Any G to L citation before",
}

const pct = (p: number) => `${Math.round(p * 100)}%`
/** A figure that can be followed to its record: the citation blue rule, as an underline. */
const followed = "underline decoration-link/60 decoration-1 underline-offset-4 hover:decoration-link hover:decoration-2"
const page = "mx-auto w-full max-w-[1312px] px-4 md:px-16"

/**
 * The signed-out page (the landing brief in .impeccable/surfaces/): one true sentence about the month whose figures
 * open the record they rest on, then what a score shows, what is estimated and how it is tested, then sign-in.
 * Aggregates only, from the open public summary; without it the page still pitches and signs in.
 */
export function Landing({
  heroButton,
  closeButton,
  signInProblem,
}: {
  heroButton: RefObject<HTMLDivElement | null>
  closeButton: RefObject<HTMLDivElement | null>
  signInProblem: ReactNode
}) {
  const summary = usePublicSummary()
  const s = summary.data
  const [marked, setMarked] = useState<number | null>(1)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setMarked(null)
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])
  return (
    <div className="min-h-dvh bg-ground">
      <header className="bg-navy text-paper">
        <div className={cn(page, "flex items-center justify-between gap-6 py-4")}>
          <a href="#top" className="flex items-center gap-3 rounded-sm text-lg">
            <LogoMark />
            <span>
              <span className="font-bold">Precursor</span> Intelligence
            </span>
          </a>
          <nav aria-label="On this page" className="flex items-center gap-7">
            <a href="#score" className="hidden text-rail-text hover:text-paper md:inline">
              What a score shows
            </a>
            <a href="#tested" className="hidden text-rail-text hover:text-paper md:inline">
              How it's tested
            </a>
            <a href="#sign-in" className="rounded border border-paper/40 px-3.5 py-1.5 font-semibold hover:border-paper">
              Sign in
            </a>
          </nav>
        </div>
      </header>

      <main id="top">
        <section
          aria-labelledby="claim"
          className={cn(page, "grid gap-10 pt-10 pb-6 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] lg:gap-16 lg:pt-10")}
        >
          <div className="min-w-0">
            <Claim s={s} loading={summary.isPending} marked={marked} onMark={setMarked} />
            <p className="mt-6 max-w-[42rem] text-[1.0625rem] leading-relaxed text-muted">
              {s && (
                <span className="font-semibold text-ink">
                  From the {fmtMonth(s.data_as_of.score_month)} scores, model version {s.data_as_of.model_version}.{" "}
                </span>
              )}
              Precursor scores every CMS-certified nursing home each month, explains each score, and cites the
              inspections and penalties behind it, so an underwriter can check every figure before relying on it.
            </p>
            <div id="sign-in" className="mt-7 scroll-mt-6">
              <div ref={heroButton} className="min-h-11" />
              <p className="mt-2 text-sm text-muted">
                Access is limited to approved insurer accounts. Ask the Precursor team to add your email.
              </p>
              {signInProblem}
            </div>
            {s && <Facts s={s} />}
          </div>
          {s ? (
            <Register s={s} marked={marked} />
          ) : (
            summary.isPending && <Skeleton className="h-[26rem] w-full" />
          )}
        </section>

        <Part id="score" title="What a score shows">
          <p className="max-w-[42rem] text-muted">
            Each facility's page puts the estimate next to the records it comes from, and every record can be opened.
            Search every scored home by name, city or CCN, or paste a book of up to 500 CCNs and see it ranked.
          </p>
          <dl className="mt-6 border-t border-ink">
            <Term t="The probability" fields={["Probability", "Tenth", "Percentile", "Model version", "Record"]}>
              A calibrated chance of a G to L citation in the next 12 months, with its tenth and percentile of the
              month.
              {s && (
                <>
                  {" "}
                  On the held-out month, predicted and observed rates differed by{" "}
                  <a href="#calibration" className={followed}>
                    {(s.evaluation.ece * 100).toFixed(1)} percentage points
                  </a>{" "}
                  on average.
                </>
              )}
            </Term>
            <Term t="What moves it" fields={["Factor", "Value", "Raises or lowers", "Contribution to the log-odds"]}>
              The factors that raise and lower the estimate, ranked by how far they move it, such as complaint surveys
              with citations or earlier harm-level findings. Associations the model learned, not causes.
            </Term>
            <Term
              t="The records behind it"
              fields={["Survey date", "F-tag", "Category", "Severity", "Survey", "Corrected", "Record"]}
            >
              The facility's last 36 months of CMS citations, and its fines and payment denials, each with its CMS
              record ID.
            </Term>
            <Term t="A brief that cites them" fields={["Summary", "Recent citations", "Penalties", "What to look at"]}>
              An AI analyst writes the facility's brief. Every sentence cites a record on the page, and the answer is
              checked against those records before it is shown; when a check fails, a fixed template answers and says
              so.
            </Term>
          </dl>
        </Part>

        <Part id="estimated" title="What is estimated">
          <div className="grid gap-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-16">
            <div className="max-w-[36rem] text-muted">
              <p>
                CMS inspectors grade every deficiency on a scope and severity grid, A to L. Precursor estimates the chance
                of a serious health citation, <span className="font-semibold text-ink">G to L</span>: a resident was
                actually harmed or put in immediate jeopardy, within the 12 months after the month's data.
              </p>
              <p className="mt-4">
                A probability is an estimate, not a forecast that a citation will happen, and it never uses star
                ratings as an input.
              </p>
            </div>
            <SeverityTable />
          </div>
        </Part>

        {s && (
          <Part id="tested" title="How it's tested">
            <Tested s={s} />
          </Part>
        )}

        <Part id="get-access" title="See this month's scores">
          <p className="max-w-[42rem] text-muted">
            Sign in with the Google account your insurer uses. Access is limited to approved accounts; ask the
            Precursor team to add your email, then sign in with it.
          </p>
          <div ref={closeButton} className="mt-6 min-h-11" />
        </Part>
      </main>

      <footer className="border-t border-rule">
        <div className={cn(page, "flex flex-wrap justify-between gap-x-10 gap-y-2 py-6 text-sm text-muted")}>
          <p className="max-w-[44rem]">
            Built on public data from the CMS Provider Data Catalog. Scores are statistical estimates, not findings
            about any facility, and are not endorsed by CMS.
          </p>
          {s && (
            <p>
              Data as of {fmtMonth(s.data_as_of.score_month)}, model version {s.data_as_of.model_version}, scored{" "}
              {fmtDate(s.scored_at)}.
            </p>
          )}
        </div>
      </footer>
    </div>
  )
}

function Claim({
  s,
  loading,
  marked,
  onMark,
}: {
  s: Summary | undefined
  loading: boolean
  marked: number | null
  onMark: (d: number) => void
}) {
  const h1 = "text-[clamp(1.875rem,3.2vw,2.875rem)] leading-[1.15] font-bold tracking-[-0.022em] text-balance"
  const top = s?.deciles.find((d) => d.risk_decile === 1)
  const least = s?.deciles.find((d) => d.risk_decile === 10)
  const pitch = "Every U.S. nursing home's chance of a serious CMS citation within a year, with the records behind it."
  if (!s || !top || !least)
    return loading ? (
      // the page always has its heading; the figures' skeleton is only for sighted readers
      <div className="grid gap-3">
        <h1 id="claim" className="sr-only">
          {pitch}
        </h1>
        <Skeleton className="h-12 w-full" />
        <Skeleton className="h-12 w-11/12" />
        <Skeleton className="h-12 w-3/4" />
      </div>
    ) : (
      // the summary couldn't be read: the pitch stands without its figures
      <h1 id="claim" className={h1}>
        {pitch}
      </h1>
    )
  return (
    <h1 id="claim" className={h1}>
      The riskiest tenth of U.S. nursing homes averages a <span className="text-risk">{pct(top.mean_p)}</span> chance{" "}
      <TenthChip d={1} marked={marked} onMark={onMark} /> of a serious CMS citation within a year. The least risky
      tenth averages{" "}
      <span className="whitespace-nowrap">
        {pct(least.mean_p)} <TenthChip d={10} marked={marked} onMark={onMark} />.
      </span>
    </h1>
  )
}

/** A citation chip for one tenth: activating it marks that tenth's row in the register beside the claim. */
function TenthChip({ d, marked, onMark }: { d: number; marked: number | null; onMark: (d: number) => void }) {
  const on = marked === d
  return (
    <button
      type="button"
      aria-pressed={on}
      aria-controls={`tenth-${d}`}
      onClick={() => {
        onMark(d)
        // phones: the register sits below the claim
        document.getElementById(`tenth-${d}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" })
      }}
      className={cn(
        "rounded-sm px-2 py-0.5 align-[0.3em] font-sans text-[1rem] leading-normal font-semibold tracking-normal whitespace-nowrap tabular-nums",
        "transition-colors duration-200 motion-reduce:transition-none",
        on ? "bg-mark text-ink outline-1 outline-mark-edge" : "bg-link-tint text-link hover:underline",
      )}
    >
      tenth {d}
    </button>
  )
}

function Facts({ s }: { s: Summary }) {
  const e = s.evaluation
  const test = e.test_months[0] ? fmtMonth(e.test_months[0]) : "the held-out month"
  return (
    <dl className="mt-8 grid gap-6 border-t border-ink pt-4 sm:grid-cols-3">
      <Fact v={fmtPct(e.ranking.precision_at_10, 0)} href="#tested">
        of the riskiest tenth cited within a year, on {test}, a month the model never saw
      </Fact>
      <Fact v={`${e.ranking.lift_at_10.toFixed(1)}×`} href="#tested">
        the {fmtPct(e.ranking.base_rate)} base rate of that month
      </Fact>
      <Fact v={fmtInt(s.n_facilities)} href="#register">
        homes scored for {fmtMonth(s.data_as_of.score_month)}
      </Fact>
    </dl>
  )
}

function Fact({ v, href, children }: { v: string; href: string; children: ReactNode }) {
  return (
    <div>
      <dt className="text-xl font-bold">
        <a href={href} className={followed}>
          {v}
        </a>
      </dt>
      <dd className="mt-1 text-sm text-muted">{children}</dd>
    </div>
  )
}

/** The month's register by tenth, on a fixed 0 to 1 scale with the held-out base rate marked; one row can be marked. */
function Register({ s, marked }: { s: Summary; marked: number | null }) {
  const base = s.evaluation.ranking.base_rate
  const row = s.deciles.find((d) => d.risk_decile === marked)
  return (
    <figure id="register" className="scroll-mt-6 self-start rounded border border-rule bg-paper p-5">
      <figcaption className="flex flex-wrap items-baseline justify-between gap-x-3 border-b border-ink pb-1.5">
        <span className="font-bold">Average probability by tenth</span>
        <span className="text-sm text-muted">{fmtMonth(s.data_as_of.score_month)}, on a 0 to 1 scale</span>
      </figcaption>
      <table className="mt-1 w-full text-sm">
        <thead className="sr-only">
          <tr>
            <th>Tenth</th>
            <th>Homes</th>
            <th>Average probability</th>
          </tr>
        </thead>
        <tbody>
          {s.deciles.map((d) => {
            const on = d.risk_decile === marked
            return (
              <tr
                key={d.risk_decile}
                id={`tenth-${d.risk_decile}`}
                className={cn(
                  "border-b border-rule-soft transition-colors duration-200 motion-reduce:transition-none",
                  on && "bg-mark outline-2 -outline-offset-2 outline-mark-edge",
                )}
              >
                <th scope="row" className="py-1.5 pl-1.5 text-left font-normal whitespace-nowrap">
                  {decileLabel(d.risk_decile)}
                </th>
                <td className="px-2 py-1.5 text-right text-muted">{fmtInt(d.n)}</td>
                <td className="w-[45%] py-1.5">
                  <span aria-hidden className="relative block h-2 bg-rule-soft">
                    <span className="absolute inset-y-0 left-0" style={{ width: `${d.mean_p * 100}%`, background: decileColor(d.risk_decile) }} />
                    <span className="absolute -inset-y-1 border-l border-dashed border-ink" style={{ left: `${base * 100}%` }} />
                  </span>
                </td>
                <td className="py-1.5 pr-1.5 pl-3 text-right font-semibold">{fmtP(d.mean_p)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p role="status" className="mt-3 min-h-[2.9em] text-sm font-semibold sm:min-h-[1.45em]">
        {row && `Marked: ${decileLabel(row.risk_decile).toLowerCase()}, average ${fmtP(row.mean_p)} across ${fmtInt(row.n)} homes.`}
      </p>
      <p className="mt-1 text-sm text-muted">
        Dashed: the {fmtPct(base)} base rate of the held-out month. Model version {s.data_as_of.model_version}, scored{" "}
        {fmtDate(s.scored_at)}. A model estimate, not a prediction that a citation will occur.
      </p>
    </figure>
  )
}

function Part({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className={cn(page, "scroll-mt-6 pt-6 pb-14")}>
      <h2 id={`${id}-title`} className="mb-6 border-b border-ink pb-2 text-xl font-bold">
        {title}
      </h2>
      {children}
    </section>
  )
}

/** One part of a facility's record: what it is, then the field names its page shows (no values: no facility). */
function Term({ t, fields, children }: { t: string; fields: string[]; children: ReactNode }) {
  return (
    <div className="grid gap-x-10 gap-y-1.5 border-b border-rule-soft py-4 md:grid-cols-[15rem_minmax(0,1fr)]">
      <dt className="font-bold">{t}</dt>
      <dd>
        <p className="max-w-[48rem] text-muted">{children}</p>
        <p className="mt-2 flex flex-wrap gap-1.5 text-sm font-semibold text-muted">
          <span className="sr-only">Its fields: </span>
          {/* each label in its own hairline, so a wrapped line never starts with a stray divider */}
          {fields.map((f) => (
            <span key={f} className="rounded-sm border border-rule px-1.5">
              {f}
            </span>
          ))}
        </p>
      </dd>
    </div>
  )
}

const SEVERITY: [string, string[]][] = [
  ["Immediate jeopardy", ["J", "K", "L"]],
  ["Actual harm", ["G", "H", "I"]],
  ["No actual harm, more than minimal", ["D", "E", "F"]],
  ["Potential for minimal harm", ["A", "B", "C"]],
]

function SeverityTable() {
  return (
    <table className="w-full max-w-[40rem] border-separate border-spacing-1 text-sm">
      <caption className="mb-1 text-left text-muted">
        The CMS scope and severity grid. <span className="font-semibold text-ink">G to L</span>, in oxblood, is what
        Precursor estimates.
      </caption>
      <thead>
        <tr>
          <th scope="col" className="sr-only">
            Severity
          </th>
          {["Isolated", "Pattern", "Widespread"].map((c) => (
            <th key={c} scope="col" className="pb-1 font-semibold text-muted">
              {c}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {SEVERITY.map(([level, letters], i) => (
          <tr key={level}>
            <th scope="row" className="pr-3 text-left font-normal">
              {level}
            </th>
            {letters.map((l) => (
              <td
                key={l}
                className={cn(
                  "h-12 w-1/5 rounded-sm text-center text-base font-bold",
                  i < 2 ? "bg-risk text-paper" : "bg-sev-low text-ink",
                )}
              >
                {l}
                <span className="sr-only">{i < 2 ? ", estimated" : ", not estimated"}</span>
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Tested({ s }: { s: Summary }) {
  const e = s.evaluation
  const test = e.test_months.map((m) => fmtMonth(m)).join(", ")
  const rows = [
    { name: "Precursor's model", v: e.ranking.pr_auc, model: true },
    ...Object.entries(e.baselines)
      .sort(([, a], [, b]) => b - a)
      .map(([k, v]) => ({ name: BASELINES[k] ?? k.replace(/_/g, " "), v, model: false })),
  ]
  return (
    <div className="grid gap-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-16">
      <div className="max-w-[36rem] text-muted">
        <p>
          The model learns from earlier months, then is tested on {test}, a month it never saw:{" "}
          {fmtInt(e.rows)} homes, {fmtInt(e.positives)} of them with a G to L citation in the 12 months after.
        </p>
        <p className="mt-4">
          It ranked those homes better than every simple rule an underwriter might use. The measure is PR-AUC: how well
          a ranking puts the homes that were cited ahead of those that weren't. A random ranking scores the base rate,{" "}
          {fmtP(e.ranking.base_rate)}.
        </p>
      </div>
      <figure>
        <figcaption className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3 border-b border-ink pb-1.5">
          <span className="font-bold">Ranking on {test}, PR-AUC</span>
          <span className="text-sm text-muted">0 to 1; dashed: random</span>
        </figcaption>
        <table className="w-full text-sm">
          <thead className="sr-only">
            <tr>
              <th>Ranking</th>
              <th>PR-AUC</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name} className="border-b border-rule-soft">
                <th scope="row" className={cn("py-2 pr-4 text-left", r.model ? "font-bold" : "font-normal")}>
                  {r.name}
                </th>
                <td className="w-[42%] py-2 md:w-1/2">
                  <span aria-hidden className="relative block h-2.5 bg-rule-soft">
                    <span className={cn("absolute inset-y-0 left-0", r.model ? "bg-ink" : "bg-survey")} style={{ width: `${r.v * 100}%` }} />
                    <span className="absolute -inset-y-1 border-l border-dashed border-ink" style={{ left: `${e.ranking.base_rate * 100}%` }} />
                  </span>
                </td>
                <td className={cn("py-2 pl-3 text-right", r.model && "font-bold")}>{fmtP(r.v)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-2 text-sm text-muted">
          The model's PR-AUC, with its 95% interval: {fmtP(e.pr_auc_interval.ci_low)} to {fmtP(e.pr_auc_interval.ci_high)}.
        </p>
        <p id="calibration" className="mt-4 scroll-mt-6 border-t border-rule-soft pt-3 text-sm">
          <span className="font-semibold">Calibration.</span>{" "}
          <span className="text-muted">
            Its probabilities are close to what happened: on {test}, predicted and observed rates differed by{" "}
            {(e.ece * 100).toFixed(1)} percentage points on average (expected calibration error {e.ece.toFixed(3)}).
          </span>
        </p>
      </figure>
    </div>
  )
}
