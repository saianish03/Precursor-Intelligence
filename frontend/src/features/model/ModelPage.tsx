import type { Schemas } from "@/api/client"
import { useOps, useStatus } from "@/api/queries"
import { EvidenceProvider, MarkBar } from "@/components/evidence"
import { Empty, ErrorPanel, TableSkeleton } from "@/components/states"
import { Bar, PageTitle, Pill, Section, td, th } from "@/components/ui"
import { Check, Minus, X } from "lucide-react"
import { useEffect } from "react"
import { useLocation } from "react-router"
import { decisionText, fmtDate, fmtInt, fmtMonth, fmtP, fmtPct, fmtTimestamp, modelName } from "@/lib/format"
import { stateName } from "@/lib/states"
import { ModelReport, opsRecord, opsRecordIds } from "./ModelReport"

// The shuffled-label gate's band (configs/ml.yaml evaluation.shuffled_label.roc_range).
const SHUFFLED_ROC = [0.44, 0.56] as const

// The gates' names in plain words (docs/ML_PIPELINE_SPEC.md §9.1); the reason text is the gate's own.
const GATES: Record<string, string> = {
  G1: "Input data",
  G2: "Leakage and sanity",
  G3: "Beats the prior-citation rule",
  G4: "Calibration",
  G5: "Not worse than the current model",
  G6: "The shipped refit matches the tested fit",
  G7: "Bias across groups",
}
const GATE_STATUS = {
  pass: { text: "Passed", Icon: Check, tone: "low" },
  fail: { text: "Failed", Icon: X, tone: "risk" },
  skip: { text: "Skipped", Icon: Minus, tone: "neutral" },
} as const
const SHOWN_STATES = 8

const BASELINES: Record<string, string> = {
  prior_gplus_rule: "Prior G to L citation (rule)",
  severity_24m: "Citation severity, last 24 months",
  star_rating: "CMS star rating",
}

/** What a data flag means, from monitoring/status.py and training/train.py. */
function explainFlag(flag: string): { feature: string | null; what: string } {
  const [kind, feature] = flag.split(":")
  if (kind === "stale_champion")
    return { feature: null, what: `The model was trained on labels ${parseInt(feature ?? "")} months older than this month's` }
  const what =
    kind === "skew" || kind === "psi"
      ? "differs between the training window and the scored month (population stability index over 0.25)"
      : kind === "drift"
        ? "moved since the previous month (population stability index over 0.25)"
        : kind === "regime"
          ? "is reported under a different CMS method in part of the training window"
          : "was flagged by the pipeline"
  return { feature: feature ?? flag, what }
}

export function ModelPage() {
  const ops = useOps()
  const status = useStatus().data
  return (
    // the report's chips mark the sections that show its ops records
    <EvidenceProvider records={status ? opsRecordIds(status.v) : undefined}>
      <PageTitle title="Model health">
        {status
          ? `Model v${status.model_version} (${modelName(status.candidate)}) scored ${fmtMonth(status.score_month)}: ${decisionText(status.decision)}.`
          : "How the scoring model was checked, and anything to know about this month's data."}
      </PageTitle>
      {ops.isError ? (
        <ErrorPanel error={ops.error} what="the model's checks" onRetry={() => ops.refetch()} />
      ) : !ops.data ? (
        <TableSkeleton rows={12} />
      ) : (
        <Health ops={ops.data} status={status} />
      )}
      <MarkBar />
    </EvidenceProvider>
  )
}

function Health({ ops, status }: { ops: Schemas["Ops"]; status: Schemas["Status"] | undefined }) {
  const { hash } = useLocation()
  // Links land on a section (#data, #drift: the shell's flags, a facility's flagged driver); it exists from this render.
  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView()
  }, [hash])
  const e = ops.evaluation
  const r = e.ranking
  const iv = e.intervals
  const shuffled = Number(e.sanity.shuffled_label_roc ?? 0)
  const ci = (k: string) => (iv[k] ? ` (95% CI ${fmtP(iv[k].ci_low)} to ${fmtP(iv[k].ci_high)})` : "")
  const metrics: [string, string, string][] = [
    ["PR-AUC", `${fmtP(r.pr_auc ?? 0)}${ci("pr_auc")}`, "How well the ranking finds the facilities that were cited. Chance equals the base rate."],
    ["Lift over the base rate", `${(r.pr_auc_lift ?? 0).toFixed(2)} times`, "PR-AUC divided by the base rate."],
    ["ROC-AUC", `${fmtP(r.roc_auc ?? 0)}${ci("roc_auc")}`, "The chance a cited facility ranks above an uncited one."],
    ["Precision in the riskiest 5%", fmtPct(r.precision_at_5 ?? 0), "Share of the top 5% that were cited within 12 months."],
    ["Precision in the riskiest 10%", fmtPct(r.precision_at_10 ?? 0), "Share of the top 10% that were cited."],
    ["Brier score", `${fmtP(e.probability.brier ?? 0)}${ci("brier")}`, "Mean squared error of the probabilities; lower is better."],
    ["Calibration error (ECE)", fmtP(e.probability.ece ?? 0), "Average gap between predicted and observed rates; lower is better."],
  ]
  // monitor's skew: and training's psi: say the same thing about a feature, so each feature and meaning shows once.
  const flags = [...new Map([...(status?.flags ?? []), ...e.flags].map((f) => [JSON.stringify(explainFlag(f)), f])).values()]
  return (
    <div className="grid gap-8 lg:grid-cols-12">
      <div className="grid content-start gap-8 lg:col-span-7">
        <Section
          title="How well it ranks and calibrates"
          record={opsRecord("card", status?.v)}
          note={`held-out month ${e.test_months.join(", ")}: ${fmtInt(e.rows)} facilities, ${fmtInt(e.positives)} cited`}
        >
          {/* label and value side by side from sm; stacked on a phone, where a 14rem label left the values a word a line */}
          <dl aria-label="Test-month metrics of the scoring model" className="text-sm">
            {metrics.map(([k, v, why]) => (
              <div key={k} className="border-b border-rule-soft px-2 py-2 sm:grid sm:grid-cols-[14rem_1fr] sm:gap-x-4">
                <dt>{k}</dt>
                <dd className="max-sm:mt-0.5">
                  <span className="font-semibold">{v}</span>
                  <span className="block text-muted">{why}</span>
                </dd>
              </div>
            ))}
          </dl>
        </Section>

        <Section title="Calibration" note="predicted against observed, ten bins of predicted probability, lowest first">
          <Reliability bins={e.reliability} />
        </Section>

        {e.state_shrinkage && <StateCalibration shrinkage={e.state_shrinkage} />}
      </div>

      <div className="grid content-start gap-8 lg:col-span-5">
        {/* the AI reads the records: below lg (phones, paper) it follows all of them */}
        <ModelReport className="max-lg:order-last" />
        <Section title="Against simple rules" note="PR-AUC, fixed 0 to 1 scale">
          <ul aria-label="PR-AUC of the model and of the baselines" className="grid gap-3.5 text-sm">
            {[
              ["This model", r.pr_auc ?? 0, "var(--color-ink)"] as const, // navy is the page colour in dark mode
              ...Object.entries(e.baselines).map(([k, v]) => [BASELINES[k] ?? k, v, "var(--color-muted)"] as const),
              ["Chance (the base rate)", r.base_rate ?? 0, "var(--color-muted)"] as const, // rule was 1.2:1 on its track
            ].map(([label, v, color]) => (
              <li key={label}>
                <span className="mb-1.5 flex justify-between gap-3">
                  <span>{label}</span>
                  <span className="font-semibold tabular-nums">{fmtP(v)}</span>
                </span>
                <Bar value={v} max={1} color={color} />
              </li>
            ))}
          </ul>
        </Section>

        <Section title="Data behind this month" id="data" record={opsRecord("status", status?.v)}>
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
            <dt className="text-muted">Gold data verified</dt>
            <dd className={status?.gold_verified ? "" : "font-semibold text-attn"}>
              {status?.gold_verified ? "Yes" : "No: the gold build behind these scores hasn't passed verification"}
            </dd>
            <dt className="text-muted">Labels</dt>
            <dd>{status?.stale_refresh ? "From an older month than the features" : "From the same month as the features"}</dd>
            <dt className="text-muted">Scored</dt>
            <dd>{status ? fmtTimestamp(status.scored_at) : "Unknown"}</dd>
            <dt className="text-muted">Gold run</dt>
            <dd>
              <code className="break-all">{status?.gold_run_id}</code>
            </dd>
          </dl>
        </Section>
        <Section
          title="Data flags"
          id="drift"
          record={opsRecord("drift", status?.v)}
          note={flags.length ? `${flags.length} this month` : undefined}
        >
          {flags.length === 0 ? (
            <p className="text-sm text-muted">No feature drift or skew flagged this month.</p>
          ) : (
            <ul className="grid gap-2 text-sm">
              {flags.map((f) => {
                const x = explainFlag(f)
                return (
                  <li key={f} className="border-b border-rule-soft pb-2 last:border-0 last:pb-0">
                    {x.feature && <code className="rounded-sm bg-attn-tint px-1.5 py-px text-[0.8125rem] text-attn">{x.feature}</code>} {x.what}.
                  </li>
                )
              })}
            </ul>
          )}
        </Section>
        <Section title="Sanity checks">
          <p className="text-sm">
            A model trained on shuffled labels scores ROC-AUC <b>{fmtP(shuffled)}</b>,{" "}
            {shuffled >= SHUFFLED_ROC[0] && shuffled <= SHUFFLED_ROC[1]
              ? "chance level, as expected when nothing leaks the label."
              : `outside the ${SHUFFLED_ROC[0]} to ${SHUFFLED_ROC[1]} band that chance gives: see the evaluation run.`}{" "}
            {Array.isArray(e.sanity.uncleared_leakage_flags) && e.sanity.uncleared_leakage_flags.length === 0
              ? "No leakage flags are open."
              : "Leakage flags are open: see the evaluation run."}
          </p>
        </Section>
        <Section title="Promotion gates" record={opsRecord("gates", status?.v)}>
          {ops.gates ? (
            <Gates gates={ops.gates} />
          ) : (
            <Empty title="Gate results aren't published yet">
              They arrive with the agents' monthly evidence build, from the run that registered this model.
            </Empty>
          )}
        </Section>
      </div>
    </div>
  )
}

/**
 * What the run that registered the scoring model did with it. These gates are always that run's (build-evidence picks
 * the scoring version's registering row), so a hold means the version was made the scoring model by hand later: a
 * manual promotion or a rollback. gate_outcome tells a first run (every gate passed, no champion) from failed gates.
 */
function registration(gates: NonNullable<Schemas["Ops"]["gates"]>) {
  const version = gates.model_version != null ? `model v${gates.model_version}` : "its model"
  if (gates.action === "promote") return `promoted ${version}: every gate passed.`
  const failed = gates.results.filter((g) => g.status === "fail").map((g) => `${g.gate} (${GATES[g.gate] ?? g.gate})`)
  const why =
    gates.gate_outcome === "pass"
      ? `registered ${version} as a challenger: every gate passed, with no champion to compare with (first run).`
      : `held ${version} as a challenger: ${failed.length ? `${failed.join(", ")} failed` : "not every gate passed"}.`
  return `${why} It was made the scoring model by hand later.`
}

/** The day in an Airflow run ID (asset_triggered__2026-12-03T22:27:00…), which names the run better than the ID. */
const runDay = (id: string) => id.match(/__(\d{4}-\d{2}-\d{2})T/)?.[1]

/**
 * G7's comparisons with the champion that Benjamini-Hochberg rejected: each one-sided test is of "worse", so on a
 * passed gate these are significant shifts that stayed inside the limits, not failures (evaluation/gates.py g7_bias).
 */
function bhNote(g: { gate: string; status: string; reason: string }) {
  const m = g.reason.match(/(\d+) tests, (\d+) rejected by BH at (\d+%)/)
  if (g.gate !== "G7" || g.status !== "pass" || !m || m[2] === "0") return null
  return `${m[2]} of the ${m[1]} comparisons with the champion are significantly worse (Benjamini-Hochberg, ${m[3]}), each by less than the gate's limit, so none fails it.`
}

/** Each gate of the run that registered the scoring model, with its status in words and its own reason. */
export function Gates({ gates }: { gates: NonNullable<Schemas["Ops"]["gates"]> }) {
  const day = runDay(gates.ml_run_id)
  return (
    <>
      <p className="mb-1 text-sm text-muted">
        {day ? `The run of ${fmtDate(day)}` : <>Run <code>{gates.ml_run_id}</code></>} {registration(gates)}
      </p>
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">Promotion gates of the run that registered this model</caption>
        <tbody>
          {gates.results.map((g) => {
            const st = GATE_STATUS[g.status]
            return (
              <tr key={g.gate} className="border-b border-rule-soft last:border-0">
                {/* the gate and its own reason; the status beside it */}
                <th scope="row" className="py-2.5 pr-3 text-left align-top font-normal">
                  <span className="font-semibold">{g.gate}</span> {GATES[g.gate] ?? g.gate}
                  <span className="mt-0.5 block text-xs leading-relaxed text-muted">{g.reason}</span>
                  {bhNote(g) && <span className="mt-1 block text-xs leading-relaxed">{bhNote(g)}</span>}
                </th>
                <td className="py-2.5 text-right align-top">
                  <Pill tone={st.tone}>
                    <st.Icon aria-hidden className="mr-1 inline size-3.5 align-[-2px]" />
                    {st.text}
                  </Pill>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      {day && (
        <p className="mt-2 rounded-md bg-ground px-3 py-2 font-mono text-xs break-all text-muted">Run ID {gates.ml_run_id}</p>
      )}
    </>
  )
}

/** A difference between two rates in percentage points: "5.8 points", or signed with a true minus (U+2212), "−14.5 pts". */
const fmtPts = (x: number, digits = 1) => `${(x * 100).toFixed(digits)} points`
const signedPts = (x: number) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${(Math.abs(x) * 100).toFixed(1)} pts`

/** Per-state calibration after empirical-Bayes shrinkage: reported for review, not a gate. */
function StateCalibration({ shrinkage }: { shrinkage: NonNullable<Schemas["Ops"]["evaluation"]["state_shrinkage"]> }) {
  const ranked = [...shrinkage.states].sort((a, b) => Math.abs(b.oe_shrunk) - Math.abs(a.oe_shrunk))
  const beyond = ranked.filter((s) => Math.abs(s.oe_shrunk) > shrinkage.limit).length
  return (
    <Section title="Calibration by state" note="observed minus expected rate, shrunk toward the national figure; reported, not a gate">
      <p className="mb-2 text-sm">
        {beyond} of {shrinkage.k} states are more than {fmtPts(shrinkage.limit, 0)} off after shrinkage. The spread between
        states is {fmtPts(Math.sqrt(shrinkage.tau2))} around a national {signedPts(shrinkage.mu)}: a negative value means the
        model expects more citations there than happened.
      </p>
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">States with the largest shrunk observed minus expected rate</caption>
        <thead>
          <tr>
            <th scope="col" className={th}>State</th>
            <th scope="col" className={`${th} text-right`}>Homes</th>
            <th scope="col" className={`${th} text-right`}>Shrunk</th>
            <th scope="col" className={`${th} text-right`}>Raw</th>
          </tr>
        </thead>
        <tbody>
          {ranked.slice(0, SHOWN_STATES).map((s) => (
            <tr key={s.state}>
              <td className={td}>{stateName(s.state)}</td>
              <td className={`${td} text-right`}>{fmtInt(s.homes)}</td>
              <td className={`${td} text-right font-semibold whitespace-nowrap`}>{signedPts(s.oe_shrunk)}</td>
              <td className={`${td} text-right whitespace-nowrap text-muted`}>{signedPts(s.oe)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  )
}

function Reliability({ bins }: { bins: Schemas["Ops"]["evaluation"]["reliability"] }) {
  const size = 240
  const max = Math.min(1, Math.ceil(Math.max(...bins.flatMap((b) => [b.mean_predicted, b.observed_rate])) * 10) / 10)
  const at = (v: number) => (v / max) * size
  return (
    <div className="grid gap-5 sm:grid-cols-[auto_1fr]">
      {/* drawn 1:1 (300px wide), so the 12px ticks render at 12px; it shrinks only on screens narrower than that */}
      <svg viewBox={`-42 -10 ${size + 60} ${size + 40}`} className="w-[300px] max-w-full" role="img" aria-label="Reliability plot: points near the diagonal mean the probabilities match observed rates">
        {[0, max / 2, max].map((t) => (
          <line key={t} x1={0} x2={size} y1={size - at(t)} y2={size - at(t)} stroke="var(--color-rule-soft)" />
        ))}
        <line x1={0} y1={size} x2={size} y2={0} stroke="var(--color-muted)" strokeDasharray="4 3" />
        {[0, max / 2, max].map((t) => (
          <g key={t} fontSize="12" fill="var(--color-muted)">
            <text x={at(t)} y={size + 16} textAnchor="middle">
              {t.toFixed(2)}
            </text>
            <text x={-8} y={size - at(t) + 4} textAnchor="end">
              {t.toFixed(2)}
            </text>
          </g>
        ))}
        {bins.map((b) => (
          <circle key={b.bin} cx={at(b.mean_predicted)} cy={size - at(b.observed_rate)} r={4.5} fill="var(--color-ink)" />
        ))}
      </svg>
      <table className="w-full border-collapse self-start text-sm">
        <caption className="sr-only">Predicted and observed rates by bin of predicted probability</caption>
        <thead>
          <tr>
            <th className={th}>Bin</th>
            <th className={`${th} text-right`}>Predicted</th>
            <th className={`${th} text-right`}>Observed</th>
          </tr>
        </thead>
        <tbody>
          {bins.map((b) => (
            <tr key={b.bin}>
              <td className={td}>{b.bin}</td>
              <td className={`${td} text-right`}>{fmtPct(b.mean_predicted)}</td>
              <td className={`${td} text-right`}>{fmtPct(b.observed_rate)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
