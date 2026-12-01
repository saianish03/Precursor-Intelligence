import type { Schemas } from "@/api/client"
import { displayName, fmtDate, fmtInt, fmtMoney, fmtPct, isHarm } from "@/lib/format"
import { citationSummary, penaltySummary } from "./Citations"
import { driverRecords, driverText, type Cited } from "./driverRecords"

type Profile = Schemas["FacilityProfile"]
type Citation = Schemas["Citation"]

/** One claim and the records that back it. */
export type Clause = { text: string; cites: Cited[] }
/** A sentence of the case: an optional lead ("Raises it most: ") and clauses joined by semicolons. */
export type Sentence = { lead?: string; clauses: Clause[] }

export const plainText = (s: Sentence) => `${s.lead ?? ""}${s.clauses.map((c) => c.text).join("; ")}.`

const TOP_DRIVERS = 3
const n = (count: number, one: string, many = `${one}s`) => `${fmtInt(count)} ${count === 1 ? one : many}`
const citeCitation = (c: Citation): Cited => ({ id: c.evidence_id, label: c.survey_date, summary: citationSummary(c) })
const latest = <T,>(xs: T[], date: (x: T) => string) => [...xs].sort((a, b) => date(b).localeCompare(date(a)))[0]

/**
 * The facility's case in up to four sentences, counted from the profile alone (no model, no AI): the top raising
 * drivers, the 36-month citation history, the penalties and the chain. Every clause cites the records it rests on;
 * a sentence with nothing to cite (the chain of an independent facility) is left out rather than stated uncited.
 */
export function caseBrief(p: Profile): Sentence[] {
  const raising = p.reasons
    .filter((r) => r.direction === "raises")
    .sort((a, b) => a.rank - b.rank)
    .slice(0, TOP_DRIVERS)
  const drivers: Sentence = {
    lead: "Raises it most: ",
    clauses: raising.map((r) => {
      const { label, value } = driverText(r)
      const counted = driverRecords(r, p)
      return {
        text: r.feature === "state" ? `located in ${value}` : `${label.charAt(0).toLowerCase()}${label.slice(1)}, ${value}`,
        // a driver that counts no record on the page cites its own row
        cites: counted.length ? counted : [{ id: r.evidence_id, label: `driver ${r.rank}`, summary: `${label} ${value}` }],
      }
    }),
  }
  return [...(raising.length ? [drivers] : []), history(p.citations), penalties(p.penalties), ...chain(p)]
}

function history(citations: Citation[]): Sentence {
  const harm = citations.filter((c) => isHarm(c.scope_severity))
  if (harm.length === 0) {
    const last = latest(citations, (c) => c.survey_date)
    if (!last) return { clauses: [{ text: "No citations in the last 36 months", cites: [] }] }
    return {
      clauses: [
        {
          text: `No G to L citations in the last 36 months; ${fmtInt(citations.length)} below G, the latest ${fmtDate(last.survey_date)}`,
          cites: [citeCitation(worstOn(citations, last.survey_date))],
        },
      ],
    }
  }
  const jeopardy = harm.filter((c) => c.scope_severity >= "J").length
  const kinds =
    jeopardy === 0
      ? "all actual harm"
      : jeopardy === harm.length
        ? "all immediate jeopardy"
        : `${fmtInt(jeopardy)} immediate jeopardy, ${fmtInt(harm.length - jeopardy)} actual harm`
  const surveys = new Set(harm.map((c) => c.survey_date)).size
  const date = latest(harm, (c) => c.survey_date)!.survey_date
  return {
    clauses: [
      {
        text: `${n(harm.length, "G to L citation")} (${kinds}) across ${n(surveys, "survey")} in the last 36 months, the latest ${fmtDate(date)}`,
        cites: [citeCitation(worstOn(harm, date))],
      },
    ],
  }
}

/** A survey's worst citation, the one its mark on the strip opens. */
const worstOn = (cs: Citation[], date: string) =>
  cs.filter((c) => c.survey_date === date).reduce((w, c) => (c.scope_severity > w.scope_severity ? c : w))

function penalties(ps: Schemas["Penalty"][]): Sentence {
  const fines = ps.filter((x) => x.fine_amount !== null)
  const denials = ps.length - fines.length
  const andDenials = denials ? `, and ${n(denials, "payment denial")}` : ""
  if (fines.length === 0) {
    if (denials === 0) return { clauses: [{ text: "No fines or payment denials in the last 36 months", cites: [] }] }
    const last = latest(ps, (x) => x.penalty_date)!
    return {
      clauses: [
        {
          text: `No fines, and ${n(denials, "payment denial")} in the last 36 months, the latest ${fmtDate(last.penalty_date)}`,
          cites: [{ id: last.evidence_id, label: last.penalty_date, summary: penaltySummary(last) }],
        },
      ],
    }
  }
  const largest = [...fines].sort((a, b) => (b.fine_amount ?? 0) - (a.fine_amount ?? 0))[0]!
  const total = fines.reduce((sum, x) => sum + (x.fine_amount ?? 0), 0)
  const text =
    fines.length === 1
      ? `1 fine of ${fmtMoney(total)} in the last 36 months, on ${fmtDate(largest.penalty_date)}${andDenials}`
      : `${fmtInt(fines.length)} fines totalling ${fmtMoney(total)} in the last 36 months, the largest ${fmtMoney(largest.fine_amount)} on ${fmtDate(largest.penalty_date)}${andDenials}`
  return { clauses: [{ text, cites: [{ id: largest.evidence_id, label: largest.penalty_date, summary: penaltySummary(largest) }] }] }
}

function chain(p: Profile): Sentence[] {
  const c = p.chain
  if (!c) return []
  const name = displayName(p.facility.chain_name) || `chain ${c.chain_id}`
  const id = c.evidence_id ?? `chain:${c.chain_id}`
  return [
    {
      clauses: [
        {
          text: `Part of ${name}: ${n(c.n_facilities, "facility", "facilities")}, ${fmtPct(c.share_top_decile, 0)} in the riskiest tenth`,
          cites: [{ id, label: "chain", summary: `${name}: ${n(c.n_facilities, "facility", "facilities")}` }],
        },
      ],
    },
  ]
}
