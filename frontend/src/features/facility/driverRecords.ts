import type { Schemas } from "@/api/client"
import { shortId as tail } from "@/components/evidence"
import { fmtMoney, isHarm } from "@/lib/format"
import { stateName } from "@/lib/states"
import { citationSummary, penaltySummary } from "./Citations"

type Citation = Schemas["Citation"]
/**
 * One record a driver cites: its evidence id, a short label (the id without its kind and CCN) and the preview's line,
 * carried here because the record's row may not be drawn yet (past the table's first 15).
 */
export type Cited = { id: string; label: string; summary: string }

/** A driver or a sentence shows this many of its records, then "n more": one driver can count 19 surveys. */
export const FIRST_CITED = 3

const ABUSE = "Freedom from Abuse, Neglect, and Exploitation Deficiencies"
const DAY_MS = 86_400_000

/**
 * The records on the page that a driver counts (formulas in configs/feature_registry.yaml), so the driver can cite
 * them. Only when they add up to the driver's own value: a feature computed from data the page doesn't show (history
 * older than 36 months) cites nothing rather than records that disagree with its number. The complaint-survey counts
 * come from the surveys file; they're counted here from complaint citations, which match because CMS lists a
 * complaint survey only when it's cited.
 */
export function driverRecords(r: Schemas["Reason"], p: Schemas["FacilityProfile"]): Cited[] {
  const cutoff = p.data_as_of.score_month.slice(0, 10)
  const within = (months: number) => {
    const d = new Date(`${cutoff}T00:00:00Z`)
    d.setUTCMonth(d.getUTCMonth() - months)
    const from = d.toISOString().slice(0, 10)
    // the features' window (gold/features/common.py within()): after its first day, up to and including the cutoff
    return (date: string) => date > from && date <= cutoff
  }
  // One record per survey date, its worst citation: the one the citation strip marks too.
  const surveys = (cs: Citation[]): Cited[] => {
    const worst = new Map<string, Citation>()
    for (const c of cs) if (c.scope_severity > (worst.get(c.survey_date)?.scope_severity ?? "")) worst.set(c.survey_date, c)
    return [...worst.values()].map((c) => ({ id: c.evidence_id, label: c.survey_date, summary: citationSummary(c) }))
  }
  const cites = (cs: Citation[]): Cited[] =>
    cs.map((c) => ({ id: c.evidence_id, label: tail(c.evidence_id), summary: citationSummary(c) }))

  const [cited, value] = ((): [Cited[], string | null] => {
    switch (r.feature) {
      case "n_gplus_surveys_36m": {
        const s = surveys(p.citations.filter((c) => isHarm(c.scope_severity) && within(36)(c.survey_date)))
        return [s, String(s.length)]
      }
      case "n_complaint_surveys_cited_12m":
      case "n_complaint_surveys_cited_24m": {
        const months = r.feature.endsWith("12m") ? 12 : 24
        const s = surveys(p.citations.filter((c) => c.is_complaint && within(months)(c.survey_date)))
        return [s, String(s.length)]
      }
      case "n_cat_abuse_24m": {
        const cs = p.citations.filter((c) => c.deficiency_category === ABUSE && within(24)(c.survey_date))
        return [cites(cs), String(cs.length)]
      }
      case "max_fine_24m": {
        const fines = p.penalties.filter((x) => x.fine_amount !== null && within(24)(x.penalty_date))
        const top = fines.sort((a, b) => (b.fine_amount ?? 0) - (a.fine_amount ?? 0))[0]
        const cited = top && { id: top.evidence_id, label: tail(top.evidence_id), summary: penaltySummary(top) }
        return cited ? [[cited], fmtMoney(top.fine_amount)] : [[], null]
      }
      case "days_since_last_gplus": {
        const last = p.citations.filter((c) => isHarm(c.scope_severity)).sort((a, b) => b.survey_date.localeCompare(a.survey_date))
        const date = last[0]?.survey_date
        if (!date) return [[], null]
        const days = (Date.parse(`${cutoff}T00:00:00Z`) - Date.parse(`${date}T00:00:00Z`)) / DAY_MS
        return [surveys(last.filter((c) => c.survey_date === date)), String(days)]
      }
      default:
        return [[], null]
    }
  })()
  return cited.length > 0 && value === r.feature_value ? cited : []
}

/** A driver in the reader's words: "Located in Illinois", not "state IL"; no "(%)" where the value carries the unit. */
export function driverText(r: Schemas["Reason"]) {
  if (r.feature === "state" && r.feature_value) return { label: "Located in", value: stateName(r.feature_value) }
  const label = r.label.replace(/ \((%|\$)\)$/, "")
  return { label: label.charAt(0).toUpperCase() + label.slice(1), value: r.feature_value ?? "not reported" }
}
