import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export const cn = (...inputs: ClassValue[]) => twMerge(clsx(inputs))

const utc = { timeZone: "UTC" } as const
// Data dates are calendar dates (YYYY-MM-DD); parse them as UTC so no time zone shifts the day.
const day = (iso: string) => new Date(`${iso.slice(0, 10)}T00:00:00Z`)

export const fmtDate = (iso: string | null | undefined) =>
  iso ? day(iso).toLocaleDateString("en-US", { ...utc, day: "numeric", month: "short", year: "numeric" }) : "None"

export const fmtMonth = (iso: string) =>
  day(iso.length === 7 ? `${iso}-01` : iso).toLocaleDateString("en-US", { ...utc, month: "long", year: "numeric" })

export const fmtTimestamp = (iso: string) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })

export const fmtP = (p: number) => p.toFixed(3)
/** Signed to 3 places with a true minus sign (U+2212): it lines up with "+" in tabular figures and is read as "minus". */
export const fmtSigned = (x: number) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toFixed(3)}`

/** A probability as a reader says it: "About 9 in 10", "About 4 in 100". */
export function chanceInWords(p: number) {
  if (p >= 0.95) return "Over 9 in 10"
  if (p >= 0.095) return `About ${Math.round(p * 10)} in 10`
  if (p >= 0.01) return `About ${Math.round(p * 100)} in 100`
  return "Under 1 in 100"
}
/** Seconds as "1 h 30 min" or "45 min" (at least 1 min). */
export function fmtWait(seconds: number) {
  const min = Math.max(1, Math.ceil(seconds / 60))
  const h = Math.floor(min / 60)
  return h ? `${h} h${min % 60 ? ` ${min % 60} min` : ""}` : `${min} min`
}
export const fmtPct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`
export const fmtInt = (n: number) => Math.round(n).toLocaleString("en-US")
export const fmtMoney = (n: number | null) =>
  n === null ? "None" : n.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 })

/** "Riskiest tenth", "6th tenth"... decile 1 is the riskiest tenth of the month. */
export function decileLabel(d: number) {
  if (d === 1) return "Riskiest tenth"
  if (d === 10) return "Least risky tenth"
  const suffix = d === 2 ? "nd" : d === 3 ? "rd" : "th"
  return `${d}${suffix} tenth`
}

/** CMS scope and severity letters G to L are harm or immediate jeopardy: the outcome the model predicts. */
export const isHarm = (sev: string) => sev >= "G" && sev <= "L"

export const titleCase = (s: string | null | undefined) =>
  s ? s.toLowerCase().replace(/\b([a-z])/g, (m) => m.toUpperCase()) : ""

const SMALL = new Set(["a", "an", "and", "at", "for", "in", "of", "on", "the", "to"])

/**
 * A facility or chain name for display. CMS stores some names in capitals and some in mixed case; capitals become
 * title case, and mixed case is kept as written.
 * shortcut: a vowel-less word (HCC, NSG, LLC) is treated as an abbreviation; a list of real ones would be exact.
 */
export function displayName(name: string | null | undefined) {
  if (!name) return ""
  if (name !== name.toUpperCase()) return name
  const words = name.toLowerCase().split(/(\s+)/)
  return words
    .map((w, i) => {
      if (!/[a-z]/.test(w)) return w
      if (!/[aeiouy]/.test(w) && /^[a-z]{2,}$/.test(w)) return w.toUpperCase()
      const afterComma = i >= 2 && /,$/.test(words[i - 2] ?? "")
      if (i > 0 && !afterComma && SMALL.has(w)) return w
      return w.replace(/(^|[-/(])([a-z])/g, (_, p: string, c: string) => p + c.toUpperCase())
    })
    .join("")
}

const CANDIDATES: Record<string, string> = { lgbm: "LightGBM", lr: "logistic regression", ensemble: "LightGBM and logistic regression ensemble" }
export const modelName = (candidate: string) => CANDIDATES[candidate] ?? candidate

// The monthly decision (monitoring/decide.py DecisionName), as a sentence ending.
const DECISIONS: Record<string, string> = {
  SCORE: "scored with the current model, with no retraining",
  PROMOTE: "the champion was changed by hand (a promotion or a rollback)",
  RETRAIN: "the model was retrained",
  RETUNE: "the model was re-tuned",
  SKIP: "nothing new to score, so the run was skipped",
  REFUSE: "the run was refused because a check failed",
}
export const decisionText = (d: string | null | undefined) => (d ? (DECISIONS[d] ?? d) : "no decision recorded")
