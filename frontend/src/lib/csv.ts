import type { Schemas } from "@/api/client"

type Cell = string | number | null | { text: string }

/**
 * A value a spreadsheet must keep as text: an identifier like the CCN, where Excel would drop the leading zero of
 * 015009 or read 04E262 as a number. It is written as the text formula ="015009", which Excel and Google Sheets show
 * as is; a script reading the file sees the formula and strips it.
 */
export const asText = (text: string) => ({ text })

/**
 * RFC 4180 CSV. A text cell starting with = + - @, a tab or a carriage return gets a leading apostrophe, so a
 * spreadsheet never runs a facility or chain name as a formula (OWASP's CSV-injection list).
 */
export function toCsv(header: string[], rows: Cell[][]) {
  const quote = (s: string) => (/[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s)
  const cell = (v: Cell) => {
    if (v === null) return ""
    if (typeof v === "number") return String(v)
    if (typeof v === "object") return quote(`="${v.text.replace(/"/g, '""')}"`)
    return quote(/^[=+\-@\t\r]/.test(v) ? `'${v}` : v)
  }
  return [header, ...rows].map((r) => r.map(cell).join(",")).join("\n") + "\n"
}

/** Hands the reader a file to save. */
export function download(name: string, text: string, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const a = document.createElement("a")
  a.href = url
  a.download = name
  a.click()
  URL.revokeObjectURL(url)
}

/** Facility rows as a CSV, with the month and model they were scored with (Facilities and Your watchlist). */
export function facilityCsv(rows: Schemas["FacilityRow"][], asOf: Schemas["DataAsOf"]) {
  const header = [
    "ccn",
    "name",
    "city",
    "state",
    "chain_id",
    "chain_name",
    "beds",
    "p",
    "risk_percentile",
    "risk_decile",
    "score_month",
    "model_version",
  ]
  const body = rows.map((r) => [
    asText(r.ccn),
    r.name,
    r.city,
    r.state,
    r.chain_id,
    r.chain_name,
    r.beds,
    r.p,
    r.risk_percentile,
    r.risk_decile,
    asOf.score_month,
    asOf.model_version,
  ])
  return toCsv(header, body)
}
