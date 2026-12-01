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
