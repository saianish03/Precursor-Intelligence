/**
 * RFC 4180 CSV. A text cell starting with = + - or @ gets a leading apostrophe, so a spreadsheet never runs a
 * facility or chain name as a formula.
 */
export function toCsv(header: string[], rows: (string | number | null)[][]) {
  const cell = (v: string | number | null) => {
    if (v === null) return ""
    if (typeof v === "number") return String(v)
    const safe = /^[=+\-@]/.test(v) ? `'${v}` : v
    return /[",\n\r]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe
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
