import { Download, Search } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { useLocation, useSearchParams } from "react-router"
import { api, call } from "@/api/client"
import { useFacilities, useOverview, type FacilityQuery } from "@/api/queries"
import { useSession } from "@/app/auth"
import { Empty, ErrorPanel, TableSkeleton } from "@/components/states"
import { PageTitle } from "@/components/ui"
import { asText, toCsv, download } from "@/lib/csv"
import { decileLabel, displayName, fmtInt } from "@/lib/format"
import { isShortcut } from "@/lib/keys"
import { BookBrief } from "./BookBrief"
import { FacilityTable, type Sort } from "./FacilityTable"

const LIMIT = 50
const BOOK_MAX = 500 // the API's ccns limit (src/api/openapi.yaml)
const CSV_MAX = 1000 // a download fetches every page; past this, narrow the list first
const control = "rounded border border-rule bg-paper px-2.5 py-1.5"
const textButton = "font-semibold text-link hover:underline"

export function FacilitiesPage() {
  const [params, setParams] = useSearchParams()
  const { fixtures } = useSession()
  const states =
    useOverview()
      .data?.states.flatMap((s) => (s.state ? [s.state] : []))
      .sort() ?? []
  const query: FacilityQuery = {
    q: params.get("q") || undefined,
    state: params.get("state") || undefined,
    decile: params.get("decile") ? Number(params.get("decile")) : undefined,
    ccns: params.get("ccns") || undefined,
    chain: params.get("chain") || undefined,
    sort: (params.get("sort") as Sort) || "p_desc",
    offset: Number(params.get("offset") ?? 0),
    limit: LIMIT,
  }
  const result = useFacilities(query)
  const set = (key: string, value: string) =>
    setParams((p) => {
      if (value) p.set(key, value)
      else p.delete(key)
      p.delete("offset")
      if (key === "sort" && value === "p_desc") p.delete("sort")
      return p
    })
  const page = result.data
  const offset = query.offset ?? 0
  useRowKeys()

  return (
    <>
      <PageTitle title="Facilities">
        Search this month's scored facilities by name, city or CCN, narrow by state, tenth or chain, or paste a book of
        CCNs.
        {fixtures && " Recorded data holds the 500 riskiest facilities and the demo book's, so searches only reach those."}
      </PageTitle>
      <SearchForm query={query} states={states} set={set} />
      <Book ccns={query.ccns} missing={page?.missing_ccns} onBook={(ccns) => set("ccns", ccns)} />
      {query.ccns && <BookBrief key={query.ccns} ccns={query.ccns} />}
      {query.chain && (
        <p className="mb-3 flex flex-wrap items-baseline gap-x-3 text-sm">
          <span className="font-semibold">Chain: {displayName(page?.items[0]?.chain_name) || query.chain}</span>
          <button type="button" onClick={() => set("chain", "")} className={textButton}>
            Clear the chain
          </button>
        </p>
      )}

      {result.isError ? (
        <ErrorPanel error={result.error} what="facilities" onRetry={() => result.refetch()} />
      ) : !page ? (
        <TableSkeleton rows={12} />
      ) : page.total === 0 ? (
        <Empty title="No facilities match">Try a shorter name, another state, or all tenths.</Empty>
      ) : (
        <div aria-busy={result.isFetching}>
          <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 text-sm">
            <p className="text-muted" aria-live="polite">
              {fmtInt(offset + 1)} to {fmtInt(Math.min(offset + LIMIT, page.total))} of {fmtInt(page.total)}
            </p>
            <CsvButton query={query} total={page.total} />
          </div>
          <FacilityTable
            rows={page.items}
            caption="Facilities matching the search"
            sort={{
              value: query.sort ?? "p_desc",
              onChange: (s) => set("sort", s),
            }}
          />
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            {page.total > LIMIT && (
              <nav aria-label="Pages" className="flex gap-2">
                <PageButton
                  disabled={offset === 0}
                  onClick={() => setParams((p) => (p.set("offset", String(Math.max(0, offset - LIMIT))), p))}
                >
                  Previous
                </PageButton>
                <PageButton
                  disabled={offset + LIMIT >= page.total}
                  onClick={() => setParams((p) => (p.set("offset", String(offset + LIMIT)), p))}
                >
                  Next
                </PageButton>
              </nav>
            )}
            <p className="ml-auto hidden text-sm text-muted md:block">
              Keys: <kbd>/</kbd> search, <kbd>j</kbd> and <kbd>k</kbd> move between rows, <kbd>Enter</kbd> opens one.
            </p>
          </div>
        </div>
      )}
    </>
  )
}

function SearchForm({
  query,
  states,
  set,
}: {
  query: FacilityQuery
  states: string[]
  set: (k: string, v: string) => void
}) {
  const box = useRef<HTMLInputElement>(null)
  const focusSearch = (useLocation().state as { focusSearch?: boolean } | null)?.focusSearch
  // "/" from another page lands here with the search focused
  useEffect(() => {
    if (focusSearch) box.current?.focus()
  }, [focusSearch])
  return (
    <form
      role="search"
      className="mb-4 flex flex-wrap items-end gap-3"
      onSubmit={(e) => {
        e.preventDefault()
        set("q", String(new FormData(e.currentTarget).get("q") ?? "").trim())
      }}
    >
      <label className="grid gap-1 text-sm font-semibold">
        Name, city or CCN
        <span className="flex">
          <input
            ref={box}
            name="q"
            defaultValue={query.q}
            key={query.q}
            maxLength={80}
            onKeyDown={(e) => e.key === "Escape" && e.currentTarget.blur()}
            className={`${control} w-64 rounded-r-none font-normal`}
            placeholder="e.g. Mattoon or 145584"
          />
          <button type="submit" className="rounded-r border border-l-0 border-navy bg-navy px-3 text-paper">
            <Search aria-hidden className="size-4" />
            <span className="sr-only">Search</span>
          </button>
        </span>
      </label>
      <label className="grid gap-1 text-sm font-semibold">
        State
        <select
          value={query.state ?? ""}
          onChange={(e) => set("state", e.target.value)}
          className={`${control} font-normal`}
        >
          <option value="">All states</option>
          {states.map((s) => (
            <option key={s}>{s}</option>
          ))}
        </select>
      </label>
      <label className="grid gap-1 text-sm font-semibold">
        Tenth of the month
        <select
          value={query.decile ?? ""}
          onChange={(e) => set("decile", e.target.value)}
          className={`${control} font-normal`}
        >
          <option value="">All tenths</option>
          {Array.from({ length: 10 }, (_, i) => (
            <option key={i + 1} value={i + 1}>
              {decileLabel(i + 1)}
            </option>
          ))}
        </select>
      </label>
    </form>
  )
}

/**
 * Splits pasted text into CCNs (any separator, any case), in order and without repeats, and what isn't one. A 5-digit
 * number is a CCN a spreadsheet stored as a number, so it lost its leading zero (015009 became 15009): no CCN starts
 * with 00 (state codes start at 01), so padding it is unambiguous. A CCN Excel turned into 4E+262 can't be recovered.
 */
export function parseBook(text: string) {
  const isCcn = (t: string) => /^[0-9A-Z]{6}$/.test(t)
  const tokens = text.split(/[^0-9A-Za-z]+/).filter(Boolean)
  const padded = tokens.filter((t) => /^\d{5}$/.test(t))
  const read = tokens.map((t) => (/^\d{5}$/.test(t) ? `0${t}` : t.toUpperCase()))
  return { ccns: [...new Set(read.filter(isCcn))], rejected: tokens.filter((_, i) => !isCcn(read[i]!)), padded }
}

/** A book of facilities: paste CCNs, and the list shows only those, saying which aren't scored this month. */
function Book({ ccns, missing, onBook }: { ccns?: string; missing?: string[] | null; onBook: (ccns: string) => void }) {
  const [open, setOpen] = useState(false)
  const [note, setNote] = useState<string[]>([])
  const count = ccns?.split(",").length ?? 0
  return (
    <div className="mb-4 text-sm">
      {ccns ? (
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <p className="font-semibold">
            Book of {fmtInt(count)} CCNs:{" "}
            {/* null until the book's own page arrives: the list keeps the last page (no book) meanwhile */}
            {missing == null
              ? "checking…"
              : missing.length === 0
                ? "all scored this month."
                : `${fmtInt(count - missing.length)} scored this month. Not scored: ${missing.join(", ")}.`}
          </p>
          <button type="button" onClick={() => (onBook(""), setNote([]))} className={textButton}>
            Clear the book
          </button>
        </div>
      ) : (
        !open && (
          <button type="button" onClick={() => setOpen(true)} className={textButton}>
            Paste a book of CCNs
          </button>
        )
      )}
      {note.length > 0 && <p className="mt-1 text-muted">{note.join(" ")}</p>}
      {open && !ccns && (
        <form
          className="mt-1 grid max-w-md gap-2"
          onSubmit={(e) => {
            e.preventDefault()
            const { ccns: list, rejected, padded } = parseBook(String(new FormData(e.currentTarget).get("book") ?? ""))
            setNote([
              ...(padded.length ? [`Read ${padded.map((t) => `${t} as 0${t}`).join(", ")}.`] : []),
              ...(rejected.length ? [`Not CCNs, left out: ${rejected.join(", ")}.`] : []),
              ...(list.length > BOOK_MAX ? [`Only the first ${BOOK_MAX} are used.`] : []),
            ])
            if (list.length) {
              onBook(list.slice(0, BOOK_MAX).join(","))
              setOpen(false)
            }
          }}
        >
          <label className="grid gap-1 font-semibold">
            CCNs, one per line or separated by commas
            <textarea name="book" rows={4} className={`${control} font-mono font-normal`} />
          </label>
          <span className="flex gap-3">
            <button type="submit" className="rounded border border-navy bg-navy px-3 py-1.5 font-semibold text-paper">
              Show these facilities
            </button>
            <button type="button" onClick={() => setOpen(false)} className={textButton}>
              Cancel
            </button>
          </span>
        </form>
      )}
    </div>
  )
}

/** Every facility of the list (all pages), with the month and model it was scored with. */
function CsvButton({ query, total }: { query: FacilityQuery; total: number }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  if (total > CSV_MAX)
    return <p className="text-muted">Narrow the list to {fmtInt(CSV_MAX)} or fewer to download it.</p>
  const run = async () => {
    setBusy(true)
    setError(null)
    try {
      const pages = []
      for (let offset = 0; offset < total; offset += 100) {
        pages.push(
          await call(
            api.GET("/api/v1/facilities", {
              params: { query: { ...query, offset, limit: 100 } },
            }),
          ),
        )
      }
      const asOf = pages[0]!.data_as_of
      const rows = pages.flatMap((p) => p.items)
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
      download(`precursor-facilities-${asOf.v}.csv`, toCsv(header, body))
    } catch (e) {
      setError(e instanceof Error ? e.message : "The download failed. Try again.")
    } finally {
      setBusy(false)
    }
  }
  return (
    <span className="flex items-baseline gap-3">
      {error && <span className="font-semibold text-attn">{error}</span>}
      <span className="hidden text-muted lg:inline">CCNs are written as ="015009", so Excel keeps their zeros.</span>
      <button
        type="button"
        onClick={run}
        disabled={busy}
        className={`${textButton} inline-flex items-center gap-1 disabled:text-muted`}
      >
        <Download aria-hidden className="size-3.5" />
        {busy ? "Preparing the CSV…" : "Download CSV"}
      </button>
    </span>
  )
}

/** j and k move the focus down and up the table's facility links; Enter then opens one. */
function useRowKeys() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.key !== "j" && e.key !== "k") || !isShortcut(e)) return
      const rows = [...document.querySelectorAll<HTMLAnchorElement>("a[data-row]")]
      if (rows.length === 0) return
      e.preventDefault()
      const at = rows.indexOf(document.activeElement as HTMLAnchorElement)
      const next = at < 0 ? 0 : Math.min(rows.length - 1, Math.max(0, at + (e.key === "j" ? 1 : -1)))
      rows[next]!.focus()
      rows[next]!.scrollIntoView({ block: "nearest" })
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])
}

function PageButton(props: { disabled: boolean; onClick: () => void; children: string }) {
  return (
    <button
      type="button"
      {...props}
      className="rounded border border-rule bg-paper px-3 py-1.5 font-semibold hover:bg-ground disabled:cursor-not-allowed disabled:text-muted disabled:hover:bg-paper"
    />
  )
}
