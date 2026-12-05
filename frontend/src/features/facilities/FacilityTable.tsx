import { ArrowDown, ArrowUp } from "lucide-react"
import { Link, useLocation } from "react-router"
import type { Schemas } from "@/api/client"
import type { FacilityQuery } from "@/api/queries"
import { DecileMeter, Probability, RankBadge, td, th } from "@/components/ui"
import { displayName, titleCase } from "@/lib/format"
import { StarButton } from "../watchlist/WatchButtons"

export type Sort = NonNullable<FacilityQuery["sort"]>

/** What a facility page gets from the list it was opened from: the way back, and its neighbours for previous/next. */
export type FromList = { back: string; list: string[] }

/**
 * Facility rows. Columns drop by priority on narrow screens: chain first, then place. `decile` can be turned off
 * where every row shares one, as in the riskiest list. With `sort`, the Facility and Probability headers sort. With
 * `star`, each row ends in its watchlist star.
 */
export function FacilityTable({
  rows,
  caption,
  rank = false,
  decile = true,
  sort,
  star = false,
}: {
  rows: Schemas["FacilityRow"][]
  caption: string
  rank?: boolean
  decile?: boolean
  sort?: { value: Sort; onChange: (s: Sort) => void }
  star?: boolean
}) {
  const { pathname, search } = useLocation()
  const from: FromList = { back: pathname + search, list: rows.map((r) => r.ccn) }
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            {rank && <th className={th}>Rank</th>}
            <SortHeader label="Facility" sort={sort} asc="name_asc" />
            <th className={`${th} hidden sm:table-cell`}>Place</th>
            <th className={`${th} hidden lg:table-cell`}>Chain</th>
            {/* on a phone the name gets the width; the tenth is on the facility's page */}
            {decile && <th className={`${th} hidden sm:table-cell`}>Tenth of the month</th>}
            <SortHeader label="Probability" sort={sort} asc="p_asc" desc="p_desc" right />
            {star && (
              <th className={`${th} w-px print:hidden`}>
                <span className="sr-only">Watchlist</span>
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.ccn} className="hover:bg-ground focus-within:bg-ground">
              {rank && (
                <td className={td}>
                  <RankBadge rank={i + 1} />
                </td>
              )}
              <td className={td}>
                <Link to={`/facilities/${r.ccn}`} state={from} data-row={r.ccn} className="font-semibold text-link hover:underline">
                  {displayName(r.name) || `CCN ${r.ccn}`}
                </Link>
                <div className="text-muted">
                  <code>{r.ccn}</code>
                  <span className="sm:hidden">
                    {" "}
                    {titleCase(r.city)}, {r.state}
                  </span>
                </div>
              </td>
              <td className={`${td} hidden sm:table-cell`}>
                {titleCase(r.city)}, {r.state}
              </td>
              <td className={`${td} hidden lg:table-cell`}>
                {r.chain_id ? (
                  <Link to={`/facilities?chain=${r.chain_id}`} className="text-link hover:underline">
                    {r.chain_name ? displayName(r.chain_name) : `Chain ${r.chain_id}`}
                  </Link>
                ) : (
                  <span className="text-muted">Independent</span>
                )}
              </td>
              {decile && (
                <td className={`${td} hidden sm:table-cell`}>
                  <DecileMeter decile={r.risk_decile} />
                </td>
              )}
              <td className={`${td} text-right`}>
                <Probability p={r.p} />
              </td>
              {star && (
                <td className={`${td} py-1 text-right print:hidden`}>
                  <StarButton ccn={r.ccn} />
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** A header that sorts its column: ascending first, or for a column with both directions, the other one. */
function SortHeader({
  label,
  sort,
  asc,
  desc,
  right = false,
}: {
  label: string
  sort?: { value: Sort; onChange: (s: Sort) => void }
  asc: Sort
  desc?: Sort
  right?: boolean
}) {
  const align = right ? "text-right" : ""
  if (!sort) return <th className={`${th} ${align}`}>{label}</th>
  const dir = sort.value === asc ? "ascending" : sort.value === desc ? "descending" : "none"
  const next = desc && dir === "descending" ? asc : (desc ?? asc)
  const Icon = dir === "ascending" ? ArrowUp : ArrowDown
  return (
    <th aria-sort={dir} className={`${th} ${align}`}>
      <button type="button" onClick={() => sort.onChange(next)} className="inline-flex items-center gap-1 font-semibold hover:text-ink">
        {label}
        <Icon aria-hidden className={dir === "none" ? "size-3.5 opacity-0" : "size-3.5"} />
      </button>
    </th>
  )
}
