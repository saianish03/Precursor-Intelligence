import { Star } from "lucide-react"
import { button } from "@/components/ui"
import { cn } from "@/lib/format"
import { useWatchlist } from "@/lib/watchlist"

/** A row's star: outline, or filled when the facility is watched. */
export function StarButton({ ccn }: { ccn: string }) {
  const watchlist = useWatchlist()
  const on = watchlist.has(ccn)
  return (
    <button
      type="button"
      aria-pressed={on}
      aria-label={on ? "Remove from your watchlist" : "Add to your watchlist"}
      title={on ? "On your watchlist" : "Add to your watchlist"}
      onClick={() => void watchlist.toggle(ccn)}
      className={cn("inline-grid rounded p-1 hover:text-attn print:hidden", on ? "text-attn" : "text-survey")}
    >
      <Star aria-hidden className={cn("size-[18px]", on && "fill-current")} />
    </button>
  )
}

/** The facility page's wide button. */
export function WatchButton({ ccn }: { ccn: string }) {
  const watchlist = useWatchlist()
  const on = watchlist.has(ccn)
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={() => void watchlist.toggle(ccn)}
      className={cn(button("line"), "px-3 py-1.5 text-sm print:hidden", on && "border-attn/40 bg-attn-tint text-attn hover:text-attn")}
    >
      <Star aria-hidden className={cn("size-4", on && "fill-current")} />
      {on ? "On your watchlist" : "Add to watchlist"}
    </button>
  )
}
