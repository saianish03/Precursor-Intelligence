import { X } from "lucide-react"
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react"
import { cn } from "@/lib/format"

/**
 * The citation rail: any evidence id on the page can be marked. Marking scrolls its record into view and keeps the
 * highlight until the reader dismisses it (Escape or the Clear button), so a mark is never lost to a stray hover.
 * Dismissing returns focus to the control that made the mark.
 */
type Mark = {
  marked: string | null
  mark: (id: string) => void
  clear: () => void
  /** The record a chip is previewing (hover or focus), lightly highlighted. */
  peeked: string | null
  peek: (id: string | null) => void
}
const MarkContext = createContext<Mark>({ marked: null, mark: () => {}, clear: () => {}, peeked: null, peek: () => {} })

const RECORD_PREFIX = "rec-"
export const recordDomId = (evidenceId: string) => `${RECORD_PREFIX}${evidenceId.replace(/[^A-Za-z0-9_-]/g, "_")}`
/** An evidence id without its kind and CCN ("2026-01-29:F0600"): unambiguous on one facility's page. */
export const shortId = (evidenceId: string) => evidenceId.split(":").slice(2).join(":")

export function EvidenceProvider({ children }: { children: ReactNode }) {
  // A new object per mark, so marking the same record again scrolls to it again.
  const [target, setTarget] = useState<{ id: string } | null>(null)
  const [peeked, peek] = useState<string | null>(null)
  const from = useRef<HTMLElement | null>(null)
  const mark = useCallback((id: string) => {
    const active = document.activeElement
    if (active instanceof HTMLElement && active !== document.body && !active.id.startsWith(RECORD_PREFIX)) {
      from.current = active
    }
    setTarget({ id })
  }, [])
  const clear = useCallback(() => {
    setTarget(null)
    if (from.current?.isConnected) from.current.focus()
    from.current = null
  }, [])
  // After the render, not in the click: the record may only be drawn by this render (an older or filtered row).
  useEffect(() => {
    if (!target) return
    const el = document.getElementById(recordDomId(target.id))
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
    el?.scrollIntoView({ block: "center", behavior: reduce ? "auto" : "smooth" })
    el?.focus({ preventScroll: true })
  }, [target])
  useEffect(() => {
    // a chip whose preview is open takes the first Escape (it prevents the default), so this one clears the mark
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && !e.defaultPrevented && clear()
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [clear])
  const marked = target?.id ?? null
  const value = useMemo(() => ({ marked, mark, clear, peeked, peek }), [marked, mark, clear, peeked])
  return <MarkContext.Provider value={value}>{children}</MarkContext.Provider>
}

export const useEvidenceMark = () => useContext(MarkContext)

/**
 * Props for the element that holds one record, so a mark can find, focus and highlight it. `summary` is what a chip's
 * preview shows for it: one line in the reader's words.
 */
export function useRecord(evidenceId: string, summary?: string) {
  const { marked, peeked } = useEvidenceMark()
  const on = marked === evidenceId
  const peek = !on && peeked === evidenceId
  return {
    id: recordDomId(evidenceId),
    tabIndex: -1,
    "data-marked": on || undefined,
    "data-peeked": peek || undefined,
    "data-summary": summary,
    className: cn(
      "scroll-mt-24 outline-none transition-colors duration-200",
      // inset: a scrolling table clips an outline drawn outside its rows
      on && "bg-mark outline-2 -outline-offset-2 outline-mark-edge",
      peek && "bg-mark/50",
    ),
  }
}

/**
 * An evidence id as a citation chip; activating it marks its record on the page. Hovering or focusing it previews the
 * record beside the chip and highlights it in place. `preview={false}` for a chip inside its own record.
 */
export function EvidenceChip({
  id,
  label,
  summary,
  preview = true,
}: {
  id: string
  label?: string
  /** The preview's line when the caller has it; otherwise it is read from the record on the page. */
  summary?: string
  preview?: boolean
}) {
  const { marked, mark, peek } = useEvidenceMark()
  const [tip, setTip] = useState<string | null>(null)
  const tipId = useId()
  const on = marked === id
  const open = () => {
    if (!preview) return
    setTip(summary ?? document.getElementById(recordDomId(id))?.dataset.summary ?? "Not shown on this page.")
    peek(id)
  }
  const close = () => {
    if (!tip) return
    setTip(null)
    peek(null)
  }
  return (
    <span className="relative inline-block" onPointerEnter={open} onPointerLeave={close}>
      <button
        type="button"
        onClick={() => mark(id)}
        onFocus={open}
        onBlur={close}
        onKeyDown={(e) => {
          if (e.key === "Escape" && tip) {
            e.preventDefault()
            close()
          }
        }}
        aria-describedby={tip ? tipId : undefined}
        title={preview ? undefined : `Mark the record ${id}`}
        className={cn(
          "rounded-sm px-1.5 py-px font-mono text-[0.75rem] whitespace-nowrap",
          on ? "bg-mark text-ink outline-1 outline-mark-edge" : "bg-link-tint text-link hover:underline",
        )}
      >
        {label ?? id}
      </button>
      {tip && (
        // shortcut: opens below the chip's left edge; a chip at the far right of a narrow screen can push it off-screen
        <span
          role="tooltip"
          id={tipId}
          className="absolute top-full left-0 z-30 mt-1 w-max max-w-[min(18rem,calc(100vw-2rem))] rounded border border-rule bg-paper px-2.5 py-1.5 text-left font-sans text-sm leading-snug text-ink shadow-overlay"
        >
          {tip}
        </span>
      )}
    </span>
  )
}

export function MarkBar() {
  const { marked, clear } = useEvidenceMark()
  // The live region stays in the page while empty, so a screen reader announces each mark as it appears.
  return (
    <div
      className={cn(
        "fixed right-6 bottom-6 z-20",
        marked && "flex items-center gap-3 rounded border border-mark-edge bg-mark px-3 py-2 text-sm shadow-overlay",
      )}
    >
      <span role="status" aria-label="Citation mark">
        {marked && (
          <>
            Marked <code>{marked}</code>
          </>
        )}
      </span>
      {marked && (
        <button type="button" onClick={clear} className="inline-flex items-center gap-1 font-semibold hover:underline">
          <X aria-hidden className="size-3.5" /> Clear
        </button>
      )}
    </div>
  )
}
