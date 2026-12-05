import { cn } from "@/lib/format"

/** A state's column on the map: `value` from 0 to 1 sets its height, `label` is the tooltip's second line. */
export type StateValue = { state: string; value: number; label: string }

type HoloMapProps = {
  states: StateValue[]
  onPickState?: (state: string) => void
  selected?: string | null
  autoSway?: boolean
  ctrlZoom?: boolean
  className?: string
}

/** Stub until PR 5 draws the map: a night box of the map's size, with the same props. */
export function HoloMap({ className }: HoloMapProps) {
  return (
    <div className={cn("grid h-[420px] place-items-center rounded-panel bg-night text-rail-text", className)}>Risk map</div>
  )
}
