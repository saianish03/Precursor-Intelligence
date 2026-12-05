import { useSyncExternalStore } from "react"

// One short message at a time, from anywhere in the app (a star, a failed save); the newest replaces the last.
let message: { text: string; id: number } | null = null
let timer: ReturnType<typeof setTimeout> | undefined
const listeners = new Set<() => void>()
const emit = () => listeners.forEach((l) => l())

export function toast(text: string) {
  message = { text, id: (message?.id ?? 0) + 1 }
  emit()
  clearTimeout(timer)
  timer = setTimeout(() => {
    message = null
    emit()
  }, 2400)
}

const subscribe = (l: () => void) => {
  listeners.add(l)
  return () => listeners.delete(l)
}

/** Where toasts show, once in the app. The status region is always there, so a screen reader hears each message. */
export function Toaster() {
  const m = useSyncExternalStore(subscribe, () => message)
  return (
    <div role="status" aria-label="Notifications" className="pointer-events-none fixed inset-x-0 bottom-6 z-40 flex justify-center px-4 print:hidden">
      {m && (
        <p key={m.id} className="animate-rise rounded-lg bg-night px-4 py-2.5 ring-1 ring-on-navy/15 text-sm font-semibold text-on-navy shadow-overlay">
          {m.text}
        </p>
      )}
    </div>
  )
}
