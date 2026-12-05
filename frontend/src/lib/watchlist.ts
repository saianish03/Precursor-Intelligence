import { useQuery, useQueryClient, type QueryClient } from "@tanstack/react-query"
import { api, ApiError, call, type Schemas } from "@/api/client"
import { toast } from "@/components/Toast"

type Saved = Schemas["Watchlist"]

const KEY = ["watchlist"]
export const WATCHLIST_MAX = 100

/**
 * The saved list. The bucket deletes a watchlist 45 days after its last save, so the first visit of each day saves the
 * same list again: it lasts 45 days after the reader's last visit, and nobody is asked to save anything.
 */
async function load(): Promise<Saved> {
  const saved = await call(api.GET("/api/v1/watchlist"))
  const today = new Date().toDateString()
  if (!saved.saved_at || !saved.ccns.length || new Date(saved.saved_at).toDateString() === today) return saved
  // shortcut: if this keep-alive save fails, the list still shows and tomorrow's visit tries again
  return call(api.PUT("/api/v1/watchlist", { body: { ccns: saved.ccns } })).catch(() => saved)
}

// Saves go out one after another, so quick clicks reach the API in order and no star is lost.
let queue: Promise<unknown> = Promise.resolve()
let pending = 0

function save(client: QueryClient, ccns: string[], done: string) {
  client.setQueryData<Saved>(KEY, (old) => ({ saved_at: null, expires_at: null, ...old, ccns }))
  toast(done)
  pending++
  queue = queue
    .then(() => call(api.PUT("/api/v1/watchlist", { body: { ccns } })))
    .then((saved) => {
      if (--pending === 0) client.setQueryData(KEY, saved)
    })
    .catch((e: unknown) => {
      toast(e instanceof ApiError ? e.message : "Your watchlist couldn't be saved. Try again.")
      if (--pending === 0) void client.invalidateQueries({ queryKey: KEY })
    })
}

/** The signed-in reader's watchlist (TASKS.md, Shared names): watched CCNs, newest first, at most 100. */
export function useWatchlist() {
  const client = useQueryClient()
  const { data, status, error } = useQuery({ queryKey: KEY, queryFn: load, staleTime: Infinity, retry: false })
  const ccns = data?.ccns ?? []
  // A change waits for the saved list, so a click before it loads can't overwrite it with a list of one.
  const ready = async () => {
    try {
      await client.ensureQueryData({ queryKey: KEY, queryFn: load })
      return true
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Your watchlist couldn't be loaded. Try again.")
      return false
    }
  }
  // Read right before a change, not when the load answered: several clicks can wait on one load, and each must build
  // on the change saved just before it.
  const latest = () => client.getQueryData<Saved>(KEY)?.ccns ?? []
  return {
    ccns,
    /** "pending" until the saved list has loaded, so a page doesn't show an empty list that isn't */
    status,
    error,
    has: (ccn: string) => ccns.includes(ccn),
    toggle: async (ccn: string) => {
      if (!(await ready())) return
      const list = latest()
      if (list.includes(ccn)) return save(client, list.filter((c) => c !== ccn), "Removed from your watchlist")
      if (list.length >= WATCHLIST_MAX) return toast(`Your watchlist holds up to ${WATCHLIST_MAX} facilities`)
      save(client, [ccn, ...list], "Added to your watchlist")
    },
    add: async (more: string[]) => {
      if (!(await ready())) return
      const list = latest()
      const added = more.filter((c) => !list.includes(c)).slice(0, WATCHLIST_MAX - list.length)
      if (!added.length) return toast("Already on your watchlist")
      save(client, [...added, ...list], `Added ${added.length} ${added.length === 1 ? "facility" : "facilities"} to your watchlist`)
    },
    clear: async () => {
      if (await ready()) save(client, [], "Your watchlist is empty")
    },
  }
}
