import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { api } from "@/api/client"
import { Toaster } from "@/components/Toast"
import { fixtureFetch } from "../../fixtures/server"
import { useWatchlist } from "./watchlist"

// The fixture server keeps the saved list here (fixtures/server.ts), as the API keeps it in the bucket.
const KEY = "precursor-fixture-watchlist"
const saved = async () => (await (await fixtureFetch("/api/v1/watchlist")).json()) as { ccns: string[]; saved_at: string | null }

function Harness() {
  const w = useWatchlist()
  return (
    <>
      <p data-testid="list">{w.ccns.join(",")}</p>
      {["145584", "145427", "145337"].map((c) => (
        <button key={c} type="button" onClick={() => w.toggle(c)}>
          {w.has(c) ? `Unwatch ${c}` : `Watch ${c}`}
        </button>
      ))}
      <button type="button" onClick={() => w.add(["145584", "145427"])}>
        Add two
      </button>
      <Toaster />
    </>
  )
}

const renderHarness = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <Harness />
    </QueryClientProvider>,
  )

afterEach(() => {
  localStorage.clear()
  vi.restoreAllMocks()
})

describe("the watchlist", () => {
  it("adds a facility first and removes it, saving the whole list each time, and says so", async () => {
    const user = userEvent.setup()
    renderHarness()
    await user.click(await screen.findByRole("button", { name: "Watch 145584" }))
    await user.click(screen.getByRole("button", { name: "Watch 145427" }))
    expect(screen.getByTestId("list")).toHaveTextContent("145427,145584")
    expect(screen.getByRole("status", { name: "Notifications" })).toHaveTextContent("Added to your watchlist")
    await waitFor(async () => expect((await saved()).ccns).toEqual(["145427", "145584"]))
    await user.click(screen.getByRole("button", { name: "Unwatch 145584" }))
    expect(screen.getByRole("status", { name: "Notifications" })).toHaveTextContent("Removed from your watchlist")
    await waitFor(async () => expect((await saved()).ccns).toEqual(["145427"]))
  })

  it("keeps every star clicked before the saved list has loaded", async () => {
    const user = userEvent.setup()
    // the first load is slow, as on a cold start: every click waits for it, then each builds on the one before
    const get = api.GET.bind(api) as (...args: unknown[]) => ReturnType<typeof api.GET>
    let loads = 0
    vi.spyOn(api, "GET").mockImplementation((async (...args: unknown[]) => {
      if (loads++ === 0) await new Promise((r) => setTimeout(r, 80))
      return get(...args)
    }) as unknown as typeof api.GET)
    renderHarness()
    for (const c of ["145584", "145427", "145337"]) await user.click(screen.getByRole("button", { name: `Watch ${c}` }))
    await waitFor(async () => expect((await saved()).ccns).toEqual(["145337", "145427", "145584"]))
    await new Promise((r) => setTimeout(r, 120))
    expect((await saved()).ccns).toEqual(["145337", "145427", "145584"])
  })

  it("lands quick clicks in order, so no star is lost", async () => {
    const user = userEvent.setup()
    renderHarness()
    await screen.findByRole("button", { name: "Watch 145584" })
    // the first save is slow, as on a real network: sent at once, the later saves would land before it and be undone
    const put = api.PUT.bind(api)
    let calls = 0
    vi.spyOn(api, "PUT").mockImplementation((async (...args: Parameters<typeof put>) => {
      if (calls++ === 0) await new Promise((r) => setTimeout(r, 60))
      return put(...args)
    }) as typeof api.PUT)
    for (const c of ["145584", "145427", "145337"]) await user.click(screen.getByRole("button", { name: `Watch ${c}` }))
    await waitFor(() => expect(calls).toBe(3))
    await new Promise((r) => setTimeout(r, 120)) // past the slow first save, so a late overwrite would show
    expect((await saved()).ccns).toEqual(["145337", "145427", "145584"])
    expect(screen.getByTestId("list")).toHaveTextContent("145337,145427,145584")
  })

  it("adds several at once, skipping the ones already watched", async () => {
    const user = userEvent.setup()
    localStorage.setItem(KEY, JSON.stringify({ ccns: ["145427"], saved_at: new Date().toISOString() }))
    renderHarness()
    await screen.findByRole("button", { name: "Unwatch 145427" })
    await user.click(screen.getByRole("button", { name: "Add two" }))
    expect(screen.getByRole("status", { name: "Notifications" })).toHaveTextContent("Added 1 facility to your watchlist")
    await waitFor(async () => expect((await saved()).ccns).toEqual(["145584", "145427"]))
  })

  it("holds at most 100", async () => {
    const user = userEvent.setup()
    const full = Array.from({ length: 100 }, (_, i) => String(200000 + i))
    localStorage.setItem(KEY, JSON.stringify({ ccns: full, saved_at: new Date().toISOString() }))
    renderHarness()
    await user.click(await screen.findByRole("button", { name: "Watch 145584" }))
    expect(screen.getByRole("status", { name: "Notifications" })).toHaveTextContent("Your watchlist holds up to 100 facilities")
    expect((await saved()).ccns).toEqual(full)
  })

  it("saves the same list again on the first visit of a day, so it lasts 45 days after the last visit", async () => {
    const yesterday = new Date(Date.now() - 24 * 3600 * 1000).toISOString()
    localStorage.setItem(KEY, JSON.stringify({ ccns: ["145584"], saved_at: yesterday }))
    renderHarness()
    await screen.findByRole("button", { name: "Unwatch 145584" })
    await waitFor(async () => expect(new Date((await saved()).saved_at ?? 0).toDateString()).toBe(new Date().toDateString()))
    expect((await saved()).ccns).toEqual(["145584"])
  })

  it("says when a save fails and goes back to the saved list", async () => {
    const user = userEvent.setup()
    renderHarness()
    await screen.findByRole("button", { name: "Watch 145584" })
    vi.spyOn(api, "PUT").mockRejectedValueOnce(new TypeError("offline"))
    await user.click(screen.getByRole("button", { name: "Watch 145584" }))
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Notifications" })).toHaveTextContent("The server could not be reached. Check your connection and try again."),
    )
    await waitFor(() => expect(screen.getByTestId("list")).toHaveTextContent(/^$/))
  })
})
