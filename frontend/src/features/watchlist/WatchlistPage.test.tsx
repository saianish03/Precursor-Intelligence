import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"
import book from "../../../fixtures/portfolio_book.json"
import overview from "../../../fixtures/overview.json"

const KEY = "precursor-fixture-watchlist"
const watch = (ccns: string[]) => localStorage.setItem(KEY, JSON.stringify({ ccns, saved_at: new Date().toISOString() }))
const railLink = () => within(screen.getByRole("navigation", { name: "Primary" })).getByRole("link", { name: /Your watchlist/ })

afterEach(() => localStorage.clear())

describe("your watchlist", () => {
  it("when empty, offers this month's 5 riskiest homes, and counts them in the rail", async () => {
    const user = userEvent.setup()
    renderAt("/watchlist")
    expect(await screen.findByText("Your watchlist is empty")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Browse facilities" })).toHaveAttribute("href", "/facilities")
    await user.click(screen.getByRole("button", { name: "Add this month's 5 riskiest homes" }))
    const table = await screen.findByRole("table", { name: "Watched facilities" })
    expect(within(table).getAllByRole("row")).toHaveLength(6)
    expect(railLink()).toHaveTextContent("5")
  })

  it("sums the list up: KPIs, the riskiest, where it sits by tenth and chain, and every watched facility", async () => {
    const riskiest = overview.riskiest.slice(0, 3)
    watch(riskiest.map((r) => r.ccn))
    renderAt("/watchlist")
    expect(await screen.findByRole("heading", { level: 1, name: "Your watchlist" })).toBeInTheDocument()
    expect(screen.getByText(/Saved to your account; kept 45 days after your last visit\./)).toBeInTheDocument()
    expect(await screen.findByText("Facilities watched")).toBeInTheDocument()
    expect(within(screen.getByText("Facilities watched").parentElement!).getByText("3", { selector: ".sr-only" })).toBeInTheDocument()
    expect(screen.getByText("In the riskiest tenth")).toBeInTheDocument()
    const top = screen.getByRole("region", { name: "Highest risk on your watchlist" })
    expect(within(top).getByRole("link", { name: "Palm Garden of Mattoon" })).toBeInTheDocument()
    expect(within(top).getByText(/About 9 in 10 chance of a G to L citation within 12 months/)).toBeInTheDocument()
    const sits = screen.getByRole("region", { name: "Where your watchlist sits" })
    expect(within(sits).getByText("facilities by tenth of the month, riskiest on the right")).toBeInTheDocument()
    // the least risky tenth on the left and the riskiest on the right, as the decile meter runs
    const tenths = within(sits).getAllByText(/tenth: \d+$/).map((el) => el.textContent)
    expect(tenths).toHaveLength(10)
    expect(tenths[0]).toMatch(/^Least risky tenth: /)
    expect(tenths[9]).toBe("Riskiest tenth: 3")
    expect(within(sits).getByRole("heading", { name: "Chains on your watchlist" })).toBeInTheDocument()
    expect(within(screen.getByRole("table", { name: "Watched facilities" })).getAllByRole("row")).toHaveLength(4)
  })

  it("removes a facility from its star, and the rail count follows", async () => {
    const user = userEvent.setup()
    watch(overview.riskiest.slice(0, 2).map((r) => r.ccn))
    renderAt("/watchlist")
    const table = await screen.findByRole("table", { name: "Watched facilities" })
    await user.click(within(table).getAllByRole("button", { name: "Remove from your watchlist" })[0]!)
    await waitFor(() => expect(within(screen.getByRole("table", { name: "Watched facilities" })).getAllByRole("row")).toHaveLength(2))
    expect(railLink()).toHaveTextContent("1")
  })

  it("writes a book brief of the list on the same page", async () => {
    const user = userEvent.setup()
    watch(book)
    renderAt("/watchlist")
    await user.click(await screen.findByRole("button", { name: "Write a book brief for these" }))
    expect(await screen.findByRole("article")).toBeInTheDocument()
    // a star changed while the brief is open keeps the brief of the list it was asked for: no new live run
    const table = screen.getByRole("table", { name: "Watched facilities" })
    await user.click(within(table).getAllByRole("button", { name: "Remove from your watchlist" })[0]!)
    await waitFor(() => expect(within(screen.getByRole("table", { name: "Watched facilities" })).getAllByRole("row")).toHaveLength(12))
    expect(screen.getByRole("article")).toBeInTheDocument()
    expect(screen.queryByText(/Couldn't load the book brief/)).not.toBeInTheDocument()
  })
})

describe("stars elsewhere", () => {
  it("a Facilities row's star adds it, and the rail counts it", async () => {
    const user = userEvent.setup()
    renderAt("/facilities")
    const table = await screen.findByRole("table", { name: /Facilities/ })
    const star = within(table).getAllByRole("button", { name: "Add to your watchlist" })[0]!
    await user.click(star)
    expect(within(table).getAllByRole("button", { name: "Remove from your watchlist" })[0]).toHaveAttribute("aria-pressed", "true")
    expect(railLink()).toHaveTextContent("1")
  })

  it("the facility page's watch button adds it and says so", async () => {
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    await user.click(await screen.findByRole("button", { name: "Add to watchlist" }))
    expect(screen.getByRole("button", { name: "On your watchlist" })).toHaveAttribute("aria-pressed", "true")
    expect(screen.getByRole("status", { name: "Notifications" })).toHaveTextContent("Added to your watchlist")
  })
})
