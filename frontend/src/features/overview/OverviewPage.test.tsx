import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"
import status from "../../../fixtures/status.json"

const kpi = async (label: string) => within((await screen.findByText(label)).parentElement!)

describe("portfolio overview", () => {
  it("leads with the month and four headline figures, the fourth the state with most homes in the riskiest tenth", async () => {
    renderAt("/")
    expect(await screen.findByRole("heading", { level: 1, name: "November 2026" })).toBeInTheDocument()
    expect((await kpi("Facilities scored")).getByText("14,681", { selector: ".sr-only" })).toBeInTheDocument()
    expect((await kpi("Average in the riskiest tenth")).getByText("59.4%", { selector: ".sr-only" })).toBeInTheDocument()
    expect((await kpi("Base rate, held-out month")).getByText("25.4%", { selector: ".sr-only" })).toBeInTheDocument()
    const il = await kpi("Illinois homes in the riskiest tenth")
    expect(il.getByText("449", { selector: ".sr-only" })).toBeInTheDocument()
    expect(il.getByText("67.7% of the 663 scored there")).toBeInTheDocument()
    // status.json flags skew:state_gplus_rate_12m, a state feature
    expect(il.getByRole("link", { name: "State data flagged" })).toHaveAttribute("href", "/model#drift")
  })

  it("shows no flag on the state figure when no state feature is flagged", async () => {
    const flags = status.flags
    status.flags = ["skew:staffing_rating_fn"]
    try {
      renderAt("/")
      const il = await kpi("Illinois homes in the riskiest tenth")
      expect(il.getByText("67.7% of the 663 scored there")).toBeInTheDocument()
      expect(il.queryByRole("link", { name: /State data flagged/ })).not.toBeInTheDocument()
    } finally {
      status.flags = flags
    }
  })

  it("lists the 5 states with the largest share, and a picked state's 5 riskiest homes", async () => {
    const user = userEvent.setup()
    renderAt("/")
    const panel = await screen.findByRole("region", { name: "Risk overview" })
    // the side list's buttons, not the map's hidden list of every state
    const side = async () => within(await within(panel).findByRole("list", { name: "Highest share" })).getAllByRole("button")
    const states = await side()
    expect(states.map((b) => b.textContent?.split(/\d/)[0])).toEqual([
      "Delaware",
      "Illinois",
      "South Dakota",
      "Rhode Island",
      "Montana",
    ])
    await user.click(states[1]!)
    expect(await within(panel).findByText("Top 5 in Illinois")).toBeInTheDocument()
    expect(within(panel).getByText("67.7% of 663 homes in the riskiest tenth · average 57.8%")).toBeInTheDocument()
    expect(await within(panel).findAllByRole("link")).toHaveLength(5)
    await user.click(within(panel).getByRole("button", { name: "‹ All states" }))
    expect(await side()).toHaveLength(5)
  })

  it("ranks the 10 riskiest facilities, and a facility opened there leads back to the overview", async () => {
    const user = userEvent.setup()
    renderAt("/")
    const table = await screen.findByRole("table", { name: "The 10 riskiest facilities this month" })
    expect(within(table).getAllByRole("row")).toHaveLength(11)
    expect(screen.getByRole("link", { name: "Search all facilities" })).toHaveAttribute("href", "/facilities")
    await user.click(within(table).getByRole("link", { name: "Palm Garden of Mattoon" }))
    const back = within(await screen.findByRole("navigation", { name: "Breadcrumb" })).getByRole("link")
    expect(back).toHaveTextContent("Portfolio overview")
    expect(back).toHaveAttribute("href", "/")
    expect(screen.getByText("1 of 10")).toBeInTheDocument()
  })

  it("names the states and chains, each linking to its facilities", async () => {
    renderAt("/")
    const states = await screen.findByRole("table", { name: "States ranked by facilities in the riskiest tenth" })
    expect(within(states).getByRole("link", { name: "Illinois" })).toHaveAttribute("href", "/facilities?state=IL&decile=1")
    const chains = screen.getByRole("table", { name: "Chains ranked by the expected number of facilities with a G to L citation" })
    expect(within(chains).getByRole("link", { name: "The Ensign Group" })).toHaveAttribute("href", "/facilities?chain=507")
  })
})
