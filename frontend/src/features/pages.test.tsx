import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"

describe("pages on recorded data", () => {
  it("this month lists the riskiest facilities and the month and model they come from", async () => {
    renderAt("/")
    // the first page of a cold run imports the whole app, and the shell also loads the watchlist: give it time
    expect(await screen.findByRole("heading", { level: 1, name: "November 2026" }, { timeout: 3000 })).toBeInTheDocument()
    expect(await screen.findByRole("link", { name: "Palm Garden of Mattoon" })).toBeInTheDocument()
    // gold is verified this month, so the freshness line flags only the two skewed features
    expect(screen.queryByText("Gold data not verified")).not.toBeInTheDocument()
    expect(screen.getByRole("link", { name: "2 data flags" })).toBeInTheDocument()
  })

  it("facilities search shows an empty state when nothing matches", async () => {
    const user = userEvent.setup()
    renderAt("/facilities")
    await user.type(await screen.findByLabelText("Name, city or CCN"), "no such facility anywhere{Enter}")
    expect(await screen.findByText("No facilities match")).toBeInTheDocument()
  })

  it("model health reports the test-month PR-AUC and the gates of the run that registered the model", async () => {
    renderAt("/model")
    expect(await screen.findByText(/^0\.470 \(95% CI 0\.454 to 0\.486\)$/)).toBeInTheDocument()
    const gates = screen.getByRole("table", { name: "Promotion gates of the run that registered this model" })
    expect(within(gates).getAllByText("Passed")).toHaveLength(7)
    expect(within(gates).getByText(/38 slice values compared, 76 tests, 14 rejected by BH/)).toBeInTheDocument()
    expect(screen.getByText((_, el) => el?.tagName === "P" && el.textContent === "The run of Dec 3, 2026 promoted model v3: every gate passed.")).toBeInTheDocument()
    expect(screen.getByText((_, el) => el?.tagName === "P" && el.textContent === "Run ID asset_triggered__2026-12-03T22:27:00.777235+00:00_ysmUp1iM")).toBeInTheDocument()
    expect(
      within(gates).getByText(
        "14 of the 76 comparisons with the champion are significantly worse (Benjamini-Hochberg, 5%), each by less than the gate's limit, so none fails it.",
      ),
    ).toBeInTheDocument()
    expect(screen.getByText("staffing_rating_fn", { exact: false })).toBeInTheDocument()
    expect(screen.getByText(/chance level, as expected when nothing leaks the label/)).toBeInTheDocument()
  })

  it("model health shows the states furthest off after shrinkage, against the configured limit", async () => {
    renderAt("/model")
    const states = await screen.findByRole("table", { name: "States with the largest shrunk observed minus expected rate" })
    const first = within(states).getAllByRole("row")[1]!
    expect(within(first).getByText("Louisiana")).toBeInTheDocument()
    expect(within(first).getByText("−14.5 pts")).toBeInTheDocument()
    expect(within(first).getByText("−16.5 pts")).toBeInTheDocument()
    expect(screen.getByText(/19 of 49 states are more than 5 points off after shrinkage/)).toBeInTheDocument()
  })

  it("the home page leads with the month's totals, and every sign-in button opens the dashboard", async () => {
    renderAt("/home")
    const figures = await screen.findByRole("region", { name: "Key figures" })
    expect(await within(figures).findByText("nursing homes scored, Nov 2026")).toBeInTheDocument()
    expect(figures).toHaveTextContent("14,681")
    expect(screen.getAllByRole("button", { name: "Open dashboard" }).length).toBeGreaterThan(0)
    expect(screen.queryByRole("button", { name: /^Sign in$|Request access/ })).not.toBeInTheDocument()
  })

  it("the watchlist starts empty and offers this month's 5 riskiest homes", async () => {
    renderAt("/watchlist")
    expect(await screen.findByText("Your watchlist is empty")).toBeInTheDocument()
    expect(await screen.findByRole("button", { name: "Add this month's 5 riskiest homes" })).toBeEnabled()
    localStorage.clear()
  })

  it("AI agents lists the four agents in production", async () => {
    renderAt("/agents")
    const table = await screen.findByRole("table", { name: "The AI agents in production" })
    expect(within(table).getAllByRole("row")).toHaveLength(5)
  })

  it("methodology says what the score is, what it is not, and where its data comes from", async () => {
    renderAt("/method")
    for (const name of ["What the score is", "What the score is not", "Data sources"]) {
      expect(await screen.findByRole("region", { name })).toBeInTheDocument()
    }
    expect(screen.getByText(/It is not a prediction of an insurance claim\./)).toBeInTheDocument()
  })
})

