import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"

describe("pages on recorded data", () => {
  it("this month lists the riskiest facilities and the month and model they come from", async () => {
    renderAt("/")
    expect(await screen.findByRole("heading", { level: 1, name: "October 2026" })).toBeInTheDocument()
    expect(await screen.findByRole("link", { name: "Palm Garden of Mattoon" })).toBeInTheDocument()
    expect(screen.getByText("Gold data not verified")).toBeInTheDocument()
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
    expect(within(gates).getByText(/34 slice values compared, 68 tests, 0 rejected by BH/)).toBeInTheDocument()
    expect(screen.getByText((_, el) => el?.tagName === "P" && el.textContent === "Run vm-retrain-2 promoted model v2: every gate passed.")).toBeInTheDocument()
    expect(screen.getByText("staffing_rating_fn", { exact: false })).toBeInTheDocument()
    expect(screen.getByText(/chance level, as expected when nothing leaks the label/)).toBeInTheDocument()
  })

  it("model health shows the states furthest off after shrinkage, against the configured limit", async () => {
    renderAt("/model")
    const states = await screen.findByRole("table", { name: "States with the largest shrunk observed minus expected rate" })
    const first = within(states).getAllByRole("row")[1]!
    expect(within(first).getByText("OR")).toBeInTheDocument()
    expect(within(first).getByText("-0.137")).toBeInTheDocument()
    expect(within(first).getByText("-0.185")).toBeInTheDocument()
    expect(screen.getByText(/16 of 49 states are more than 0\.05 off after shrinkage/)).toBeInTheDocument()
  })
})
