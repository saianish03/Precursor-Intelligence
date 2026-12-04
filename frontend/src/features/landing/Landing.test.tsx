import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { createRef } from "react"
import { Landing } from "./Landing"

// What the fixture server answers this test (the recorded summary by default).
const server = vi.hoisted(() => ({ answer: null as null | (() => Promise<Response>) }))
vi.mock("../../../fixtures/server", async (original) => {
  const real = await original<typeof import("../../../fixtures/server")>()
  return { ...real, fixtureFetch: (input: Request) => (server.answer ? server.answer() : real.fixtureFetch(input)) }
})

function renderLanding() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <Landing heroButton={createRef()} closeButton={createRef()} signInProblem={null} />
    </QueryClientProvider>,
  )
  return userEvent.setup()
}

const chip = (d: number) => screen.getByRole("button", { name: `tenth ${d}` })

describe("Landing", () => {
  beforeEach(() => {
    server.answer = null
  })

  it("states the month's claim from the live summary, its chips marking their tenth until Escape", async () => {
    const user = renderLanding()
    const claim = await screen.findByRole("heading", { level: 1, name: /riskiest tenth of U.S. nursing homes/ })
    expect(claim).toHaveTextContent("averages a 59% chance tenth 1 of a serious CMS citation within a year")
    expect(claim).toHaveTextContent("The least risky tenth averages 7% tenth 10")
    expect(screen.getByText(/From the November 2026 scores, model version 3\./)).toBeInTheDocument()
    expect(chip(1)).toHaveAttribute("aria-pressed", "true")

    await user.click(chip(10))
    expect(chip(10)).toHaveAttribute("aria-pressed", "true")
    expect(chip(1)).toHaveAttribute("aria-pressed", "false")
    expect(document.getElementById("tenth-10")).toHaveClass("bg-mark")
    expect(screen.getByText("Marked: least risky tenth, average 0.065 across 1,468 homes.")).toBeInTheDocument()

    await user.keyboard("{Escape}")
    expect(chip(10)).toHaveAttribute("aria-pressed", "false")
    expect(document.getElementById("tenth-10")).not.toHaveClass("bg-mark")
  })

  it("shows the held-out test's figures and ranks the model against the simple rules", async () => {
    renderLanding()
    await screen.findByText("homes scored for November 2026")
    expect(screen.getByText("14,681")).toBeInTheDocument()
    expect(screen.getByText("56%")).toBeInTheDocument()
    expect(screen.getByText("2.2×")).toBeInTheDocument()
    const tested = screen.getByRole("region", { name: "How it's tested" })
    const rows = within(tested).getAllByRole("row").slice(1)
    expect(rows.map((r) => r.textContent)).toEqual([
      "Precursor's model0.470",
      "Severity of the last 24 months' citations0.390",
      "CMS star rating0.329",
      "Any G to L citation before0.308",
    ])
    expect(within(tested).getByText(/95% interval: 0\.454 to 0\.486/)).toBeInTheDocument()
    // every figure opens the record it rests on
    expect(screen.getByRole("link", { name: "56%" })).toHaveAttribute("href", "#tested")
    expect(screen.getByRole("link", { name: "14,681" })).toHaveAttribute("href", "#register")
    expect(screen.getByRole("link", { name: "2.8 percentage points" })).toHaveAttribute("href", "#calibration")
    expect(document.getElementById("calibration")).toHaveTextContent("expected calibration error 0.028")
  })

  it("still pitches and signs in when the summary can't be read", async () => {
    server.answer = async () =>
      new Response(JSON.stringify({ error: { code: "evidence_unavailable", message: "Not now.", request_id: "r1" } }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      })
    renderLanding()
    expect(
      await screen.findByRole("heading", { level: 1, name: /Every U.S. nursing home's chance of a serious CMS citation/ }),
    ).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "See this month's scores" })).toBeInTheDocument()
    expect(screen.getByRole("region", { name: "What is estimated" })).toBeInTheDocument()
    expect(screen.queryByRole("region", { name: "How it's tested" })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /tenth/ })).not.toBeInTheDocument()
  })
})
