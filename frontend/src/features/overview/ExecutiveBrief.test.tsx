import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import overview from "../../../fixtures/overview.json"
import status from "../../../fixtures/status.json"
import { displayName, fmtInt, fmtPct } from "@/lib/format"
import { stateName } from "@/lib/states"
import { ExecutiveBrief } from "./ExecutiveBrief"

// What the fixture server answers this test (the recordings by default).
const server = vi.hoisted(() => ({
  answer: null as null | (() => Promise<Response>),
}))
vi.mock("../../../fixtures/server", async (original) => {
  const real = await original<typeof import("../../../fixtures/server")>()
  return {
    ...real,
    fixtureFetch: (input: Request) => (server.answer ? server.answer() : real.fixtureFetch(input)),
  }
})

function renderBrief() {
  const router = createMemoryRouter([{ path: "/", element: <ExecutiveBrief /> }])
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  )
}

describe("the executive brief", () => {
  beforeEach(() => {
    server.answer = null
  })

  it("is a white panel built from this month's numbers, with no AI part", async () => {
    renderBrief()
    const brief = screen.getByRole("region", { name: "Executive brief" })
    expect(within(brief).getByText("from this month's numbers, no AI")).toBeInTheDocument()
    expect(brief.closest(".ai-panel")).toBeNull()
    expect(await within(brief).findByRole("heading", { name: /Book position/ })).toBeInTheDocument()
    expect(within(brief).queryByText(/Recommended focus|Regenerate|AI interpretation/)).not.toBeInTheDocument()
    expect(within(brief).getByRole("link", { name: "Facilities" })).toHaveAttribute("href", "/facilities")
  })

  it("takes every number from the overview and the status", async () => {
    renderBrief()
    const top = overview.deciles.find((d) => d.risk_decile === 1)!
    const low = overview.deciles.find((d) => d.risk_decile === 10)!
    const position = await screen.findByText(new RegExp(`^${fmtInt(status.n_facilities)} facilities scored for`))
    expect(position).toHaveTextContent(`averages a ${fmtPct(top.mean_p)} chance of a serious citation`)
    expect(position).toHaveTextContent(`${Math.round(top.mean_p / low.mean_p)} times the least risky tenth`)
    expect(position).toHaveTextContent(`On the held-out month, ${fmtPct(status.base_rate)} of facilities were cited.`)

    const [a, b] = overview.states.filter((x) => x.state).sort((x, y) => y.n_top_decile - x.n_top_decile)
    const chain = [...overview.chains].sort(
      (x, y) => y.expected_facilities_with_event - x.expected_facilities_with_event,
    )[0]!
    const where = screen.getByText(/has the most facilities in the national riskiest tenth/)
    expect(where).toHaveTextContent(
      `${stateName(a!.state!)} has the most facilities in the national riskiest tenth: ${fmtInt(a!.n_top_decile)} of its ${fmtInt(a!.n)} homes`,
    )
    expect(where).toHaveTextContent(`${stateName(b!.state!)} follows with ${fmtInt(b!.n_top_decile)} of its`)
    expect(where).toHaveTextContent(
      `${displayName(chain.chain_name!)} carries the most expected citations (${chain.expected_facilities_with_event.toFixed(1)} across`,
    )
  })

  it("says so when the month can't be read", async () => {
    server.answer = async () =>
      new Response(
        JSON.stringify({
          error: { code: "bad_request", message: "No.", request_id: "r1" },
        }),
        {
          status: 400,
          headers: { "Content-Type": "application/json" },
        },
      )
    renderBrief()
    expect(await screen.findByText(/can't be read right now, so there is no brief/)).toBeInTheDocument()
  })
})
