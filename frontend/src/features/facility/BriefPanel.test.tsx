import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { MemoryRouter } from "react-router"
import { EvidenceProvider } from "@/components/evidence"
import recorded from "../../../fixtures/brief/145584-citations.json"
import { BriefPanel } from "./BriefPanel"

// Every request the panel makes, and what the fixture server answers this test (the recorded brief by default).
const server = vi.hoisted(() => ({
  requests: [] as { path: string; body: string }[],
  answer: null as null | (() => Promise<Response>),
}))
vi.mock("../../../fixtures/server", async (original) => {
  const real = await original<typeof import("../../../fixtures/server")>()
  return {
    ...real,
    fixtureFetch: async (input: Request) => {
      server.requests.push({ path: new URL(input.url).pathname, body: await input.clone().text() })
      return server.answer ? server.answer() : real.fixtureFetch(input)
    },
  }
})

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })

function renderPanel() {
  server.requests = []
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <EvidenceProvider>
          <BriefPanel ccn="145584" />
        </EvidenceProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  )
  return userEvent.setup()
}

const write = () => screen.getByRole("button", { name: "Write the brief" })

describe("BriefPanel", () => {
  beforeEach(() => {
    server.answer = null
  })

  it("asks for nothing until the reader writes a brief", () => {
    renderPanel()
    expect(write()).toBeEnabled()
    expect(screen.getByText(/a new one takes up to a minute/)).toBeInTheDocument()
    expect(server.requests).toEqual([])
  })

  it("writes the chosen question's brief, its sections citing their records", async () => {
    const user = renderPanel()
    await user.selectOptions(screen.getByLabelText("Question"), "Recent citations, in depth")
    await user.click(write())
    const brief = await screen.findByRole("article")
    expect(server.requests).toEqual([
      { path: "/api/v1/facilities/145584/brief", body: JSON.stringify({ question_type: "citations" }) },
    ])
    expect(within(brief).getByText(recorded.summary)).toBeInTheDocument()
    expect(within(brief).getAllByRole("heading").map((h) => h.textContent)).toEqual([
      "Recent citations",
      "Penalties",
      "What to look at",
    ])
    // 116 citations: the first three as chips, the rest behind "more"
    const cited = recorded.sections[0]?.evidence_ids.length ?? 0
    const citations = within(brief).getByText("Recent citations").closest("section") as HTMLElement
    await user.click(within(citations).getByRole("button", { name: `${cited - 3} more` }))
    expect(within(citations).getAllByRole("button")).toHaveLength(cited)
    expect(within(brief).getByText(/Regulatory risk, not a claims prediction\. Recent citations, in depth/)).toBeInTheDocument()
  })

  it("marks a brief the fixed template wrote, and not one the model wrote", async () => {
    const user = renderPanel()
    await user.click(write())
    expect(await screen.findByText("Written by the fixed template")).toBeInTheDocument()
    expect(
      screen.getByText(/The records in fixed sentences, with nothing added\. The AI's answer wasn't used this time: it didn't pass the checks or didn't finish in time\./),
    ).toBeInTheDocument()

    server.answer = async () => json({ ...recorded, question_type: "penalties", fallback: false })
    await user.selectOptions(screen.getByLabelText("Question"), "Penalties, in depth")
    await user.click(write())
    await screen.findByText(/Penalties, in depth, from CMS data/)
    expect(screen.queryByText("Written by the fixed template")).not.toBeInTheDocument()
  })

  it("says it is writing, and the button waits, while a brief is on its way", async () => {
    server.answer = () => new Promise(() => {})
    const user = renderPanel()
    await user.click(write())
    expect(await screen.findByRole("status")).toHaveTextContent("Writing the brief: overview")
    expect(write()).toBeDisabled()
  })

  it("says when the daily cap lifts, with no retry", async () => {
    server.answer = async () =>
      json(
        { error: { code: "daily_cap", message: "Today's limit of AI answers is reached.", request_id: "r1", retry_after_s: 5400 } },
        429,
      )
    const user = renderPanel()
    await user.click(write())
    const notice = await screen.findByRole("status")
    expect(notice).toHaveTextContent("No more AI briefs today")
    expect(notice).toHaveTextContent("Today's limit of AI answers is reached. That's in 1 h 30 min.")
    expect(screen.queryByRole("button", { name: /try again/i })).not.toBeInTheDocument()
  })

  it("offers to try again when the brief can't be written, and does", async () => {
    server.answer = async () =>
      json({ error: { code: "evidence_unavailable", message: "This month's data can't be read right now.", request_id: "r2" } }, 503)
    const user = renderPanel()
    await user.click(write())
    expect(await screen.findByRole("alert")).toHaveTextContent("This month's data can't be read right now.")
    server.answer = null
    await user.click(screen.getByRole("button", { name: /try again/i }))
    await screen.findByRole("article")
    await waitFor(() => expect(server.requests).toHaveLength(2))
  })
})
