import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"
import recorded from "../../../fixtures/ops_report.json"

// Every report request, and what the fixture server answers it (the recorded fallback report by default).
const server = vi.hoisted(() => ({ reports: 0, answer: null as null | (() => Promise<Response>) }))
vi.mock("../../../fixtures/server", async (original) => {
  const real = await original<typeof import("../../../fixtures/server")>()
  return {
    ...real,
    fixtureFetch: async (input: Request) => {
      if (new URL(input.url).pathname !== "/api/v1/ops/report") return real.fixtureFetch(input)
      server.reports += 1
      return server.answer ? server.answer() : real.fixtureFetch(input)
    },
  }
})

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })

async function renderModel() {
  server.reports = 0
  renderAt("/model")
  await screen.findByRole("region", { name: "Model report" })
  return userEvent.setup()
}

const write = () => screen.getByRole("button", { name: "Write the report" })
const report = () => screen.findByRole("article")

describe("the model report on the model health page", () => {
  beforeEach(() => {
    server.answer = null
  })

  it("asks for nothing until the reader writes the report", async () => {
    await renderModel()
    expect(write()).toBeEnabled()
    expect(screen.getByText(/Decisions about the model stay with a person/)).toBeInTheDocument()
    expect(server.reports).toBe(0)
  })

  it("writes the report, marked as the template's, its chips marking the sections that show the records", async () => {
    const user = await renderModel()
    await user.click(write())
    const r = await report()
    expect(within(r).getByText("Written by the fixed template")).toBeInTheDocument()
    expect(within(r).getByText(recorded.summary)).toBeInTheDocument()
    expect(within(r).getByRole("heading", { name: "What a person should check" })).toBeInTheDocument()
    expect(within(r).getByText(/From the ops evidence of November 2026, model version 3\./)).toBeInTheDocument()
    expect(within(r).queryByText("Not checked.")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Write the report" })).not.toBeInTheDocument()

    const summaryChips = within(r).getAllByRole("button").slice(0, 4)
    expect(summaryChips.map((b) => b.textContent)).toEqual(["status", "gates", "model card", "drift"])
    await user.click(summaryChips[1]!)
    const gates = within(screen.getByRole("region", { name: "Promotion gates" })).getByRole("heading", { level: 2 })
    expect(gates).toHaveAttribute("data-marked", "true")
    expect(screen.getByRole("status", { name: "Citation mark" })).toHaveTextContent("Marked ops:gates:2026-11")
  })

  it("says which records it couldn't check, and puts no template mark on the model's own report", async () => {
    server.answer = async () => json({ ...recorded, fallback: false, missing: ["status"] })
    const user = await renderModel()
    await user.click(write())
    const r = await report()
    expect(within(r).getByText("Not checked.").parentElement).toHaveTextContent(
      "Not checked. This month's evidence has no monitor status, so drift wasn't checked.",
    )
    expect(within(r).queryByText("Written by the fixed template")).not.toBeInTheDocument()
  })

  it("says it is writing, and the button waits, while the report is on its way", async () => {
    server.answer = () => new Promise(() => {})
    const user = await renderModel()
    await user.click(write())
    expect(await screen.findByText("Writing the model report")).toBeInTheDocument()
    expect(write()).toBeDisabled()
  })

  it("says when the daily cap lifts, with no retry", async () => {
    server.answer = async () =>
      json(
        { error: { code: "daily_cap", message: "Today's limit of AI answers is reached.", request_id: "r1", retry_after_s: 600 } },
        429,
      )
    const user = await renderModel()
    await user.click(write())
    expect(await screen.findByText("No more AI reports today")).toBeInTheDocument()
    expect(screen.getByText(/Today's limit of AI answers is reached\. That's in 10 min\./)).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /try again/i })).not.toBeInTheDocument()
  })

  it("says the month's model data is being rebuilt, and tries again on request", async () => {
    server.answer = async () =>
      json(
        { error: { code: "evidence_outdated", message: "This month's model data is being rebuilt. Try again later.", request_id: "r2" } },
        503,
      )
    const user = await renderModel()
    await user.click(write())
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't load the model report.")
    expect(screen.getByRole("alert")).toHaveTextContent("This month's model data is being rebuilt. Try again later.")
    server.answer = null
    await user.click(screen.getByRole("button", { name: /try again/i }))
    await report()
    await waitFor(() => expect(server.reports).toBe(2))
  })
})
