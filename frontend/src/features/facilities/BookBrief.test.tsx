import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { createMemoryRouter, RouterProvider } from "react-router"
import { renderAt } from "@/test/render"
import { BookBrief } from "./BookBrief"
import book from "../../../fixtures/portfolio_book.json"
import recorded from "../../../fixtures/portfolio_brief.json"

// Every brief request, and what the fixture server answers it (the recorded demo book's brief by default).
const server = vi.hoisted(() => ({ briefs: 0, answer: null as null | (() => Promise<Response>) }))
vi.mock("../../../fixtures/server", async (original) => {
  const real = await original<typeof import("../../../fixtures/server")>()
  return {
    ...real,
    fixtureFetch: async (input: Request) => {
      if (new URL(input.url).pathname !== "/api/v1/portfolio/brief") return real.fixtureFetch(input)
      server.briefs += 1
      return server.answer ? server.answer() : real.fixtureFetch(input)
    },
  }
})

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })

async function renderBook(ccns = book.join(",")) {
  server.briefs = 0
  const view = renderAt(`/facilities?ccns=${ccns}`)
  await screen.findByRole("region", { name: "Book brief" })
  return { user: userEvent.setup(), router: view.router }
}

const write = () => screen.getByRole("button", { name: "Write the book brief" })
const answer = () => screen.findByRole("article")
const panel = () => screen.getByRole("region", { name: "Book brief" })

describe("the book brief on the facilities page", () => {
  beforeEach(() => {
    server.answer = null
  })

  it("is there only with a book, and asks for nothing until the reader writes it", async () => {
    renderAt("/facilities")
    await screen.findByRole("button", { name: "Paste a book of CCNs" })
    expect(screen.queryByRole("region", { name: "Book brief" })).not.toBeInTheDocument()

    await renderBook()
    expect(write()).toBeEnabled()
    expect(screen.getByText(/Decisions about the book stay with a person/)).toBeInTheDocument()
    expect(server.briefs).toBe(0)
  })

  it("shows the book's records and the template's reading, its chips marking those records", async () => {
    const { user, router } = await renderBook()
    await user.click(write())
    const r = await answer()
    const p = panel()
    expect(within(p).getByText("Written by the fixed template")).toBeInTheDocument()
    expect(within(r).getByText(recorded.summary)).toBeInTheDocument()
    expect(within(r).getByRole("heading", { name: "Riskiest facilities" })).toBeInTheDocument()
    expect(within(r).getByText(/From the records of November 2026, model version 3\./)).toBeInTheDocument()

    expect(within(p).getByText("Scored this month").nextSibling).toHaveTextContent("12 of 12")
    expect(within(p).getByLabelText("Riskiest tenth: 4")).toBeInTheDocument()
    expect(within(p).getAllByText("Not briefed yet.")).toHaveLength(recorded.top.length)
    expect(within(p).getByRole("link", { name: /palm garden of mattoon/i })).toHaveAttribute("href", "/facilities/145584")
    expect(within(p).getByText(/last month was scored by another model/)).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Write the book brief" })).not.toBeInTheDocument()

    expect(within(r).getAllByRole("button")[0]).toHaveTextContent("book")
    await user.click(within(r).getAllByRole("button", { name: "book" })[0]!)
    // the mark keeps the book in the URL, so the brief stays on the page
    expect(router.state.location.search).toBe(`?ccns=${book.join(",")}`)
    expect(panel().querySelector("[data-marked]")).toHaveTextContent("The book")
    expect(screen.getByRole("status", { name: "Citation mark" })).toHaveTextContent(`Marked ${recorded.book.evidence_id}`)
  })

  it("shows a briefed facility's summary, an unscored CCN and a mover, with no template mark on the model's brief", async () => {
    const [first, ...rest] = recorded.top
    server.answer = async () =>
      json({
        ...recorded,
        fallback: false,
        book: { ...recorded.book, n_requested: 13, n_unscored: 1, unscored_ccns: ["999999"], prev_v: "2026-10" },
        top: [{ ...first, briefed: true, summary: "Twelve complaint surveys found citations.", brief_id: "brief:145584:2026-11" }, ...rest],
        evidence_ids: [first!.evidence_id, "brief:145584:2026-11"],
        movers: [{ ccn: "145938", p: 0.9, p_prev: 0.8, p_change: 0.1, evidence_id: "score:145938:2026-11" }],
      })
    const { user } = await renderBook()
    await user.click(write())
    await answer()
    const p = panel()
    expect(within(p).queryByText("Written by the fixed template")).not.toBeInTheDocument()
    expect(within(p).getByText("Scored this month").nextSibling).toHaveTextContent("12 of 13; not scored: 999999")
    expect(within(p).getByText("Twelve complaint surveys found citations.")).toBeInTheDocument()
    expect(within(p).getAllByText("Not briefed yet.")).toHaveLength(recorded.top.length - 1)
    expect(within(p).getByText(/up from 80% to 90%/)).toBeInTheDocument()

    // a facility's score and its brief are two records with two chips, each marking its own
    const r = screen.getByRole("article")
    expect(within(r).getAllByRole("button").slice(0, 2).map((c) => c.textContent)).toEqual(["145584", "brief 145584"])
    await user.click(within(r).getByRole("button", { name: "brief 145584" }))
    expect(p.querySelector("[data-marked]")).toHaveTextContent(/^Twelve complaint surveys found citations\.$/)
  })

  it("shows the AI's prose and the quoted briefs with normal spaces and without bracketed IDs", async () => {
    const [first, ...rest] = recorded.top
    server.answer = async () =>
      json({
        ...recorded,
        fallback: false,
        summary: "Four sit in the riskiest tenth (score:145584:2026-11) of 12\u202Ffacilities.",
        top: [{ ...first, briefed: true, summary: "19 complaint surveys in 24\u202Fmonths【brief:145584:2026-11】.", brief_id: "brief:145584:2026-11" }, ...rest],
      })
    const { user } = await renderBook()
    await user.click(write())
    await answer()
    expect(screen.getByText("Four sit in the riskiest tenth of 12 facilities.")).toBeInTheDocument()
    expect(screen.getByText("19 complaint surveys in 24 months.")).toBeInTheDocument()
  })

  it("says it is writing, and the button waits, while the brief is on its way", async () => {
    server.answer = () => new Promise(() => {})
    const { user } = await renderBook()
    await user.click(write())
    expect(await screen.findByText("Writing the book brief")).toBeInTheDocument()
    expect(write()).toBeDisabled()
  })

  it("says when the daily cap lifts, with no retry", async () => {
    server.answer = async () =>
      json(
        { error: { code: "daily_cap", message: "Today's limit of AI answers is reached.", request_id: "r1", retry_after_s: 600 } },
        429,
      )
    const { user } = await renderBook()
    await user.click(write())
    expect(await screen.findByText("No more AI briefs today")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /try again/i })).not.toBeInTheDocument()
  })

  it("shows a book it can't brief as an error, and tries again on request", async () => {
    const { user } = await renderBook("145584,145938")
    await user.click(write())
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't load the book brief.")
    expect(screen.getByRole("alert")).toHaveTextContent("Recorded data has the demo book's brief only")
    await user.click(screen.getByRole("button", { name: /try again/i }))
    await waitFor(() => expect(server.briefs).toBe(2))
  })

  it("starts over for a new book", async () => {
    const { user, router } = await renderBook()
    await user.click(write())
    await answer()
    await act(() => router.navigate("/facilities?ccns=145584,145938"))
    expect(await screen.findByRole("button", { name: "Write the book brief" })).toBeEnabled()
    expect(screen.queryByRole("article")).not.toBeInTheDocument()
    expect(server.briefs).toBe(1)
  })
})

describe("a book brief the reader already asked for", () => {
  beforeEach(() => {
    server.answer = null
    server.briefs = 0
  })

  it("is written at once with autoStart, with no second ask", async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const router = createMemoryRouter([{ path: "/", element: <BookBrief ccns={book.join(",")} autoStart /> }])
    render(
      <QueryClientProvider client={client}>
        <RouterProvider router={router} />
      </QueryClientProvider>,
    )
    expect(await screen.findByRole("article")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Write the book brief" })).not.toBeInTheDocument()
    expect(server.briefs).toBe(1)
  })
})
