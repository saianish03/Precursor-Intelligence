import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"
import recorded from "../../../fixtures/evidence_search.json"
import { EXAMPLES } from "./RegulationsPage"

// Every search, and what the fixture server answers it (the recorded answer to an example by default).
const server = vi.hoisted(() => ({ searches: 0, answer: null as null | (() => Promise<Response>) }))
vi.mock("../../../fixtures/server", async (original) => {
  const real = await original<typeof import("../../../fixtures/server")>()
  return {
    ...real,
    fixtureFetch: async (input: Request) => {
      if (new URL(input.url).pathname !== "/api/v1/evidence/search") return real.fixtureFetch(input)
      server.searches += 1
      return server.answer ? server.answer() : real.fixtureFetch(input)
    },
  }
})

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })

async function renderPage(path = "/regulations") {
  server.searches = 0
  const view = renderAt(path)
  await screen.findByRole("heading", { name: "Regulations", level: 1 })
  return { user: userEvent.setup(), router: view.router }
}

const box = () => screen.getByRole("textbox", { name: "Question or claim" })
const submit = () => screen.getByRole("button", { name: "Search the requirements" })
const answer = () => screen.findByRole("article")
const [f689] = recorded

describe("the regulations page (evidence search)", () => {
  beforeEach(() => {
    server.answer = null
  })

  it("is in the rail, and asks nothing until the reader searches", async () => {
    await renderPage()
    expect(screen.getByRole("link", { name: "Regulations" })).toHaveAttribute("href", "/regulations")
    expect(screen.queryByRole("region", { name: "Answer" })).not.toBeInTheDocument()
    expect(server.searches).toBe(0)
  })

  it("fills the box from a link but doesn't ask until the reader does", async () => {
    const { user } = await renderPage("/regulations?q=What%20does%20F0689%20require%3F")
    expect(box()).toHaveValue("What does F0689 require?")
    expect(server.searches).toBe(0)
    await user.click(submit())
    await waitFor(() => expect(server.searches).toBe(1))
  })

  it("answers an example with CMS's words, marked as built from the search alone", async () => {
    const { user, router } = await renderPage()
    await user.click(screen.getByRole("button", { name: EXAMPLES[0] }))
    const a = await answer()
    expect(box()).toHaveValue(EXAMPLES[0])
    expect(router.state.location.search).toBe(`?q=${encodeURIComponent(EXAMPLES[0]!).replace(/%20/g, "+")}`)
    expect(within(a).getByText("Built from the search alone")).toBeInTheDocument()
    expect(
      within(a).getByText(/The closest passages, quoted whole, with no claims drawn from them\. The AI's reading wasn't used this time: it didn't pass the checks or didn't finish in time\./),
    ).toBeInTheDocument()
    expect(within(a).getByText(f689!.quotes[0]!.text)).toBeInTheDocument()
    expect(within(a).getByText("F0689, wording of January 2021")).toBeInTheDocument()
    expect(within(a).getAllByRole("blockquote")).toHaveLength(f689!.quotes.length)
    expect(within(a).getByText(/not the full regulation text/)).toBeInTheDocument()
  })

  it("shows the model's claims, each chip marking the quote it rests on", async () => {
    server.answer = async () =>
      json({
        ...f689,
        fallback: false,
        quotes: f689!.quotes.slice(0, 1),
        claims: [
          {
            claim: "F0689 requires adequate supervision to prevent accidents (passage:cms_tag:F0689:2021-01).",
            evidence_ids: [f689!.quotes[0]!.evidence_id],
          },
        ],
      })
    const { user } = await renderPage()
    await user.type(box(), "What does F689 say?")
    await user.click(submit())
    const a = await answer()
    expect(within(a).queryByText("Built from the search alone")).not.toBeInTheDocument()
    expect(within(a).getByText("F0689 requires adequate supervision to prevent accidents.")).toBeInTheDocument()
    await user.click(within(a).getByRole("button", { name: "F0689" }))
    expect(a.querySelector("[data-marked]")).toHaveTextContent(f689!.quotes[0]!.text)
    expect(screen.getByRole("status", { name: "Citation mark" })).toHaveTextContent(`Marked ${f689!.quotes[0]!.evidence_id}`)
  })

  it("says plainly when the requirements don't answer the question", async () => {
    const { user } = await renderPage()
    await user.type(box(), "What premium should we charge this facility?{Enter}")
    const a = await answer()
    expect(within(a).getByText("The requirements don't answer this.")).toBeInTheDocument()
    expect(within(a).getByText(recorded[3]!.abstain_reason!)).toBeInTheDocument()
    expect(within(a).queryByRole("blockquote")).not.toBeInTheDocument()
  })

  it("says it is searching, and the buttons wait, while the answer is on its way", async () => {
    server.answer = () => new Promise(() => {})
    const { user } = await renderPage()
    await user.click(screen.getByRole("button", { name: EXAMPLES[1] }))
    expect(await screen.findByText("Searching the requirements")).toBeInTheDocument()
    expect(submit()).toBeDisabled()
    expect(screen.getByRole("button", { name: EXAMPLES[2] })).toBeDisabled()
  })

  it("says when the daily cap lifts, with no retry", async () => {
    server.answer = async () =>
      json(
        { error: { code: "daily_cap", message: "Today's limit of AI answers is reached.", request_id: "r1", retry_after_s: 600 } },
        429,
      )
    const { user } = await renderPage()
    await user.click(screen.getByRole("button", { name: EXAMPLES[1] }))
    expect(await screen.findByText("No more AI searches today")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /try again/i })).not.toBeInTheDocument()
  })

  it("shows a search it can't answer as an error, and tries again on request", async () => {
    const { user } = await renderPage()
    await user.type(box(), "Is this recorded?{Enter}")
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't load the answer.")
    expect(screen.getByRole("alert")).toHaveTextContent("Recorded data has answers to the example questions only.")
    await user.click(screen.getByRole("button", { name: /try again/i }))
    await waitFor(() => expect(server.searches).toBe(2))
  })

  it("is linked from each citation's F-tag on a facility page, filled in but not asked", async () => {
    server.searches = 0
    renderAt("/facilities/145938")
    const [link] = await screen.findAllByRole("link", { name: /^F\d{4}: what the requirements say$/ })
    const tag = link!.textContent!.replace(": what the requirements say", "")
    expect(link).toHaveAttribute("href", `/regulations?q=${encodeURIComponent(`What does ${tag} require?`)}`)
    expect(server.searches).toBe(0)
  })
})
