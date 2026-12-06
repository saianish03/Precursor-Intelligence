import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import profile145427 from "../../../fixtures/facility/145427.json"
import profile145584 from "../../../fixtures/facility/145584.json"
import profile445331 from "../../../fixtures/facility/445331.json"
import { api } from "@/api/client"
import { recordDomId as recId, shortId } from "@/components/evidence"
import { renderAt } from "@/test/render"

/** The strip's mark for one survey date, by the start of its label ("May 29, 2026: …"). */
const stripMark = async (date: string) =>
  (await screen.findAllByRole("button", { name: /citation/ })).find((b) => b.getAttribute("aria-label")?.startsWith(date))!

describe("facility profile on recorded data", () => {
  it("shows the facility, its probability and its standing", async () => {
    renderAt("/facilities/145584")
    expect(await screen.findByRole("heading", { level: 1, name: "Palm Garden of Mattoon" })).toBeInTheDocument()
    const score = screen.getByText("92.1%").parentElement!
    expect(within(score).getByText("Riskiest tenth (decile 1), percentile 100.0")).toBeInTheDocument()
    // opened directly, not from a list: the way back is Facilities
    expect(within(screen.getByRole("navigation", { name: "Breadcrumb" })).getByRole("link")).toHaveTextContent("Facilities")
    expect(screen.getByRole("region", { name: "Chain: Pointe Management" })).toBeInTheDocument()
  })

  it("marks a survey's worst citation when its mark on the strip is selected, until cleared", async () => {
    // 145427's survey of 2026-05-29 lists F0559 (E) first; the dot is red because of its G citations.
    const user = userEvent.setup()
    renderAt("/facilities/145427")
    const worst = profile145427.citations.find((c) => c.survey_date === "2026-05-29" && c.scope_severity === "G")!
    await user.click(await screen.findByLabelText("Only G to L citations"))
    const strip = await screen.findAllByRole("button", { name: /citation/ })
    await user.click(strip.find((b) => b.getAttribute("aria-label")?.startsWith("May 29, 2026"))!)
    const row = document.getElementById(`rec-${worst.evidence_id.replace(/[^A-Za-z0-9_-]/g, "_")}`)!
    expect(row).toHaveAttribute("data-marked", "true")
    expect(within(row).getByText(worst.ftag)).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Clear" }))
    expect(row).not.toHaveAttribute("data-marked")
  })

  it("scrolls to and focuses an older citation the table hadn't drawn yet", async () => {
    // 145584's survey of 2026-01-29 has its worst (G) citation 18th in the table, past the first 15 rows drawn.
    const scrolled: Element[] = []
    const spy = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(function (this: Element) {
      scrolled.push(this)
    })
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    const old = profile145584.citations.find((c) => c.survey_date === "2026-01-29" && c.scope_severity === "G")!
    await user.click(await stripMark("Jan 29, 2026"))
    const row = document.getElementById(recId(old.evidence_id))!
    expect(scrolled).toContain(row)
    expect(row).toHaveFocus()
    spy.mockRestore()
  })

  it("unticks the G to L filter to show a marked citation it hides", async () => {
    // 145584's survey of 2026-07-07 has no G to L citation: its worst is D.
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    const d = profile145584.citations.find((c) => c.survey_date === "2026-07-07" && c.scope_severity === "D")!
    await user.click(await screen.findByLabelText("Only G to L citations"))
    await user.click(await stripMark("Jul 7, 2026"))
    expect(document.getElementById(recId(d.evidence_id))).toHaveAttribute("data-marked", "true")
    expect(screen.getByLabelText("Only G to L citations")).not.toBeChecked()
  })

  it("announces a mark, and Escape clears it and returns focus to what made it", async () => {
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    const old = profile145584.citations.find((c) => c.survey_date === "2026-01-29" && c.scope_severity === "G")!
    const status = await screen.findByRole("status", { name: "Citation mark" })
    const trigger = await stripMark("Jan 29, 2026")
    await user.click(trigger)
    expect(status).toHaveTextContent(`Marked ${old.evidence_id}`)
    await user.keyboard("{Escape}")
    // The older row stays drawn after the mark is cleared.
    expect(document.getElementById(recId(old.evidence_id))).not.toHaveAttribute("data-marked")
    expect(status).toBeEmptyDOMElement()
    expect(trigger).toHaveFocus()
  })

  it("says the probability in plain words, against the base rate", async () => {
    // 0.921 against a base rate of 25.4%: 3.62 times
    renderAt("/facilities/145584")
    expect(await screen.findByText(/About 9 in 10, 3\.6× the base rate of 25\.4%\./)).toBeInTheDocument()
  })

  it("reads each driver in plain words, with its signed contribution as text", async () => {
    renderAt("/facilities/145584")
    const drivers = await screen.findByRole("region", { name: "What moves the score" })
    const state = within(drivers).getByText("Located in").closest("li")!
    expect(state).toHaveTextContent("Located in Illinois")
    expect(state).toHaveTextContent("+0.724")
    const fine = within(drivers).getByText(/Largest single fine in the last 24 months/).closest("li")!
    expect(fine).not.toHaveTextContent("($)")
    expect(fine).toHaveTextContent("−0.026")
    expect(within(drivers).getByText(/^Associations, not causes:/)).toBeInTheDocument()
  })

  it("flags a driver whose data the pipeline flagged this month, linking to model health", async () => {
    // status.json flags skew:state_gplus_rate_12m
    renderAt("/facilities/145584")
    const drivers = await screen.findByRole("region", { name: "What moves the score" })
    const row = within(drivers).getByText(/Share of the state's facilities/).closest("li")!
    expect(within(row).getByRole("link", { name: "Differs from the training data" })).toHaveAttribute("href", "/model#drift")
    expect(within(drivers).getAllByRole("link", { name: /Differs from the training data/ })).toHaveLength(1)
  })

  it("the flag opens model health at its data flags", async () => {
    const scrolled: Element[] = []
    const spy = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(function (this: Element) {
      scrolled.push(this)
    })
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    await user.click(await screen.findByRole("link", { name: "Differs from the training data" }))
    const flags = await screen.findByRole("region", { name: "Data flags" })
    await vi.waitFor(() => expect(scrolled).toContain(flags))
    spy.mockRestore()
  })

  it("a driver cites the records it counts, and marks one when selected", async () => {
    // 445331: "surveys with harm-level (G–L) citations in the last 36 months" is 2, the surveys of 2025-05-13 and
    // 2024-05-01; the older one's worst citation (K) is 23rd in the table.
    const user = userEvent.setup()
    renderAt("/facilities/445331")
    const driver = (await screen.findByText(/^Surveys with harm-level/)).closest("li")!
    expect(within(driver).getAllByRole("button").map((b) => b.textContent)).toEqual(["2025-05-13", "2024-05-01"])
    const k = profile445331.citations.find((c) => c.survey_date === "2024-05-01" && c.scope_severity === "K")!
    // the row isn't drawn yet (past the first 15), and the preview still describes it
    await user.hover(within(driver).getByRole("button", { name: "2024-05-01" }))
    expect(screen.getByRole("tooltip")).toHaveTextContent(`May 1, 2024, ${k.ftag}`)
    await user.click(within(driver).getByRole("button", { name: "2024-05-01" }))
    expect(document.getElementById(recId(k.evidence_id))).toHaveAttribute("data-marked", "true")
  })

  it("shows a driver's first three records and the rest on request", async () => {
    // 145584: complaint surveys with citations in the last 24 months is 19.
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    const driver = (await screen.findByText(/^Complaint surveys with citations in the last 24 months/)).closest("li")!
    await user.click(within(driver).getByRole("button", { name: "16 more" }))
    expect(within(driver).getAllByRole("button")).toHaveLength(19)
  })

  it("previews a chip's record on focus and highlights it, until Escape", async () => {
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    const chip = await screen.findByRole("button", { name: "score:145584:2026-11" })
    chip.focus()
    const tip = await screen.findByRole("tooltip")
    expect(tip).toHaveTextContent("Probability 0.921, riskiest tenth")
    expect(chip).toHaveAccessibleDescription(tip.textContent!)
    expect(document.getElementById("rec-score_145584_2026-11")).toHaveAttribute("data-peeked", "true")
    await user.keyboard("{Escape}")
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument()
    expect(document.getElementById("rec-score_145584_2026-11")).not.toHaveAttribute("data-peeked")
  })

  it("Escape on a preview closes only the preview; the next Escape clears the mark", async () => {
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    await user.click(await screen.findByRole("button", { name: "chain:776:2026-11" }))
    const chain = document.getElementById("rec-chain_776_2026-11")!
    expect(chain).toHaveAttribute("data-marked", "true")
    const score = screen.getByRole("button", { name: "score:145584:2026-11" })
    score.focus()
    await screen.findByRole("tooltip")
    await user.keyboard("{Escape}")
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument()
    expect(chain).toHaveAttribute("data-marked", "true")
    expect(score).toHaveFocus()
    await user.keyboard("{Escape}")
    expect(chain).not.toHaveAttribute("data-marked")
  })

  it("shows each citation's evidence id as a chip that marks its row", async () => {
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    const first = profile145584.citations[0]!
    const table = await screen.findByRole("table", { name: /Citations in the last 36 months/ })
    // the chip shows the ID without its kind and CCN (both chips, phone and wide, are in the DOM here)
    await user.click(within(table).getAllByRole("button", { name: shortId(first.evidence_id) })[0]!)
    expect(document.getElementById(recId(first.evidence_id))).toHaveAttribute("data-marked", "true")
  })

  it("marks the chain's record from its chip", async () => {
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    await user.click(await screen.findByRole("button", { name: "chain:776:2026-11" }))
    expect(document.getElementById("rec-chain_776_2026-11")).toHaveAttribute("data-marked", "true")
  })

  it("filters the citations to G to L", async () => {
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    await user.click(await screen.findByLabelText("Only G to L citations"))
    const table = screen.getByRole("table", { name: /Citations in the last 36 months/ })
    const letters = within(table).getAllByTitle(/Harm or immediate jeopardy|No actual harm/).map((e) => e.textContent)
    expect(letters.every((l) => l! >= "G" && l! <= "L")).toBe(true)
  })

  it("doesn't carry a written brief over to the next facility", async () => {
    // A brief that isn't pre-built is a live Agent 1 run against the daily cap: opening another facility mustn't start one.
    // 145427 is opened first so its profile is cached: going back to it then renders the page without a loading state.
    const briefs: string[] = []
    const watch = {
      onRequest: ({ request }: { request: Request }) => {
        const path = new URL(request.url).pathname
        if (path.endsWith("/brief")) briefs.push(path)
        return request
      },
    }
    api.use(watch)
    const user = userEvent.setup()
    const { router } = renderAt("/facilities/145427")
    expect(await screen.findByRole("heading", { level: 1, name: profile145427.facility.name })).toBeInTheDocument()
    await router.navigate("/facilities/145584")
    expect(await screen.findByRole("heading", { level: 1, name: "Palm Garden of Mattoon" })).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Write the brief" }))
    await screen.findByRole("article")
    await router.navigate("/facilities/145427")
    expect(await screen.findByRole("heading", { level: 1, name: profile145427.facility.name })).toBeInTheDocument()
    // the panel is back at its start, not writing or showing a brief
    expect(screen.getByText(/A brief already prepared returns at once/)).toBeInTheDocument()
    expect(screen.queryByRole("article")).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Write the brief" })).toBeEnabled()
    api.eject(watch)
    expect(briefs).toEqual(["/api/v1/facilities/145584/brief"])
  })

  it("says plainly when a CCN isn't scored this month", async () => {
    renderAt("/facilities/ZZZZZZ")
    expect(await screen.findByText("No scored facility with CCN ZZZZZZ this month")).toBeInTheDocument()
  })

  it("rejects a malformed CCN without calling the API", async () => {
    const paths: string[] = []
    const watch = { onRequest: ({ request }: { request: Request }) => (paths.push(new URL(request.url).pathname), request) }
    api.use(watch)
    renderAt("/facilities/abc")
    expect(await screen.findByText(`"abc" isn't a CCN`)).toBeInTheDocument()
    api.eject(watch)
    expect(paths.filter((p) => p.startsWith("/api/v1/facilities/"))).toEqual([])
  })
})
