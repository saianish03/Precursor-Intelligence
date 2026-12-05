import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { createMemoryRouter, RouterProvider } from "react-router"
import profile from "../../../fixtures/facility/145584.json"
import { EvidenceChip, EvidenceProvider, recordDomId } from "@/components/evidence"
import { CitationChart, Citations } from "./Citations"

// 145584: 116 citations over 36 months, 11 of them G to L
const citations = profile.citations
const oldestD = citations.filter((c) => c.scope_severity === "D").sort((a, b) => a.survey_date.localeCompare(b.survey_date))[0]!

/** The citations with a chip outside them, as a brief or a driver would cite a record. */
function renderCitations(list = citations) {
  const router = createMemoryRouter([
    {
      path: "/",
      element: (
        <EvidenceProvider>
          <EvidenceChip id={oldestD.evidence_id} label="brief chip" preview={false} />
          <Citations citations={list} scoreMonth={profile.data_as_of.score_month} />
        </EvidenceProvider>
      ),
    },
  ])
  render(<RouterProvider router={router} />)
}

const table = () => screen.getByRole("table", { name: "Citations in the last 36 months" })
const shown = () => screen.getByText(/^Showing /).textContent
/** The table's rows, as one column's cell text. */
const column = (n: number) =>
  within(table())
    .getAllByRole("row")
    .slice(1)
    .map((r) => (r as HTMLTableRowElement).cells[n]!.textContent)
const marked = () => document.querySelector<HTMLElement>("[data-marked]")

describe("the citation table", () => {
  it("shows ten citations a page and moves between pages", async () => {
    const user = userEvent.setup()
    renderCitations()
    expect(column(0)).toHaveLength(10)
    expect(shown()).toBe("Showing 1 to 10 of 116 citations")
    const pager = screen.getByRole("navigation", { name: "Citation pages" })
    // the first, the last, the current one and its neighbours, a gap between
    expect(within(pager).getAllByRole("button").map((b) => b.textContent)).toEqual(["‹ Previous", "1", "2", "12", "Next ›"])
    expect(within(pager).getByRole("button", { name: "Previous" })).toBeDisabled()
    expect(within(pager).getAllByText("…")).toHaveLength(1) // between 2 and 12
    await user.click(within(pager).getByRole("button", { name: "Next" }))
    expect(shown()).toBe("Showing 11 to 20 of 116 citations")
    await user.click(within(pager).getByRole("button", { name: "Page 3" }))
    await user.click(within(pager).getByRole("button", { name: "Page 4" }))
    // 1 … 3 4 5 … 12
    expect(within(pager).getAllByRole("button").map((b) => b.textContent)).toEqual(["‹ Previous", "1", "3", "4", "5", "12", "Next ›"])
    expect(within(pager).getAllByText("…")).toHaveLength(2)
    await user.click(within(pager).getByRole("button", { name: "Previous" }))
    await user.click(within(pager).getByRole("button", { name: "Previous" }))
    expect(within(pager).getByRole("button", { name: "Page 2" })).toHaveAttribute("aria-current", "page")
    await user.click(within(pager).getByRole("button", { name: "Page 12" }))
    expect(shown()).toBe("Showing 111 to 116 of 116 citations")
    expect(within(pager).getByRole("button", { name: "Next" })).toBeDisabled()
  })

  it("sorts every column, its default way first and then reversed, and goes back to page 1", async () => {
    const user = userEvent.setup()
    renderCitations([...citations].reverse()) // oldest first, so only the tie-break puts the latest first
    const header = (name: string) => within(table()).getByRole("columnheader", { name: new RegExp(`^${name}`) })
    // newest first to begin with
    expect(header("Survey date")).toHaveAttribute("aria-sort", "descending")
    await user.click(screen.getByRole("button", { name: "Page 2" }))
    await user.click(within(header("Severity")).getByRole("button"))
    expect(shown()).toBe("Showing 1 to 10 of 116 citations")
    expect(header("Severity")).toHaveAttribute("aria-sort", "descending")
    expect(header("Survey date")).not.toHaveAttribute("aria-sort")
    expect(column(3)[0]).toMatch(/^J/) // most severe first
    // ties newest first: the ten G citations follow the J, latest survey first
    const gDates = citations.filter((c) => c.scope_severity === "G").map((c) => c.survey_date).sort().reverse()
    const shownG = column(0).slice(1).map((d) => new Date(`${d} UTC`).toISOString().slice(0, 10))
    expect(shownG).toEqual(gDates.slice(0, 9))
    await user.click(within(header("Severity")).getByRole("button"))
    expect(header("Severity")).toHaveAttribute("aria-sort", "ascending")
    expect(column(3)[0]).toMatch(/^C/)
    // A to Z first for the others
    await user.click(within(header("F-tag")).getByRole("button"))
    const tags = citations.map((c) => c.ftag).sort()
    expect(column(1)[0]).toMatch(new RegExp(`^${tags[0]}`))
    await user.click(within(header("F-tag")).getByRole("button"))
    expect(column(1)[0]).toMatch(new RegExp(`^${tags.at(-1)}`))
  })

  it("filters to G to L citations, from page 1", async () => {
    const user = userEvent.setup()
    renderCitations()
    await user.click(screen.getByRole("button", { name: "Page 2" }))
    await user.click(screen.getByLabelText("Only G to L citations"))
    expect(shown()).toBe("Showing 1 to 10 of 11 G to L citations")
    expect(column(3).every((s) => /^[G-L]/.test(s!))).toBe(true)
  })

  it("moves to the page of a citation a chip marks, unticking the filter that hides it", async () => {
    const user = userEvent.setup()
    renderCitations()
    await user.click(screen.getByLabelText("Only G to L citations"))
    await user.click(screen.getByRole("button", { name: "brief chip" }))
    expect(screen.getByLabelText("Only G to L citations")).not.toBeChecked()
    expect(marked()).toHaveAttribute("id", recordDomId(oldestD.evidence_id))
    expect(shown()).toBe("Showing 111 to 116 of 116 citations")
    // marked again after paging away, it brings its page back
    await user.click(screen.getByRole("button", { name: "Page 1" }))
    await user.click(screen.getByRole("button", { name: "brief chip" }))
    expect(marked()).toHaveAttribute("id", recordDomId(oldestD.evidence_id))
  })
})

describe("the citation chart", () => {
  it("writes the larger count where two would overlap", () => {
    // two surveys three days apart, 3 and 5 citations below G: on the 760 px chart (jsdom's width) their counts overlap
    const survey = (date: string, n: number) =>
      Array.from({ length: n }, (_, i) => ({ ...citations[0]!, evidence_id: `citation:1:${date}:F${600 + i}`, survey_date: date, ftag: `F0${600 + i}`, scope_severity: "D" }))
    render(<CitationChart citations={[...survey("2026-06-01", 3), ...survey("2026-06-04", 5)]} scoreMonth="2026-11-01" selected={null} />)
    const counts = [...document.querySelectorAll("svg text")].map((t) => t.textContent).filter((t) => /^\d{1,2}$/.test(t ?? ""))
    expect(counts).toEqual(["5"])
  })

  it("selects a survey date with the keyboard: its worst citation is marked on its page", async () => {
    const user = userEvent.setup()
    renderCitations()
    const dots = within(screen.getByRole("group", { name: /^Surveys with citations/ })).getAllByRole("button")
    // one tab stop, on the latest survey
    expect(dots.filter((d) => d.tabIndex === 0)).toEqual([dots.at(-1)])
    await user.tab() // the brief chip
    await user.tab()
    expect(dots.at(-1)).toHaveFocus()
    await user.keyboard("{Home}{ArrowRight}")
    expect(dots[1]).toHaveFocus()
    await user.keyboard("{Enter}")
    const date = dots[1]!.getAttribute("aria-label")!.split(":")[0]!
    const worst = marked()!
    expect(worst.textContent).toContain(date)
    expect(dots[1]!.getAttribute("aria-label")).toContain(`worst severity ${within(worst).getByTitle(/harm|jeopardy/i).textContent}`)
  })

  it("selects a survey date with the mouse", async () => {
    const user = userEvent.setup()
    renderCitations()
    const dot = screen.getByRole("button", { name: /^Jan 29, 2026: / })
    await user.click(dot)
    const g = citations.find((c) => c.survey_date === "2026-01-29" && c.scope_severity === "G")!
    expect(marked()).toHaveAttribute("id", recordDomId(g.evidence_id))
    expect(marked()).toHaveFocus()
    // Escape clears the mark and returns focus to the dot
    await user.keyboard("{Escape}")
    expect(marked()).toBeNull()
    expect(dot).toHaveFocus()
  })
})
