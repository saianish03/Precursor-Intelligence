import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"

describe("accessibility on recorded data", () => {
  it("names each page in the browser tab", async () => {
    renderAt("/facilities/145584")
    await screen.findByRole("heading", { level: 1, name: "Palm Garden of Mattoon" })
    expect(document.title).toBe("Palm Garden of Mattoon · Precursor Intelligence")
  })

  it("names the list pages too", async () => {
    renderAt("/facilities")
    await screen.findByRole("heading", { level: 1, name: "Facilities" })
    expect(document.title).toBe("Facilities · Precursor Intelligence")
  })

  it("makes the citation strip one tab stop, walked with the arrow keys", async () => {
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    const marks = await screen.findAllByRole("button", { name: /^\w{3} \d+, \d{4}: \d+ citations?/ })
    expect(marks.filter((b) => b.tabIndex === 0)).toHaveLength(1)
    marks[0]!.focus()
    await user.keyboard("{ArrowRight}")
    expect(marks[1]).toHaveFocus()
    expect(marks[1]!.tabIndex).toBe(0)
    await user.keyboard("{End}")
    expect(marks.at(-1)).toHaveFocus()
    await user.keyboard("{Home}")
    expect(marks[0]).toHaveFocus()
  })

  it("says what a severity letter means, not just the letter", async () => {
    renderAt("/facilities/145584")
    const table = await screen.findByRole("table", { name: /Citations in the last 36 months/ })
    expect(within(table).getAllByText(", actual harm").length).toBeGreaterThan(0)
    expect(within(table).getAllByText(", no actual harm, more than minimal").length).toBeGreaterThan(0)
  })

  it("keeps a space between a section's title and its note", async () => {
    renderAt("/facilities/145584")
    const drivers = await screen.findByRole("region", { name: "What moves the score" })
    expect(within(drivers).getByRole("heading", { level: 2 })).toHaveTextContent(
      /^What moves the score contribution to the model's log-odds$/,
    )
  })

  it("keeps a section that is a cited record a level-2 heading, with its title and note", async () => {
    renderAt("/model")
    const card = await screen.findByRole("region", { name: "How well it ranks and calibrates" })
    const heading = within(card).getByRole("heading", { level: 2 })
    expect(heading).toHaveAttribute("id", "rec-ops_card_2026-11")
    expect(heading).toHaveTextContent(/^How well it ranks and calibrates held-out month /)
  })

  it("captions the chain table", async () => {
    renderAt("/facilities/145584")
    expect(await screen.findByRole("table", { name: "Chain Pointe Management this month" })).toBeInTheDocument()
  })
})
