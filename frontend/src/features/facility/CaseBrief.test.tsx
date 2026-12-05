import { act, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import profile145584 from "../../../fixtures/facility/145584.json"
import { recordDomId } from "@/components/evidence"
import { renderAt } from "@/test/render"

const rec = (id: string) => document.getElementById(recordDomId(id))
const caseBlock = () => screen.findByRole("region", { name: "Case in brief" })

describe("the case in brief on the facility page", () => {
  it("states the case in cited sentences, and its chips mark the records", async () => {
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    const block = await caseBlock()
    const history = within(block).getByText(/^11 G to L citations \(1 immediate jeopardy, 10 actual harm\)/).closest("p")!
    expect(within(block).getByText("from this month's records, no AI")).toBeInTheDocument()
    // the drivers cite a survey of that date too; this is the history sentence's own chip
    await user.click(within(history).getByRole("button", { name: "2026-08-20" }))
    expect(rec("citation:145584:2026-08-20:F0600")).toHaveAttribute("data-marked", "true")
  })

  it("puts a mark in the URL, and clearing takes it out again", async () => {
    const user = userEvent.setup()
    const { router } = renderAt("/facilities/145584")
    await user.click(await screen.findByRole("button", { name: "chain:776:2026-11" }))
    expect(router.state.location.hash).toBe(`#mark=${encodeURIComponent("chain:776:2026-11")}`)
    await user.click(screen.getByRole("button", { name: "Clear" }))
    expect(router.state.location.hash).toBe("")
  })

  it("opens a shared link with its record marked, an older row included", async () => {
    const id = profile145584.citations.find((c) => c.survey_date === "2026-01-29" && c.scope_severity === "G")!.evidence_id
    renderAt(`/facilities/145584#mark=${encodeURIComponent(id)}`)
    await caseBlock()
    expect(rec(id)).toHaveAttribute("data-marked", "true")
    expect(rec(id)).toHaveFocus()
    expect(screen.getByRole("status", { name: "Citation mark" })).toHaveTextContent(`Marked ${id}`)
  })

  it("says so when a shared link's record isn't on the page", async () => {
    renderAt(`/facilities/145584#mark=${encodeURIComponent("citation:145584:2020-01-01:F0000")}`)
    await caseBlock()
    expect(await screen.findByRole("status", { name: "Citation mark" })).toHaveTextContent("isn't on this page")
  })

  it("prints every citation and every record a driver counts, from the button or Ctrl+P", async () => {
    const print = vi.spyOn(window, "print").mockImplementation(() => {})
    const user = userEvent.setup()
    renderAt("/facilities/145584")
    const table = await screen.findByRole("table", { name: /Citations in the last 36 months/ })
    const rows = () => within(table).getAllByRole("row").length - 1
    expect(rows()).toBe(15)
    act(() => {
      window.dispatchEvent(new Event("beforeprint"))
    })
    expect(rows()).toBe(profile145584.citations.length)
    const drivers = screen.getByRole("region", { name: "What moves the score" })
    expect(within(drivers).queryByRole("button", { name: /\d+ more$/ })).not.toBeInTheDocument()
    act(() => {
      window.dispatchEvent(new Event("afterprint"))
    })
    expect(rows()).toBe(15)
    // every printed page's footer names the facility, the month and the model
    expect(document.querySelector("style[media=print]")?.textContent).toContain(
      '"Palm Garden of Mattoon · CCN 145584 · data as of November 2026 · model v3 · A model estimate',
    )
    // the page's header holds the print button, beside the watch button
    await user.click(screen.getByRole("button", { name: "Print or save as PDF" }))
    expect(print).toHaveBeenCalledOnce()
    print.mockRestore()
  })
})
