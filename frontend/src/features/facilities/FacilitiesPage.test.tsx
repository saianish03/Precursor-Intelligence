import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import facilities from "../../../fixtures/facilities.json"
import { renderAt } from "@/test/render"

const table = () => screen.findByRole("table", { name: /Facilities/ })
const rowLinks = async () => within(await table()).getAllByRole("link", { name: (n) => n.length > 0 }).filter((a) => a.dataset.row !== undefined)

describe("facilities: a book, chains, keys, sort and export", () => {
  it("lists a pasted book of CCNs and says which aren't CCNs or aren't scored", async () => {
    const user = userEvent.setup()
    const { router } = renderAt("/facilities")
    await user.click(await screen.findByRole("button", { name: "Paste a book of CCNs" }))
    await user.type(screen.getByLabelText("CCNs, one per line or separated by commas"), "145427, 145584\n999999 abc")
    await user.click(screen.getByRole("button", { name: "Show these facilities" }))
    expect(router.state.location.search).toBe("?ccns=145427%2C145584%2C999999")
    expect((await rowLinks()).map((a) => a.dataset.row)).toEqual(["145584", "145427"])
    expect(await screen.findByText("Book of 3 CCNs: 2 scored this month. Not scored: 999999.")).toBeInTheDocument()
    expect(screen.getByText("Not CCNs, left out: abc.")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Clear the book" }))
    expect(router.state.location.search).toBe("")
  })

  it("reads a 5-digit CCN that lost its leading zero in a spreadsheet, and says so", async () => {
    const user = userEvent.setup()
    const { router } = renderAt("/facilities")
    await user.click(await screen.findByRole("button", { name: "Paste a book of CCNs" }))
    await user.type(screen.getByLabelText("CCNs, one per line or separated by commas"), "15009, 145584")
    await user.click(screen.getByRole("button", { name: "Show these facilities" }))
    expect(router.state.location.search).toBe("?ccns=015009%2C145584")
    expect(screen.getByText("Read 15009 as 015009.")).toBeInTheDocument()
  })

  it("filters by a chain from its link, and clears it", async () => {
    const user = userEvent.setup()
    const { router } = renderAt("/facilities")
    await user.click((await screen.findAllByRole("link", { name: "Pointe Management" }))[0]!)
    expect(router.state.location.search).toBe("?chain=776")
    expect(await screen.findByText("Chain: Pointe Management")).toBeInTheDocument()
    const n = facilities.items.filter((r) => r.chain_id === "776").length
    expect(await rowLinks()).toHaveLength(n)
    await user.click(screen.getByRole("button", { name: "Clear the chain" }))
    expect(router.state.location.search).toBe("")
  })

  it("/ jumps to the search from any page, and j and k move between rows", async () => {
    const user = userEvent.setup()
    const { router } = renderAt("/model")
    await screen.findByRole("heading", { level: 1, name: "Model health" })
    await user.keyboard("/")
    expect(router.state.location.pathname).toBe("/facilities")
    expect(await screen.findByLabelText("Name, city or CCN")).toHaveFocus()
    await user.keyboard("{Escape}")
    const rows = await rowLinks()
    await user.keyboard("jj")
    expect(rows[1]).toHaveFocus()
    await user.keyboard("k")
    expect(rows[0]).toHaveFocus()
  })

  it("sorts by a column header", async () => {
    const user = userEvent.setup()
    const { router } = renderAt("/facilities")
    const header = within(await table()).getByRole("columnheader", { name: /Probability/ })
    expect(header).toHaveAttribute("aria-sort", "descending")
    await user.click(within(header).getByRole("button"))
    expect(router.state.location.search).toBe("?sort=p_asc")
    expect(within(await table()).getByRole("columnheader", { name: /Probability/ })).toHaveAttribute("aria-sort", "ascending")
    expect((await rowLinks())[0]!.dataset.row).toBe(facilities.items.at(-1)!.ccn)
  })

  it("keeps the search in the breadcrumb and steps to the next facility in the list", async () => {
    const user = userEvent.setup()
    const { router } = renderAt("/facilities?state=IL")
    const rows = await rowLinks()
    const [first, second] = [rows[0]!.dataset.row, rows[1]!.dataset.row]
    await user.click(rows[0]!)
    const steps = await screen.findByRole("navigation", { name: "Facilities in this list" })
    expect(within(steps).getByText(`1 of ${rows.length}`)).toBeInTheDocument()
    await user.click(within(steps).getByRole("link", { name: /Next/ }))
    expect(router.state.location.pathname).toBe(`/facilities/${second}`)
    await user.click(await within(await screen.findByRole("navigation", { name: "Facilities in this list" })).findByRole("link", { name: /Previous/ }))
    expect(router.state.location.pathname).toBe(`/facilities/${first}`)
    expect(screen.getByRole("navigation", { name: "Breadcrumb" }).querySelector("a")).toHaveAttribute("href", "/facilities?state=IL")
  })

  it("downloads every facility of the list as CSV, with its month and model", async () => {
    let blob: Blob | undefined
    URL.createObjectURL = (b: Blob) => ((blob = b), "blob:csv")
    URL.revokeObjectURL = () => {}
    const user = userEvent.setup()
    renderAt("/facilities?state=IL")
    await table()
    await user.click(screen.getByRole("button", { name: "Download CSV" }))
    await vi.waitFor(() => expect(blob).toBeDefined())
    const lines = (await blob!.text()).trim().split("\n")
    expect(lines[0]).toBe("ccn,name,city,state,chain_id,chain_name,beds,p,risk_percentile,risk_decile,score_month,model_version")
    // the CCN as a text formula, so Excel keeps a leading zero and never reads 04E262 as a number
    const first = facilities.items.find((r) => r.state === "IL")!.ccn
    expect(lines[1]!.startsWith(`"=""${first}""",`)).toBe(true)
    expect(lines).toHaveLength(facilities.items.filter((r) => r.state === "IL").length + 1)
  })
})
