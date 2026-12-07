import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"

describe("access requests", () => {
  it("lists the requests newest first, and Approve lets the email in", async () => {
    const user = userEvent.setup()
    renderAt("/admin/access-requests")
    expect(await screen.findByRole("heading", { level: 1, name: "Access requests" })).toBeInTheDocument()
    const table = await screen.findByRole("table", { name: "Access requests" })
    const rows = within(table).getAllByRole("row").slice(1)
    expect(rows).toHaveLength(2)
    expect(within(rows[0]!).getByText("sam.lee@acmemutual.example")).toBeInTheDocument()
    expect(within(rows[1]!).getByText("Approved")).toBeInTheDocument()
    await user.click(within(rows[0]!).getByRole("button", { name: "Approve" }))
    expect(await within(rows[0]!).findByText("Approved")).toBeInTheDocument()
    expect(within(table).queryByRole("button", { name: "Approve" })).not.toBeInTheDocument()
  })
})
