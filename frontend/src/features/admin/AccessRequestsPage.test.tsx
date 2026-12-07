import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"
import { approvedEmail } from "./AccessRequestsPage"

describe("access requests", () => {
  it("lists the requests newest first, and Approve lets the email in", async () => {
    const user = userEvent.setup()
    renderAt("/admin/access-requests")
    expect(await screen.findByRole("heading", { level: 1, name: "Access requests" })).toBeInTheDocument()
    const table = await screen.findByRole("table", { name: "Access requests" })
    const rows = within(table).getAllByRole("row").slice(1)
    expect(rows).toHaveLength(3)
    expect(within(rows[0]!).getByText("sam.lee@acmemutual.example")).toBeInTheDocument()
    expect(within(rows[2]!).getByText("Approved")).toBeInTheDocument()
    await user.click(within(rows[0]!).getByRole("button", { name: "Approve" }))
    expect(await within(rows[0]!).findByText("Approved")).toBeInTheDocument()
    // the approver sees whether the welcome email went out, and when to use Email them instead
    expect(within(rows[0]!).getByText("Welcome email sent.")).toBeInTheDocument()
    await user.click(within(rows[1]!).getByRole("button", { name: "Approve" }))
    expect(await within(rows[1]!).findByRole("alert")).toHaveTextContent("The welcome email didn't go out. Use Email them.")
    expect(within(table).queryByRole("button", { name: "Approve" })).not.toBeInTheDocument()
    expect(within(rows[2]!).queryByText("Welcome email sent.")).not.toBeInTheDocument()
    // every approved row has a link to the ready-made "you're approved" email
    expect(within(rows[0]!).getByRole("link", { name: "Email them" })).toHaveAttribute(
      "href",
      approvedEmail("sam.lee@acmemutual.example"),
    )
  })

  it("writes the approved email to that address, with the site to sign in at", () => {
    const url = new URL(approvedEmail("sam.lee@acmemutual.example", "https://precursor.site"))
    expect(url.protocol).toBe("mailto:")
    expect(url.pathname).toBe("sam.lee@acmemutual.example")
    expect(url.searchParams.get("subject")).toBe("Your access to Precursor Intelligence is approved")
    expect(url.searchParams.get("body")).toContain(
      "Sign in at https://precursor.site with this Google account (sam.lee@acmemutual.example).",
    )
  })

  it("keeps an address with ?, & or # from adding headers to the email", () => {
    const url = new URL(approvedEmail("x?bcc=someone@evil.example&cc=a@b.example#y", "https://precursor.site"))
    expect([...url.searchParams.keys()]).toEqual(["subject", "body"])
    expect(decodeURIComponent(url.pathname)).toBe("x?bcc=someone@evil.example&cc=a@b.example#y")
    expect(url.hash).toBe("")
  })
})
