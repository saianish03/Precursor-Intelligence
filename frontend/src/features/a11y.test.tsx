import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"

afterEach(() => localStorage.clear())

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

  it("names the home, watchlist, AI agents and methodology pages in the tab, each with one level-1 heading in a main landmark", async () => {
    const pages = [
      ["/home", "Every nursing home. Scored every month. Before the citation.", "Home page"],
      ["/watchlist", "Your watchlist", "Your watchlist"],
      ["/agents", "AI agents", "AI agents"],
      ["/method", "Methodology", "Methodology"],
    ] as const
    for (const [path, h1, tab] of pages) {
      const { unmount } = renderAt(path)
      expect(await screen.findByRole("heading", { level: 1, name: h1 })).toBeInTheDocument()
      expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1)
      expect(screen.getByRole("main")).toBeInTheDocument()
      expect(document.title).toBe(`${tab} · Precursor Intelligence`)
      unmount()
    }
  })
})

describe("the caveat", () => {
  it("closes every signed-in page as its footer landmark", async () => {
    renderAt("/model")
    expect(await screen.findByRole("contentinfo")).toHaveTextContent(
      "Scores indicate regulatory risk, not a prediction of insurance claims. Decisions remain with the underwriter.",
    )
  })
})

// The sign-in screen shows only with fixture mode off, so this loads a fresh copy of the app (as auth.test.tsx does).
describe("the sign-in screen", () => {
  afterEach(() => {
    vi.unstubAllEnvs()
    vi.unstubAllGlobals()
    document.head.querySelectorAll("script").forEach((s) => s.remove())
  })

  it("names itself in the tab, has one level-1 heading, and labels the access request's fields", async () => {
    vi.stubEnv("VITE_FIXTURES", "false")
    // a signed-out visitor: the check for a session on load answers 401; nothing else answers
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: Request) =>
        input.url.endsWith("/api/v1/session")
          ? new Response(JSON.stringify({ error: { code: "unauthenticated", message: "Sign in to continue." } }), {
              status: 401,
              headers: { "Content-Type": "application/json" },
            })
          : new Promise<Response>(() => {}),
      ),
    )
    vi.resetModules()
    const [rtl, { QueryClient, QueryClientProvider }, { AuthGate }] = await Promise.all([
      import("@testing-library/react"),
      import("@tanstack/react-query"),
      import("@/app/auth"),
    ])
    rtl.render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <AuthGate>
          <p>the app</p>
        </AuthGate>
      </QueryClientProvider>,
    )
    const user = userEvent.setup()
    await user.click(await rtl.screen.findByRole("button", { name: "Sign in" }))
    expect(rtl.screen.getByRole("heading", { level: 1, name: "Sign in to Precursor" })).toBeInTheDocument()
    expect(rtl.screen.getAllByRole("heading", { level: 1 })).toHaveLength(1)
    expect(rtl.screen.getByRole("main")).toBeInTheDocument()
    expect(document.title).toBe("Sign in · Precursor Intelligence")
    expect(rtl.screen.getByRole("textbox", { name: "Work email" })).toBeRequired()
    expect(rtl.screen.getByRole("textbox", { name: "Company" })).toBeRequired()
    rtl.cleanup()
  })
})
