import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { publicSummary } from "../../../fixtures/server"
import { Landing } from "./Landing"

// What the fixture server answers this test (the recorded summary by default).
const server = vi.hoisted(() => ({ answer: null as null | (() => Promise<Response>) }))
vi.mock("../../../fixtures/server", async (original) => {
  const real = await original<typeof import("../../../fixtures/server")>()
  return { ...real, fixtureFetch: (input: Request) => (server.answer ? server.answer() : real.fixtureFetch(input)) }
})

function renderLanding() {
  const onSignIn = vi.fn()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <Landing onSignIn={onSignIn} />
    </QueryClientProvider>,
  )
  return { user: userEvent.setup(), onSignIn }
}

const s = publicSummary()
const pct = (x: number) => `${(x * 100).toFixed(1)}%`

/** The page's text with a space between text nodes, so a caption and the number after it don't run together. */
function words(root: Node) {
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  const out: string[] = []
  while (walk.nextNode()) out.push(walk.currentNode.textContent ?? "")
  return out.join(" ")
}

describe("Landing", () => {
  beforeEach(() => {
    server.answer = null
  })

  it("leads with the month's totals from the public summary", async () => {
    renderLanding()
    expect(
      screen.getByRole("heading", { level: 1, name: "Every nursing home. Scored every month. Before the citation." }),
    ).toBeInTheDocument()
    expect(await screen.findByText(/each of the 14,681 CMS-certified nursing homes in the U\.S\./)).toBeInTheDocument()
    expect(screen.getByText("November 2026 scores · model v3 · public CMS data")).toBeInTheDocument()
    const figures = screen.getByRole("region", { name: "Key figures" })
    const top = s.deciles.find((d) => d.risk_decile === 1)!
    expect(within(figures).getByText("nursing homes scored, Nov 2026")).toBeInTheDocument()
    expect(figures).toHaveTextContent("14,681")
    expect(figures).toHaveTextContent(pct(top.mean_p))
    expect(figures).toHaveTextContent(pct(s.evaluation.ranking.precision_at_10))
    expect(within(figures).getByText("of our riskiest 10% were cited within 12 months")).toBeInTheDocument()
    expect(figures).toHaveTextContent(`${s.evaluation.ranking.lift_at_10.toFixed(2)}×`)
    expect(
      screen.getByText(`On held-out months, ${pct(s.evaluation.ranking.base_rate)} of homes got one.`, { exact: false }),
    ).toBeInTheDocument()
  })

  it("has the parts in the prototype's order, and no facility, chain or CCN", async () => {
    renderLanding()
    await screen.findByText(/each of the 14,681/)
    expect(screen.getAllByRole("heading", { level: 2 }).map((h) => h.textContent)).toEqual([
      "Where risk sits, state by state.",
      "Public CMS records in, a calibrated score with its evidence out.",
      "The citations that matter for a liability book.",
      "From the national picture to one home's evidence in three clicks.",
      "Discover. Prioritize. Understand. Investigate. Verify. Decide. ",
    ])
    expect(screen.getByText("Sign in to see each state's share of the riskiest homes.")).toBeInTheDocument()
    expect(screen.getByText("Illustrative scores")).toBeInTheDocument()
    // a CCN is six digits; the riskiest homes' names are in the overview, never here
    const text = words(document.body)
    expect(text).not.toMatch(/\b\d{6}\b/)
    expect(text).not.toMatch(/Palm Garden|Illinois holds/)
  })

  it("opens sign-in from every sign-in button, card and the map", async () => {
    const { user, onSignIn } = renderLanding()
    await user.click(screen.getByRole("button", { name: "Sign in" }))
    await user.click(screen.getByRole("button", { name: "Sign in with Google" }))
    await user.click(screen.getByRole("button", { name: "Request access" }))
    await user.click(screen.getByRole("button", { name: "Risk map: sign in to explore it" }))
    await user.click(screen.getByRole("button", { name: /^A 3D risk map/ }))
    expect(onSignIn).toHaveBeenCalledTimes(5)
  })

  it("reads 'Open dashboard' on every sign-in button for a reader already signed in", async () => {
    const onSignIn = vi.fn()
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <Landing signedIn onSignIn={onSignIn} />
      </QueryClientProvider>,
    )
    expect(screen.queryByRole("button", { name: /Sign in|Request access/ })).not.toBeInTheDocument()
    const user = userEvent.setup()
    for (const b of screen.getAllByRole("button", { name: "Open dashboard" })) await user.click(b)
    await user.click(screen.getByRole("button", { name: "Risk map: open dashboard" }))
    // the nav, the hero and the close, then the map
    expect(onSignIn).toHaveBeenCalledTimes(4)
    expect(screen.getByText("Open the dashboard to see each state's share of the riskiest homes.")).toBeInTheDocument()
  })

  it("draws the risk map as a marked illustration, without waiting for the summary", () => {
    server.answer = () => new Promise<Response>(() => {})
    renderLanding()
    const section = screen.getByRole("region", { name: "Where risk sits, state by state." })
    expect(within(section).getByText("Risk map")).toBeInTheDocument()
    expect(within(section).queryByText(/Live/)).not.toBeInTheDocument()
    const map = within(section).getByTestId("landing-map")
    expect(within(map).getByText("Illustration")).toBeInTheDocument()
    // the columns are drawn while the summary is still loading, as a picture only: hidden, no names, no figures
    expect(map.querySelector("canvas")).toHaveAttribute("aria-hidden", "true")
    expect(within(map).queryByRole("img")).not.toBeInTheDocument()
    expect(within(map).getAllByRole("button").map((b) => b.getAttribute("aria-label"))).toEqual([
      "Risk map: sign in to explore it",
    ])
    expect(words(map)).not.toMatch(/%|\d|Illinois|Texas/)
  })

  it("shows skeletons while the summary loads", () => {
    server.answer = () => new Promise<Response>(() => {})
    renderLanding()
    const figures = screen.getByRole("region", { name: "Key figures" })
    expect(within(figures).queryByRole("definition")).not.toBeInTheDocument()
  })

  it("still pitches and signs in when the summary can't be read", async () => {
    server.answer = async () =>
      new Response(JSON.stringify({ error: { code: "evidence_unavailable", message: "Not now.", request_id: "r1" } }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      })
    const { user, onSignIn } = renderLanding()
    // the summary query retries a 503 twice (about 3 s) before it gives up
    await waitFor(() => expect(screen.queryByRole("region", { name: "Key figures" })).not.toBeInTheDocument(), {
      timeout: 6000,
    })
    expect(screen.getByText(/every CMS-certified nursing home in the U\.S\./)).toBeInTheDocument()
    expect(screen.getByText("Public CMS data")).toBeInTheDocument()
    expect(screen.queryByText(/On held-out months/)).not.toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Sign in with Google" }))
    await user.click(screen.getByRole("button", { name: "Sign in" }))
    expect(onSignIn).toHaveBeenCalledTimes(2)
  }, 10_000)

  describe("light or navy", () => {
    afterEach(() => {
      localStorage.clear()
      document.documentElement.dataset.theme = "light"
    })
    // the landing's root: the element around its header
    const root = () => screen.getByRole("banner").parentElement!

    it("stays navy until the visitor switches, then turns light, and the app follows the light choice", async () => {
      localStorage.setItem("precursor-theme", "dark")
      document.documentElement.dataset.theme = "dark"
      const { user } = renderLanding()
      const toggle = screen.getByRole("button", { name: "Dark mode" })
      expect(toggle).toHaveAttribute("aria-pressed", "true")
      expect(root()).not.toHaveClass("landing-light")

      await user.click(toggle)
      expect(root()).toHaveClass("landing-light")
      expect(document.documentElement).toHaveClass("landing-light-page")
      expect(toggle).toHaveAttribute("aria-pressed", "false")
      expect(localStorage.getItem("precursor-landing")).toBe("light")
      expect(localStorage.getItem("precursor-theme")).toBe("light")

      // back to navy: the landing's own look, which says nothing about the app's
      await user.click(toggle)
      expect(root()).not.toHaveClass("landing-light")
      expect(document.documentElement).not.toHaveClass("landing-light-page")
      expect(localStorage.getItem("precursor-landing")).toBeNull()
      expect(localStorage.getItem("precursor-theme")).toBe("light")
    })

    it("stays navy when only the app's switch saved light", () => {
      localStorage.setItem("precursor-theme", "light")
      renderLanding()
      expect(root()).not.toHaveClass("landing-light")
    })

    it("opens light for a visitor who chose light on the landing before", () => {
      localStorage.setItem("precursor-landing", "light")
      renderLanding()
      expect(root()).toHaveClass("landing-light")
      expect(screen.getByRole("button", { name: "Dark mode" })).toHaveAttribute("aria-pressed", "false")
    })

    it("keeps the risk map's band navy in the light version", () => {
      localStorage.setItem("precursor-landing", "light")
      renderLanding()
      expect(screen.getByRole("region", { name: "Where risk sits, state by state." })).toHaveClass("landing-dark")
    })
  })
})
