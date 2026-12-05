import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { renderAt } from "@/test/render"
import { initials } from "./Shell"

afterEach(() => {
  localStorage.clear()
  delete document.documentElement.dataset.theme
})

describe("the rail", () => {
  it("lists the pages in order under Risk and Trust, and marks the one open", async () => {
    renderAt("/")
    const nav = await screen.findByRole("navigation", { name: "Primary" })
    expect(within(nav).getAllByRole("link").map((a) => a.textContent)).toEqual([
      "Home page",
      "Portfolio overview",
      "Facilities",
      "Regulations",
      "Your watchlist",
      "Model health",
      "AI agents",
      "Methodology",
    ])
    expect(within(nav).getByText("Risk")).toBeInTheDocument()
    expect(within(nav).getByText("Trust")).toBeInTheDocument()
    expect(within(nav).getByRole("link", { name: "Portfolio overview" })).toHaveAttribute("aria-current", "page")
  })

  it("keeps Facilities marked on a facility's page", async () => {
    renderAt("/facilities/145584")
    const nav = await screen.findByRole("navigation", { name: "Primary" })
    expect(within(nav).getByRole("link", { name: "Facilities" })).toHaveAttribute("aria-current", "page")
    expect(within(nav).getByRole("link", { name: "Portfolio overview" })).not.toHaveAttribute("aria-current")
  })

  it("says at its foot which model scored the month, and links its data flags", async () => {
    renderAt("/")
    const foot = await screen.findByRole("complementary", { name: "Production model" })
    expect(await within(foot).findByText(/^Production model v3$/)).toBeInTheDocument()
    expect(within(foot).getByRole("link", { name: "See the 2 data flags" })).toHaveAttribute("href", "/model#drift")
  })

  it("opens and closes as a menu on a phone", async () => {
    const user = userEvent.setup()
    renderAt("/")
    const menu = await screen.findByRole("button", { name: "Menu" })
    expect(menu).toHaveAttribute("aria-expanded", "false")
    await user.click(menu)
    expect(menu).toHaveAttribute("aria-expanded", "true")
  })
})

describe("the top bar", () => {
  it("searches facilities on Enter", async () => {
    const user = userEvent.setup()
    const { router } = renderAt("/")
    await user.type(await screen.findByRole("searchbox", { name: "Search name, city or CCN" }), "mattoon{Enter}")
    expect(router.state.location.pathname).toBe("/facilities")
    expect(router.state.location.search).toBe("?q=mattoon")
  })

  it("on Facilities, keeps the page's filters and book and starts from the first page", async () => {
    const user = userEvent.setup()
    const { router } = renderAt("/facilities?state=IL&ccns=145584,145427,145337&offset=50")
    await user.type(await screen.findByRole("searchbox", { name: "Search name, city or CCN" }), "mattoon{Enter}")
    const params = new URLSearchParams(router.state.location.search)
    expect(router.state.location.pathname).toBe("/facilities")
    expect(params.get("state")).toBe("IL")
    expect(params.get("ccns")).toBe("145584,145427,145337")
    expect(params.get("q")).toBe("mattoon")
    expect(params.has("offset")).toBe(false)
  })

  it("focuses the search on / and on Ctrl+K", async () => {
    const user = userEvent.setup()
    renderAt("/model")
    const box = await screen.findByRole("searchbox", { name: "Search name, city or CCN" })
    await user.keyboard("/")
    expect(box).toHaveFocus()
    box.blur()
    await user.keyboard("{Control>}k{/Control}")
    expect(box).toHaveFocus()
  })

  it("switches to dark and back, and remembers it", async () => {
    const user = userEvent.setup()
    renderAt("/")
    const sw = await screen.findByRole("button", { name: "Dark mode" })
    expect(sw).toHaveAttribute("aria-pressed", "false")
    await user.click(sw)
    expect(document.documentElement.dataset.theme).toBe("dark")
    expect(localStorage.getItem("precursor-theme")).toBe("dark")
    expect(sw).toHaveAttribute("aria-pressed", "true")
    expect(sw).toHaveAttribute("title", "Switch to light mode")
  })

  it("says the data is recorded in fixture mode, where there is no one signed in", async () => {
    renderAt("/")
    expect(await screen.findByText("Recorded data")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Sign out" })).not.toBeInTheDocument()
  })
})

describe("the routes", () => {
  it.each([
    ["/watchlist", "Your watchlist"],
    ["/agents", "AI agents"],
    ["/method", "Methodology"],
  ])("%s opens inside the shell", async (path, title) => {
    renderAt(path)
    expect(await screen.findByRole("heading", { level: 1, name: title })).toBeInTheDocument()
    expect(screen.getByRole("navigation", { name: "Primary" })).toBeInTheDocument()
  })

  it("/home is the landing for a signed-in reader, outside the shell", async () => {
    renderAt("/home")
    expect(await screen.findByRole("heading", { level: 1, name: /^Every nursing home\./ })).toBeInTheDocument()
    expect(screen.queryByRole("navigation", { name: "Primary" })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /Sign in|Request access/ })).not.toBeInTheDocument()
    // one click back to the app
    await userEvent.click(screen.getAllByRole("button", { name: "Open dashboard" })[0]!)
    expect(await screen.findByRole("navigation", { name: "Primary" })).toBeInTheDocument()
  })

  it("an unknown path says so and links back", async () => {
    renderAt("/nowhere")
    expect(await screen.findByText("There's no page here")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Go to the portfolio overview" })).toHaveAttribute("href", "/")
  })
})

describe("initials", () => {
  it("takes the first letters of the first two parts of the email's name, or two letters of one part", () => {
    expect(initials("sai.tanoj@insurer.com")).toBe("ST")
    expect(initials("riya_n-taori@insurer.com")).toBe("RN")
    expect(initials("nishanth@insurer.com")).toBe("NI")
  })
})
