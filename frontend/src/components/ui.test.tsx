import { render, screen, within } from "@testing-library/react"
import { fmtInt, fmtPct } from "@/lib/format"
import { button, CountUp, Kpi, PageHead, Panel, Pill, Probability, RankBadge, RiskMeter, Section } from "./ui"

describe("the shared pieces", () => {
  it("a panel is a region named by its title, with its sub line and actions, rising in at its place on the page", () => {
    render(
      <Panel title="Riskiest facilities" sub="highest probability first" actions={<button type="button">Search</button>} i={2}>
        <p>rows</p>
      </Panel>,
    )
    const panel = screen.getByRole("region", { name: "Riskiest facilities" })
    expect(within(panel).getByRole("heading", { level: 2, name: "Riskiest facilities" })).toBeInTheDocument()
    expect(within(panel).getByText("highest probability first")).toBeInTheDocument()
    expect(within(panel).getByRole("button", { name: "Search" })).toBeInTheDocument()
    expect(panel).toHaveClass("animate-rise")
    // the stagger applies only when motion is allowed: under reduced motion a panel shows at once, not after its delay
    expect(panel.style.animationDelay).toBe("")
    expect(panel.style.getPropertyValue("--rise-delay")).toBe("120ms")
    expect(panel).toHaveClass("motion-safe:[animation-delay:var(--rise-delay)]")
  })

  it("a panel without a title has no header", () => {
    const { container } = render(<Panel>body</Panel>)
    expect(container.querySelector("h2")).toBeNull()
  })

  it("a section keeps its record heading and the space before its note", () => {
    render(
      <Section title="What moves the score" note="contribution to the model's log-odds">
        <p>bars</p>
      </Section>,
    )
    const section = screen.getByRole("region", { name: "What moves the score" })
    expect(within(section).getByRole("heading", { level: 2 })).toHaveTextContent(
      /^What moves the score contribution to the model's log-odds$/,
    )
  })

  it("a KPI gives its label, the final figure to a screen reader, and its sub line; coral and rose are risk figures", () => {
    render(
      <>
        <Kpi label="Facilities scored" value={14681} format={fmtInt} sub="model v3" tone="teal" />
        <Kpi label="Average in the riskiest tenth" value={0.594} format={(n) => fmtPct(n)} sub="vs 8.1%" tone="coral" />
      </>,
    )
    expect(screen.getByText("Facilities scored")).toBeInTheDocument()
    expect(screen.getByText("14,681", { selector: ".sr-only" })).toBeInTheDocument()
    expect(screen.getByText("model v3")).toBeInTheDocument()
    expect(screen.getByText("59.4%", { selector: ".sr-only" }).closest("[data-figure]")).toHaveClass("text-risk")
    expect(screen.getByText("14,681", { selector: ".sr-only" }).closest("[data-figure]")).not.toHaveClass("text-risk")
  })

  it("a count-up hides the moving number from screen readers and ends on the value", () => {
    render(<CountUp value={449} format={fmtInt} />)
    const shown = screen.getByText("449", { selector: "[aria-hidden]" })
    expect(shown).toBeInTheDocument()
    expect(screen.getByText("449", { selector: ".sr-only" })).toBeInTheDocument()
  })

  it("a pill carries its words, so colour is never the only signal", () => {
    render(<Pill tone="watch">Watch</Pill>)
    expect(screen.getByText("Watch")).toBeInTheDocument()
  })

  it("a rank badge says its rank, with dark type on the coral of ranks 1 and 2 (white would be 2.8:1)", () => {
    render(
      <>
        <RankBadge rank={1} />
        <RankBadge rank={3} />
        <RankBadge rank={7} />
      </>,
    )
    expect(screen.getByText("1")).toHaveClass("text-night")
    expect(screen.getByText("3")).toBeInTheDocument()
    expect(screen.getByText("7")).toHaveClass("bg-sev-low")
  })

  it("a risk meter fills to the probability on a fixed 0 to 100% scale", () => {
    const { container } = render(<RiskMeter p={0.92} />)
    expect(container.querySelector<HTMLElement>("[data-fill]")?.style.width).toBe("92%")
  })

  it("a probability shows the percentage with its meter", () => {
    const { container } = render(<Probability p={0.921} />)
    expect(screen.getByText("92.1%")).toBeInTheDocument()
    expect(container.querySelector("[data-fill]")).not.toBeNull()
  })

  it("button classes: a teal fill with on-accent type, a line button, a text button", () => {
    expect(button("primary")).toContain("bg-accent-teal-2")
    expect(button("primary")).toContain("text-on-accent")
    expect(button("line")).toContain("border-rule")
    expect(button("text")).toContain("text-link")
  })

  it("a page head is the level-1 heading, with its sub line and actions, and names the browser tab", () => {
    render(<PageHead title="Your watchlist" sub="Saved in this browser." actions={<a href="/x">Download CSV</a>} />)
    expect(screen.getByRole("heading", { level: 1, name: "Your watchlist" })).toBeInTheDocument()
    expect(screen.getByText("Saved in this browser.")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Download CSV" })).toBeInTheDocument()
    expect(document.title).toBe("Your watchlist · Precursor Intelligence")
  })
})
