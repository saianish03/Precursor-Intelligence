import { render, screen, within } from "@testing-library/react"
import { AiPanel } from "./AiPanel"

describe("the AI panel", () => {
  it("is a section named by its title, with its source line, actions and answer", () => {
    render(
      <AiPanel
        title="Investigation brief"
        source="AI, from this page's records"
        actions={<button type="button">Write the brief</button>}
      >
        <p>The answer</p>
      </AiPanel>,
    )
    const panel = screen.getByRole("region", { name: "Investigation brief" })
    expect(panel).toHaveClass("ai-panel")
    expect(within(panel).getByText("AI, from this page's records")).toBeInTheDocument()
    expect(within(panel).getByRole("button", { name: "Write the brief" })).toBeInTheDocument()
    expect(within(panel).getByText("The answer")).toBeInTheDocument()
  })

  it("keeps the AI badge out of the title's name, since the source line says it in words", () => {
    render(
      <AiPanel title="Model report" source="AI, from this page's records">
        <p>…</p>
      </AiPanel>,
    )
    expect(screen.getByRole("heading", { name: "Model report" })).toBeInTheDocument()
  })

  it("takes extra classes and an id for anchors", () => {
    render(
      <AiPanel title="Answer" source="AI, quoting the CMS requirements" className="mt-6" id="answer">
        <p>…</p>
      </AiPanel>,
    )
    const panel = screen.getByRole("region", { name: "Answer" })
    expect(panel).toHaveClass("ai-panel", "mt-6")
    expect(panel).toHaveAttribute("id", "answer")
  })
})
