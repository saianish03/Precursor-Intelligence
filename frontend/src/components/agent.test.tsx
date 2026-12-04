import { render, screen } from "@testing-library/react"
import { AnswerText } from "./agent"

describe("an agent's prose", () => {
  it("shows gpt-oss's narrow no-break spaces as normal ones, and keeps its line breaks", () => {
    render(<AnswerText text={"- PR-AUC 0.470 over 24 months.\n- check the drift"} />)
    const p = screen.getByText(/PR-AUC/)
    expect(p.textContent).toBe("- PR-AUC 0.470 over 24 months.\n- check the drift")
    expect(p).toHaveClass("whitespace-pre-line")
  })
})
