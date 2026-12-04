import { render, screen } from "@testing-library/react"
import { AnswerText } from "./agent"

describe("an agent's prose", () => {
  it("shows gpt-oss's narrow no-break spaces as normal ones, and keeps its line breaks", () => {
    render(<AnswerText text={"- PR-AUC 0.470 over 24 months.\n- check the drift"} />)
    const p = screen.getByText(/PR-AUC/)
    expect(p.textContent).toBe("- PR-AUC 0.470 over 24 months.\n- check the drift")
    expect(p).toHaveClass("whitespace-pre-line")
  })

  it("drops the evidence IDs the model writes in brackets, which its chips already show, and keeps other brackets", () => {
    render(
      <AnswerText
        text={
          "Risk is high (score:145584:2026-11). Three chains repeat (chain:311:2026-11, chain:507:2026-11; chain:763:2026-11). " +
          "PR-AUC is 0.470 (CI 0.454 to 0.486) and 57% (a state rate) (ops:drift:2026-11)."
        }
      />,
    )
    expect(screen.getByText(/Risk is high/).textContent).toBe(
      "Risk is high. Three chains repeat. PR-AUC is 0.470 (CI 0.454 to 0.486) and 57% (a state rate).",
    )
  })
})
