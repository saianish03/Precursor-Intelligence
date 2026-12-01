import { render, screen, within } from "@testing-library/react"
import { Gates } from "./ModelPage"

describe("promotion gates", () => {
  it("names a failed gate, says why, and says the version was held", () => {
    render(
      <Gates
        gates={{
          ml_run_id: "run-1",
          model_version: 3,
          action: "hold",
          gate_outcome: "hold",
          results: [
            { gate: "G1", status: "pass", reason: "input checks passed" },
            { gate: "G7", status: "fail", reason: "state=OR: |O-E| up +0.061 vs the champion" },
            { gate: "G5", status: "skip", reason: "no champion" },
          ],
        }}
      />,
    )
    const table = screen.getByRole("table", { name: "Promotion gates of the run that registered this model" })
    const g7 = within(table).getByText("Bias across groups").closest("tr")!
    expect(within(g7).getByText("Failed")).toBeInTheDocument()
    expect(within(g7).getByText("state=OR: |O-E| up +0.061 vs the champion")).toBeInTheDocument()
    expect(within(table).getByText("Skipped")).toBeInTheDocument()
    expect(screen.getByText((_, el) => el?.tagName === "P" && el.textContent === "Run run-1 held model v3: the current model keeps scoring.")).toBeInTheDocument()
  })
})
