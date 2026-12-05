import { render, screen, within } from "@testing-library/react"
import { Gates } from "./ModelPage"

describe("promotion gates", () => {
  it("names a failed gate, says why, and says the held version was made the scoring model by hand", () => {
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
    expect(screen.getByText((_, el) => el?.tagName === "P" && el.textContent === "Run run-1 held model v3 as a challenger: G7 (Bias across groups) failed. It was made the scoring model by hand later.")).toBeInTheDocument()
  })

  // ops gates are always the run that registered the scoring model: a first run is held with every gate passed
  it("says a first run registered the version as a challenger, then it was promoted by hand", () => {
    render(
      <Gates
        gates={{
          ml_run_id: "vm-retrain-1",
          model_version: 1,
          action: "hold",
          gate_outcome: "pass",
          results: [
            { gate: "G1", status: "pass", reason: "input checks passed" },
            { gate: "G5", status: "skip", reason: "no champion" },
          ],
        }}
      />,
    )
    expect(
      screen.getByText(
        (_, el) =>
          el?.tagName === "P" &&
          el.textContent ===
            "Run vm-retrain-1 registered model v1 as a challenger: every gate passed, with no champion to compare with (first run). It was made the scoring model by hand later.",
      ),
    ).toBeInTheDocument()
  })

  it("explains G7's significant shifts only on a passed G7 that has some", () => {
    const g7 = (status: "pass" | "fail", k: number) => ({
      gate: "G7",
      status,
      reason: `no slice clearly miscalibrated; vs champion: 38 slice values compared, 76 tests, ${k} rejected by BH at 5%`,
    })
    const note = /comparisons with the champion are significantly worse/
    const gates = (r: ReturnType<typeof g7>) => ({ ml_run_id: "run-1", model_version: 3, action: "promote", gate_outcome: "pass", results: [r] })
    const { rerender } = render(<Gates gates={gates(g7("pass", 14))} />)
    expect(screen.getByText(note)).toHaveTextContent("14 of the 76 comparisons")
    rerender(<Gates gates={gates(g7("pass", 0))} />)
    expect(screen.queryByText(note)).not.toBeInTheDocument()
    rerender(<Gates gates={gates(g7("fail", 14))} />)
    expect(screen.queryByText(note)).not.toBeInTheDocument()
  })
})
