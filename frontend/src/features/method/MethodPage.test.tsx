import { render, screen } from "@testing-library/react"
import { MethodPage } from "./MethodPage"

describe("the Methodology page", () => {
  it("says what the score is, what it is not, and its data sources", () => {
    render(<MethodPage />)
    expect(screen.getByRole("heading", { level: 1, name: "Methodology" })).toBeInTheDocument()
    for (const name of ["What the score is", "What the score is not", "Data sources"]) {
      expect(screen.getByRole("region", { name })).toBeInTheDocument()
    }
    expect(
      screen.getByText(
        /The overall and health-inspection star ratings are never used as inputs; the staffing and quality-measure ratings are\./,
      ),
    ).toBeInTheDocument()
    expect(screen.getByText(/It is not a prediction of an insurance claim\./)).toBeInTheDocument()
    expect(screen.getAllByRole("term")).toHaveLength(7)
    expect(screen.getByText("CMS Payroll-Based Journal")).toBeInTheDocument()
  })
})
