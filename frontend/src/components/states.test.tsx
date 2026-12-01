import { render, screen } from "@testing-library/react"
import { ApiError } from "@/api/client"
import { ErrorPanel } from "./states"

describe("error panel", () => {
  it("says when the daily cap resets on a 429", () => {
    const body = { error: { code: "daily_cap", message: "The daily limit of AI answers has been reached.", request_id: "r9", retry_after_s: 5400 } }
    render(<ErrorPanel error={new ApiError(429, body, "")} what="the brief" />)
    expect(screen.getByText("The daily limit of AI answers has been reached.")).toBeInTheDocument()
    expect(screen.getByText(/It resets in 1 h 30 min\./)).toBeInTheDocument()
  })
})
