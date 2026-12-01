import { render, screen } from "@testing-library/react"
import { ApiError } from "@/api/client"
import { ErrorPanel } from "./states"

describe("error panel", () => {
  it("says when the daily cap resets on a 429", () => {
    const body = { error: { code: "daily_cap", message: "The daily limit of AI answers has been reached. It resets at midnight UTC; try again then.", request_id: "r9", retry_after_s: 5400 } }
    render(<ErrorPanel error={new ApiError(429, body, "")} what="the brief" />)
    // the backend's own 429 message (backend/app/errors.py) already names the reset; the panel adds how long
    expect(screen.getByText("The daily limit of AI answers has been reached. It resets at midnight UTC; try again then.")).toBeInTheDocument()
    expect(screen.getByText("That's in 1 h 30 min.")).toBeInTheDocument()
  })
})
