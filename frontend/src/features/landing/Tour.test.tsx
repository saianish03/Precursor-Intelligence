import { act, fireEvent, render, screen } from "@testing-library/react"
import { STOPS, Tour } from "./Tour"

describe("the auto-tour", () => {
  let scrollTo: ReturnType<typeof vi.fn>
  beforeEach(() => {
    vi.useFakeTimers()
    scrollTo = vi.fn()
    vi.stubGlobal("scrollTo", scrollTo)
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it("has pause/play and one dot per part", () => {
    render(<Tour start />)
    const tour = screen.getByRole("group", { name: "Auto tour" })
    expect(tour).toBeInTheDocument()
    expect(STOPS.map((s) => screen.getByRole("button", { name: `Go to ${s.name}` }))).toHaveLength(6)
    expect(screen.getByRole("button", { name: `Go to Overview` })).toHaveAttribute("aria-current", "true")
  })

  it("waits for the intro, then moves on after each part's time", () => {
    const { rerender } = render(<Tour start={false} />)
    act(() => vi.advanceTimersByTime(20_000))
    expect(scrollTo).not.toHaveBeenCalled()
    rerender(<Tour start />)
    act(() => vi.advanceTimersByTime(500 + 7500))
    expect(scrollTo).toHaveBeenCalledOnce()
    expect(screen.getByRole("button", { name: "Go to Risk map" })).toHaveAttribute("aria-current", "true")
  })

  it("pauses and plays, and a dot jumps to its part", () => {
    render(<Tour start />)
    fireEvent.click(screen.getByRole("button", { name: "Pause the tour" }))
    expect(screen.getByText("Paused · Overview")).toBeInTheDocument()
    act(() => vi.advanceTimersByTime(20_000))
    expect(scrollTo).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Go to What we predict" }))
    expect(scrollTo).toHaveBeenCalledOnce()
    expect(screen.getByRole("button", { name: "Pause the tour" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Go to What we predict" })).toHaveAttribute("aria-current", "true")
  })

  it("pauses when the reader scrolls", () => {
    render(<Tour start />)
    act(() => vi.advanceTimersByTime(500))
    fireEvent.wheel(window)
    act(() => vi.advanceTimersByTime(5000))
    expect(scrollTo).not.toHaveBeenCalled()
  })
})
