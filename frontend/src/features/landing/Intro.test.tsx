import { act, fireEvent, render, screen } from "@testing-library/react"
import { INTRO_MS, Intro } from "./Intro"

describe("the opening animation", () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  it("draws the whole mark, then closes on its own after 2.5 s", () => {
    const onClose = vi.fn()
    render(<Intro onClose={onClose} />)
    const intro = screen.getByRole("dialog", { name: "Precursor Intelligence" })
    expect(intro.querySelectorAll("rect")).toHaveLength(6)
    expect(screen.getByText("Nursing-home risk, monthly")).toBeInTheDocument()
    expect(screen.getByText("Click to skip")).toBeInTheDocument()
    act(() => vi.advanceTimersByTime(INTRO_MS - 1))
    expect(intro).not.toHaveAttribute("data-closing")
    act(() => vi.advanceTimersByTime(1))
    expect(intro).toHaveAttribute("data-closing")
    act(() => vi.advanceTimersByTime(700))
    expect(onClose).toHaveBeenCalledOnce()
  })

  it("closes on a click or on any key", () => {
    const onClose = vi.fn()
    const { unmount } = render(<Intro onClose={onClose} />)
    fireEvent.click(screen.getByRole("dialog"))
    act(() => vi.advanceTimersByTime(700))
    expect(onClose).toHaveBeenCalledOnce()
    unmount()

    render(<Intro onClose={onClose} />)
    fireEvent.keyDown(window, { key: "x" })
    act(() => vi.advanceTimersByTime(700))
    expect(onClose).toHaveBeenCalledTimes(2)
  })
})
