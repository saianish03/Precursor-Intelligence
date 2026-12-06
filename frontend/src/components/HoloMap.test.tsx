import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { HoloMap, lookZoom, MIN_ZOOM, OPEN_SCALE, planeBox, stepZoom, wheelZoom } from "./HoloMap"

const states = [
  { state: "TX", value: 0.42, label: "120 of 1,180 homes in the riskiest tenth" },
  { state: "IL", value: 0.65, label: "449 of 690 homes in the riskiest tenth" },
  { state: "AK", value: 0.1, label: "2 of 19 homes in the riskiest tenth" },
]

beforeEach(() => {
  // jsdom has no canvas and no server for the map's shapes: the map stays blank and the hidden list still serves
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null)
  vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 404 })))
  vi.spyOn(console, "warn").mockImplementation(() => {})
})
afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe("the risk map", () => {
  it("names the highest states for screen readers and picks a state from the hidden list", async () => {
    const onPickState = vi.fn()
    render(<HoloMap states={states} onPickState={onPickState} />)
    // shapes that don't load leave the plane, and say so in the console
    await vi.waitFor(() => expect(console.warn).toHaveBeenCalledWith(expect.stringContaining("shapes didn't load"), expect.anything()))
    expect(screen.getByRole("img")).toHaveAccessibleName(
      "Map of the U.S. states, highest first: Illinois 65.0%, Texas 42.0%, Alaska 10.0%",
    )
    // every state is listed, highest first, also one the map doesn't draw (Alaska)
    const buttons = screen.getAllByRole("button", { name: /homes in the riskiest tenth/ })
    expect(buttons.map((b) => b.textContent)).toEqual([
      "Illinois: 449 of 690 homes in the riskiest tenth",
      "Texas: 120 of 1,180 homes in the riskiest tenth",
      "Alaska: 2 of 19 homes in the riskiest tenth",
    ])
    await userEvent.click(buttons[1]!)
    expect(onPickState).toHaveBeenCalledWith("TX")
  })

  it("fits the whole grid and its usual columns inside the box at the opening zoom, through the sway", () => {
    // the landing's wide, short box, the Overview's panel at 1440 and 1280, a phone, a square
    for (const [W, H] of [[1200, 340], [1136, 490], [760, 480], [360, 300], [600, 600]] as const) {
      const b = planeBox(W, H)
      expect(b.left).toBeGreaterThanOrEqual(0)
      expect(b.right).toBeLessThanOrEqual(W)
      expect(b.top).toBeGreaterThanOrEqual(0)
      expect(b.bottom).toBeLessThanOrEqual(H)
      // and it uses the box: it touches the margin on one side or the other
      expect(Math.min(b.left, W - b.right, b.top, H - b.bottom)).toBeLessThan(20)
    }
    // beside the zoom buttons (30px wide, 14px in from the right), the grid keeps clear of them
    expect(planeBox(760, 480, 58).right).toBeLessThanOrEqual(760 - 44)
  })

  it("opens closer than the fitted view, and zooming out to the smallest shows the whole grid", () => {
    expect(OPEN_SCALE).toBeCloseTo(1.9 / 1.2)
    expect(MIN_ZOOM * OPEN_SCALE).toBeLessThanOrEqual(1)
  })

  it("zooms at most 10% a wheel event, so a mouse notch steps and a pinch stays smooth", () => {
    // one Ctrl+wheel notch of a mouse (deltaY 60 or 100) used to jump across the whole range
    expect(wheelZoom(1, -60, true)).toBeCloseTo(1.1)
    expect(wheelZoom(1, -100, true)).toBeCloseTo(1.1)
    expect(wheelZoom(1, 100, true)).toBeCloseTo(0.9)
    // a pinch's small deltas pass through unchanged
    expect(wheelZoom(1, -2, true)).toBeCloseTo(Math.exp(0.02))
    // and the range still holds
    expect(wheelZoom(1.45, -100, true)).toBeCloseTo(1.5)
    expect(wheelZoom(0.65, 100, true)).toBeCloseTo(0.6)
  })

  it("draws the dots and the sway for the scale on screen, as #242 numbered it, not for the zoom's new label", () => {
    // the landing's picture at the fitted view was #242's 120%; the Overview's opening 100% was its 190%
    expect(lookZoom({ open: 1, zoom: 1 })).toBeCloseTo(1.2)
    expect(lookZoom({ open: OPEN_SCALE, zoom: 1 })).toBeCloseTo(1.9)
    expect(lookZoom({ open: OPEN_SCALE, zoom: 1.5 })).toBeCloseTo(2.85)
  })

  it("opens at 100%", () => {
    render(<HoloMap states={states} />)
    expect(screen.getByText("100%")).toBeInTheDocument()
  })

  it("steps the zoom 10% a click, from 60% to 150%, snapping to the step from a wheel's zoom", () => {
    expect(stepZoom(1, 1)).toBeCloseTo(1.1)
    expect(stepZoom(1, -1)).toBeCloseTo(0.9)
    expect(stepZoom(1.23, 1)).toBeCloseTo(1.3)
    expect(stepZoom(1.23, -1)).toBeCloseTo(1.2)
    expect(stepZoom(1.5, 1)).toBeCloseTo(1.5)
    expect(stepZoom(0.6, -1)).toBeCloseTo(0.6)
    expect(stepZoom(1.4, 1)).toBeCloseTo(1.5)
  })

  it("lists the states as text when nothing can be picked, and labels the zoom buttons", () => {
    render(<HoloMap states={[]} />)
    expect(screen.getByRole("img")).toHaveAccessibleName("Map of the U.S. states")
    expect(screen.getAllByRole("button").map((b) => b.getAttribute("aria-label"))).toEqual([
      "Zoom in",
      "Zoom out",
      "Reset view",
    ])
  })

  it("is a picture only when decorative: hidden, with no names, tooltip or controls", () => {
    const { container } = render(<HoloMap states={states} decorative />)
    expect(container.querySelector("canvas")).toHaveAttribute("aria-hidden", "true")
    expect(screen.queryByRole("img")).not.toBeInTheDocument()
    expect(screen.queryAllByRole("button")).toHaveLength(0)
    expect(container.textContent).toBe("")
  })
})
