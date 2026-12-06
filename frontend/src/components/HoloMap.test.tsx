import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { HoloMap, stepZoom } from "./HoloMap"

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

  it("opens at 120%", () => {
    render(<HoloMap states={states} />)
    expect(screen.getByText("120%")).toBeInTheDocument()
  })

  it("steps the zoom 10% a click, from 70% to 200%, snapping to the step from a wheel's zoom", () => {
    expect(stepZoom(1.2, 1)).toBeCloseTo(1.3)
    expect(stepZoom(1.2, -1)).toBeCloseTo(1.1)
    expect(stepZoom(1.23, 1)).toBeCloseTo(1.3)
    expect(stepZoom(1.23, -1)).toBeCloseTo(1.2)
    expect(stepZoom(2, 1)).toBeCloseTo(2)
    expect(stepZoom(0.7, -1)).toBeCloseTo(0.7)
    expect(stepZoom(1.9, 1)).toBeCloseTo(2)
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
