import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { Street } from "./Street"

const reduceMotion = (on: boolean) =>
  vi.stubGlobal("matchMedia", (q: string) => ({ matches: on && q.includes("reduce"), media: q }) as MediaQueryList)

describe("the street picture", () => {
  afterEach(() => vi.unstubAllGlobals())

  it("is marked as illustrative and opens on the score month", () => {
    reduceMotion(true)
    render(<Street scoreMonth="2026-11-01" />)
    expect(screen.getByText("Illustrative scores")).toBeInTheDocument()
    expect(screen.getByRole("img", { name: /Five nursing homes scored month by month/ })).toBeInTheDocument()
    expect(screen.getByText("Nov 2026")).toBeInTheDocument()
    expect(screen.getByText("74.2%")).toBeInTheDocument()
  })

  it("steps a month at once on Replay under reduced motion", async () => {
    reduceMotion(true)
    render(<Street scoreMonth="2026-11-01" />)
    await userEvent.click(screen.getByRole("button", { name: "Replay the scan" }))
    expect(screen.getByText("Sep 2026")).toBeInTheDocument()
    expect(screen.getByText("48.0%")).toBeInTheDocument()
  })

  it("names the months in words without a score month", () => {
    reduceMotion(true)
    render(<Street />)
    expect(screen.getByText("This month")).toBeInTheDocument()
  })
})
