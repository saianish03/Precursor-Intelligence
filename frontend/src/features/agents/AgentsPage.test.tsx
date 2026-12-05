import { render, screen, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { AgentsPage } from "./AgentsPage"

describe("the AI agents page", () => {
  it("lists the four agents, with where each shows up", () => {
    render(<RouterProvider router={createMemoryRouter([{ path: "/", element: <AgentsPage /> }])} />)
    expect(screen.getByRole("heading", { level: 1, name: "AI agents" })).toBeInTheDocument()
    const rows = within(screen.getByRole("table")).getAllByRole("row").slice(1)
    expect(rows.map((r) => r.querySelector("b")?.textContent)).toEqual([
      "Facility Investigation",
      "Regulatory Evidence Retriever",
      "Model Ops Analyst",
      "Portfolio Briefing",
    ])
    expect(screen.getByRole("link", { name: "Facility page" })).toHaveAttribute("href", "/facilities")
    expect(screen.getByRole("link", { name: "Facilities · book" })).toHaveAttribute("href", "/facilities")
    expect(screen.getByRole("link", { name: "Regulations" })).toHaveAttribute("href", "/regulations")
    expect(screen.getByRole("link", { name: "Model health" })).toHaveAttribute("href", "/model")
    expect(screen.getByText(/Each agent answers only when asked/)).toBeInTheDocument()
  })
})
