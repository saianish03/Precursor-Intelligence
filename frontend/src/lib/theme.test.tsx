import { act, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { savedTheme, THEME_KEY, useTheme } from "./theme"

function Switch() {
  const { theme, toggle } = useTheme()
  return (
    <button type="button" aria-pressed={theme === "dark"} onClick={toggle}>
      Dark mode
    </button>
  )
}

afterEach(() => {
  localStorage.clear()
  delete document.documentElement.dataset.theme
})

describe("the theme", () => {
  it("is light unless dark was saved", () => {
    expect(savedTheme()).toBe("light")
    localStorage.setItem(THEME_KEY, "dark")
    expect(savedTheme()).toBe("dark")
    localStorage.setItem(THEME_KEY, "purple")
    expect(savedTheme()).toBe("light")
  })

  it("toggles the page's data-theme and saves it", async () => {
    render(<Switch />)
    const button = screen.getByRole("button", { name: "Dark mode" })
    expect(button).toHaveAttribute("aria-pressed", "false")
    await userEvent.click(button)
    expect(document.documentElement.dataset.theme).toBe("dark")
    expect(localStorage.getItem(THEME_KEY)).toBe("dark")
    expect(button).toHaveAttribute("aria-pressed", "true")
    await userEvent.click(button)
    expect(document.documentElement.dataset.theme).toBe("light")
    expect(localStorage.getItem(THEME_KEY)).toBe("light")
  })

  it("follows the attribute when something else changes it, such as the script in index.html", async () => {
    render(<Switch />)
    await act(async () => {
      document.documentElement.dataset.theme = "dark"
    })
    expect(screen.getByRole("button", { name: "Dark mode" })).toHaveAttribute("aria-pressed", "true")
  })
})
