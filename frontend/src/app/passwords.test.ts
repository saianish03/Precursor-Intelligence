import { passwordProblem } from "./passwords"

// The same rule as the server (backend/app/passwords.py rule_problem, tests/backend/test_api_passwords.py test_the_rule)
describe("the password rule", () => {
  it("takes 8 to 128 characters with 3 of 4 kinds, and not the email", () => {
    expect(passwordProblem("Harbour-light7", "sam@insurer.com")).toBeNull()
    expect(passwordProblem("harbour7!", "sam@insurer.com")).toBeNull()
    for (const weak of ["Short1!", "alllowercase", "ALLUPPER123", "lowerUPPER", "x".repeat(129)])
      expect(passwordProblem(weak, "sam@insurer.com")).not.toBeNull()
    expect(passwordProblem("Sam@Insurer.com", "sam@insurer.com")).toBe("Your password can't be or contain your email.")
    expect(passwordProblem("Sam-2024!", "sam@insurer.com")).not.toBeNull()
  })

  it("counts letters and characters as the server does, not as ASCII and UTF-16 do", () => {
    expect(passwordProblem("ab12éééé", "x@y.com")).not.toBeNull() // é is a letter: lower + digit is 2 kinds
    expect(passwordProblem("Ébc12345", "x@y.com")).toBeNull() // É is a capital
    expect(passwordProblem("😀😀😀😀Abc1", "x@y.com")).toBeNull() // 8 characters (12 UTF-16 units); an emoji is a symbol
    expect(passwordProblem("😀😀😀Ab1", "x@y.com")).toBe("Use 8 to 128 characters.") // 6 characters, though 9 UTF-16 units
  })
})
