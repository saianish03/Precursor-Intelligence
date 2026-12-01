import { toCsv } from "./csv"

describe("csv", () => {
  it("quotes what needs quoting and never lets a name run as a formula", () => {
    expect(toCsv(["a", "b"], [["x, y", 1], ['say "hi"', null], ["=SUM(A1)", 0.5]])).toBe(
      'a,b\n"x, y",1\n"say ""hi""",\n\'=SUM(A1),0.5\n',
    )
  })
})
