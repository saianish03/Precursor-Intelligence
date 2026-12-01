import { asText, toCsv } from "./csv"

describe("csv", () => {
  it("quotes what needs quoting and never lets a name run as a formula", () => {
    expect(toCsv(["a", "b"], [["x, y", 1], ['say "hi"', null], ["=SUM(A1)", 0.5]])).toBe(
      'a,b\n"x, y",1\n"say ""hi""",\n\'=SUM(A1),0.5\n',
    )
  })
  it("guards a leading tab or carriage return too", () => {
    expect(toCsv(["a"], [["\tx"], ["\ry"]])).toBe("a\n'\tx\n\"'\ry\"\n")
  })
  it("writes a cell Excel must keep as text as a text formula, so 015009 keeps its zero", () => {
    expect(toCsv(["ccn"], [[asText("015009")], [asText("04E262")]])).toBe('ccn\n"=""015009"""\n"=""04E262"""\n')
  })
})
