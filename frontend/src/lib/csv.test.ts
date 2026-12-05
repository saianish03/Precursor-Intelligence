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

describe("the facilities CSV", () => {
  it("has one row per facility, the CCN kept as text, and the month and model of the scores", async () => {
    const { facilityCsv } = await import("./csv")
    const { default: facilities } = await import("../../fixtures/facilities.json")
    const { data_as_of: asOf } = (await import("../../fixtures/overview.json")).default
    const text = facilityCsv(facilities.items.slice(0, 2), asOf)
    const lines = text.trim().split("\n")
    expect(lines[0]).toBe("ccn,name,city,state,chain_id,chain_name,beds,p,risk_percentile,risk_decile,score_month,model_version")
    expect(lines).toHaveLength(3)
    expect(lines[1]).toMatch(/^"=""145584""",/)
    expect(lines[1]).toContain(`,${asOf.score_month},${asOf.model_version}`)
  })
})
