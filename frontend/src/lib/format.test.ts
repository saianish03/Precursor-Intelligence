import { chanceInWords, decileLabel, displayName, fmtDate, fmtSigned, isHarm } from "./format"

describe("format", () => {
  it("title-cases names CMS stores in capitals and keeps mixed-case names", () => {
    expect(displayName("PALM GARDEN OF MATTOON")).toBe("Palm Garden of Mattoon")
    expect(displayName("LANDMARK OF RICHTON PARK REHAB & NSG CTR")).toBe("Landmark of Richton Park Rehab & NSG CTR")
    expect(displayName("AUSTIN OASIS, THE")).toBe("Austin Oasis, The")
    expect(displayName("ALDEN LAKELAND REHAB & HCC")).toBe("Alden Lakeland Rehab & HCC")
    expect(displayName("Nexus at Alton")).toBe("Nexus at Alton")
    expect(displayName(null)).toBe("")
  })
  it("reads data dates as calendar days in any time zone", () => {
    expect(fmtDate("2026-08-20")).toBe("Aug 20, 2026")
  })
  it("names tenths and harm levels", () => {
    expect([decileLabel(1), decileLabel(2), decileLabel(3), decileLabel(10)]).toEqual([
      "Riskiest tenth",
      "2nd tenth",
      "3rd tenth",
      "Least risky tenth",
    ])
    expect(["F", "G", "L"].map(isHarm)).toEqual([false, true, true])
  })
  it("says a probability in words, at the edges too", () => {
    expect([0.991, 0.91, 0.256, 0.095, 0.094, 0.04, 0.004].map(chanceInWords)).toEqual([
      "Over 9 in 10",
      "About 9 in 10",
      "About 3 in 10",
      "About 1 in 10",
      "About 9 in 100",
      "About 4 in 100",
      "Under 1 in 100",
    ])
  })
  it("signs a number with a true minus", () => {
    expect([0.7, -0.019, 0].map(fmtSigned)).toEqual(["+0.700", "−0.019", "0.000"])
  })
})
