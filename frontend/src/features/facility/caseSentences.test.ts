import p145584 from "../../../fixtures/facility/145584.json"
import p145938 from "../../../fixtures/facility/145938.json"
import p445331 from "../../../fixtures/facility/445331.json"
import p555806 from "../../../fixtures/facility/555806.json"
import type { Schemas } from "@/api/client"
import { caseBrief, plainText } from "./caseSentences"

type Profile = Schemas["FacilityProfile"]
const brief = (p: unknown) => caseBrief(p as Profile)
const texts = (p: unknown) => brief(p).map(plainText)

describe("the case in brief, counted from the records", () => {
  it("states the drivers, the history, the penalties and the chain, each citing its records", () => {
    expect(texts(p145584)).toEqual([
      "Raises it most: located in Illinois; complaint surveys with citations in the last 24 months, 19; surveys with harm-level (G–L) citations in the last 36 months, 8.",
      "11 G to L citations (1 immediate jeopardy, 10 actual harm) across 8 surveys in the last 36 months, the latest Aug 20, 2026.",
      "4 fines totalling $272,145 in the last 36 months, the largest $150,385 on Jan 29, 2026, and 4 payment denials.",
      "Part of Pointe Management: 12 facilities, 75% in the riskiest tenth.",
    ])
    const [drivers, history, fines, chain] = brief(p145584)
    // a driver with no counted records cites its own row; the others cite every record they count
    expect(drivers!.clauses.map((c) => c.cites.length)).toEqual([1, 19, 8])
    expect(drivers!.clauses[0]!.cites[0]!.id).toBe("reason:145584:2026-11:raises:1")
    expect(history!.clauses[0]!.cites.map((c) => c.id)).toEqual(["citation:145584:2026-08-20:F0600"])
    const largest = p145584.penalties.find((x) => x.fine_amount === 150385)!
    expect(fines!.clauses[0]!.cites.map((c) => c.id)).toEqual([largest.evidence_id])
    expect(chain!.clauses[0]!.cites.map((c) => c.id)).toEqual(["chain:776:2026-11"])
  })

  it("leaves the chain out for an independent facility, and words immediate jeopardy and singulars", () => {
    expect(texts(p445331)).toEqual([
      "Raises it most: certified beds, 240; surveys with harm-level (G–L) citations in the last 36 months, 2; citation severity points in the last 24 months, 106.",
      "10 G to L citations (8 immediate jeopardy, 2 actual harm) across 2 surveys in the last 36 months, the latest May 13, 2025.",
      "2 fines totalling $342,603 in the last 36 months, the largest $303,310 on May 1, 2024, and 1 payment denial.",
    ])
  })

  it("says plainly when there's no G to L citation and no penalty", () => {
    const [, history, fines, chain] = texts(p555806)
    expect(history).toBe("No G to L citations in the last 36 months; 5 below G, the latest Sep 19, 2025.")
    expect(fines).toBe("No fines or payment denials in the last 36 months.")
    expect(chain).toBe("Part of Continuing Life: 6 facilities, 0% in the riskiest tenth.")
    expect(brief(p555806)[2]!.clauses[0]!.cites).toEqual([])
  })

  it("says when every G to L citation is actual harm", () => {
    expect(texts(p145938)[1]).toBe("5 G to L citations (all actual harm) across 5 surveys in the last 36 months, the latest Apr 3, 2026.")
  })

  it("says when there are no citations at all", () => {
    const p = { ...p555806, citations: [] } as unknown as Profile
    expect(plainText(caseBrief(p)[1]!)).toBe("No citations in the last 36 months.")
  })
})
