import p145584 from "../../../fixtures/facility/145584.json"
import p145938 from "../../../fixtures/facility/145938.json"
import p445331 from "../../../fixtures/facility/445331.json"
import p555806 from "../../../fixtures/facility/555806.json"
import type { Schemas } from "@/api/client"
import { driverRecords } from "./driverRecords"

type Profile = Schemas["FacilityProfile"]
const reason = (p: Profile, feature: string) => p.reasons.find((r) => r.feature === feature)!
const records = (p: Profile, feature: string) => driverRecords(reason(p, feature), p)

describe("the records a driver counts", () => {
  it("cites each survey with a G to L citation, at its worst citation", () => {
    const p = p445331 as Profile
    const cited = records(p, "n_gplus_surveys_36m")
    expect(cited).toHaveLength(Number(reason(p, "n_gplus_surveys_36m").feature_value))
    for (const r of cited) expect(p.citations.find((c) => c.evidence_id === r.id)!.scope_severity >= "G").toBe(true)
  })

  it("cites the largest fine of the last 24 months", () => {
    const p = p145938 as Profile
    const fine = p.penalties.find((x) => x.fine_amount === 189000)!
    expect(records(p, "max_fine_24m").map((r) => r.id)).toEqual([fine.evidence_id])
  })

  it("cites the abuse citations and complaint surveys it counts", () => {
    expect(records(p555806 as Profile, "n_cat_abuse_24m")).toHaveLength(1)
    expect(records(p145584 as Profile, "n_complaint_surveys_cited_24m")).toHaveLength(19)
  })

  it("cites nothing when the page's records don't add up to the driver's value", () => {
    // 555806's last G to L citation was 1165 days before the cutoff: older than the 36 months on the page.
    const p = p555806 as Profile
    expect(records(p, "days_since_last_gplus")).toEqual([])
    expect(driverRecords({ ...reason(p, "n_cat_abuse_24m"), feature_value: "3" }, p)).toEqual([])
    expect(records(p, "state")).toEqual([])
  })

  it("counts a window the way the features do: after its first day, up to and including the cutoff", () => {
    // gold/features/common.py within(): cutoff - m < date <= cutoff. 555806's cutoff is 2026-11-01.
    const p = p555806 as Profile
    const abuse = (date: string) => ({ ...p.citations[0]!, deficiency_category: "Freedom from Abuse, Neglect, and Exploitation Deficiencies", survey_date: date, evidence_id: `citation:555806:${date}:F0600` })
    const withEdges = { ...p, citations: [abuse("2026-11-01"), ...p.citations, abuse("2024-11-01")] }
    // the cutoff day counts and the window's first day doesn't: 2 abuse citations, not 2 others
    const cited = driverRecords({ ...reason(p, "n_cat_abuse_24m"), feature_value: "2" }, withEdges)
    expect(cited.map((c) => c.id)).toEqual(["citation:555806:2026-11-01:F0600", "citation:555806:2025-09-19:F0605"])
  })
})
