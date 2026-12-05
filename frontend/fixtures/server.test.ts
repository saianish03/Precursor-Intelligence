import facilities from "./facilities.json"
import { fixtureFetch, listFacilities } from "./server"

const list = (q: Record<string, string>) => listFacilities(new URLSearchParams(q))

describe("the fixture list follows the API contract", () => {
  it("pages the riskiest first", () => {
    const page = list({ limit: "20", offset: "20" })
    expect(page.items).toHaveLength(20)
    expect(page.items[0]!.ccn).toBe(facilities.items[20]!.ccn)
    expect(page.total).toBe(facilities.items.length)
  })
  it("finds by exact CCN, by name or city, and filters by state and tenth", () => {
    expect(list({ q: "145584" }).items.map((r) => r.ccn)).toEqual(["145584"])
    expect(list({ q: "mattoon" }).items.every((r) => /mattoon/i.test(`${r.name} ${r.city}`))).toBe(true)
    const il = list({ state: "IL", decile: "1" })
    expect(il.total).toBeGreaterThan(0)
    expect(il.items.every((r) => r.state === "IL" && r.risk_decile === 1)).toBe(true)
  })
  it("lists a book of CCNs, riskiest first, and names the ones not scored this month", () => {
    const page = list({ ccns: "145427,999999,145584" })
    expect(page.items.map((r) => r.ccn)).toEqual(["145584", "145427"])
    expect(page.total).toBe(2)
    expect(page.missing_ccns).toEqual(["999999"])
    expect(list({}).missing_ccns).toBeNull()
  })
  it("filters by chain", () => {
    const page = list({ chain: "776" })
    expect(page.total).toBeGreaterThan(1)
    expect(page.items.every((r) => r.chain_id === "776")).toBe(true)
  })
  it("caps the page size at 100", () => {
    expect(list({ limit: "500" }).items).toHaveLength(100)
  })
  it("answers an unknown facility with the API's 404 error body", async () => {
    const res = await fixtureFetch("/api/v1/facilities/ZZZZZZ")
    expect(res.status).toBe(404)
    expect((await res.json()).error.code).toBe("not_found")
  })
  it("answers a brief by its question, an overview with no body, and refuses a question off the list", async () => {
    const brief = (ccn: string, body?: unknown) =>
      fixtureFetch(
        new Request(`http://fixtures/api/v1/facilities/${ccn}/brief`, {
          method: "POST",
          body: body === undefined ? undefined : JSON.stringify(body),
        }),
      )
    expect((await (await brief("145584", { question_type: "penalties" })).json()).question_type).toBe("penalties")
    expect((await (await brief("145584")).json()).question_type).toBe("overview")
    expect((await brief("145584", { question_type: "drivers" })).status).toBe(400)
    expect((await brief("ZZZZZZ")).status).toBe(404)
  })
})

describe("the fixture watchlist follows the API contract", () => {
  const get = async () => (await fixtureFetch("/api/v1/watchlist")).json()
  const put = (ccns: string[]) =>
    fixtureFetch(new Request("http://fixtures/api/v1/watchlist", { method: "PUT", body: JSON.stringify({ ccns }) }))
  afterEach(() => localStorage.clear())

  it("starts empty, never saved", async () => {
    expect(await get()).toEqual({ ccns: [], saved_at: null, expires_at: null })
  })
  it("saves the whole list upper-cased, a repeat once, and says when it would expire", async () => {
    const res = await put(["145584", "04e262", "145584"])
    expect(res.status).toBe(200)
    const saved = await get()
    expect(saved.ccns).toEqual(["145584", "04E262"])
    expect(Date.parse(saved.expires_at) - Date.parse(saved.saved_at)).toBe(45 * 24 * 3600 * 1000)
  })
  it("refuses more than 100 or a malformed CCN, as the API does", async () => {
    const many = Array.from({ length: 101 }, (_, i) => String(100000 + i))
    expect((await put(many)).status).toBe(400)
    expect((await put(["14558"])).status).toBe(400)
    expect((await get()).ccns).toEqual([])
  })
})
