/**
 * Recorded API responses for development and tests, answered in place of the network (npm run dev:fixtures).
 * The JSON files are real data recorded by scripts/record_ui_fixtures.py; this file only routes requests to them,
 * and filters and pages the list the way the API contract (src/api/openapi.yaml) describes.
 */
import evidenceSearch from "./evidence_search.json"
import facilities from "./facilities.json"
import ops from "./ops.json"
import opsReport from "./ops_report.json"
import overview from "./overview.json"
import portfolioBook from "./portfolio_book.json"
import portfolioBrief from "./portfolio_brief.json"
import status from "./status.json"

const profiles = import.meta.glob<{ default: unknown }>("./facility/*.json", { eager: true })
// Agent 1's briefs, one per facility and question type: the fallback template's (fallback is true in every one)
const briefs = import.meta.glob<{ default: unknown }>("./brief/*.json", { eager: true })
const QUESTION_TYPES = ["overview", "citations", "penalties"]

const dataAsOf = overview.data_as_of
type Row = (typeof facilities.items)[number]

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

function error(status: number, code: string, message: string): Response {
  return json({ error: { code, message, request_id: "fixture", retry_after_s: null } }, status)
}

export function listFacilities(params: URLSearchParams) {
  const q = (params.get("q") ?? "").trim().toLowerCase()
  const state = params.get("state")
  const decile = params.get("decile")
  const offset = Number(params.get("offset") ?? 0)
  const limit = Math.min(Number(params.get("limit") ?? 50), 100)
  const sort = params.get("sort") ?? "p_desc"
  const chain = params.get("chain")
  const ccns = params.get("ccns")?.split(",")
  const book = ccns && new Set(ccns)
  let rows: Row[] = facilities.items.filter(
    (r) =>
      (!q || r.ccn.toLowerCase() === q || [r.name, r.city].some((s) => s?.toLowerCase().includes(q))) &&
      (!state || r.state === state) &&
      (!decile || r.risk_decile === Number(decile)) &&
      (!chain || r.chain_id === chain) &&
      (!book || book.has(r.ccn)),
  )
  if (sort === "p_asc") rows = [...rows].reverse()
  if (sort === "name_asc") rows = [...rows].sort((a, b) => (a.name ?? "").localeCompare(b.name ?? ""))
  // missing_ccns is null without a book, as the API sends it (schemas/data.py FacilityPage)
  const page: { items: Row[]; total: number; offset: number; limit: number; data_as_of: typeof dataAsOf; missing_ccns: string[] | null } =
    { items: rows.slice(offset, offset + limit), total: rows.length, offset, limit, data_as_of: dataAsOf, missing_ccns: null }
  if (!ccns) return page
  // shortcut: the recordings hold the 500 riskiest and the demo book, so any other CCN reads as not scored here
  const scored = new Set(facilities.items.map((r) => r.ccn))
  return { ...page, missing_ccns: ccns.filter((c) => !scored.has(c)) }
}

/** The signed-out page's aggregates, from the same recordings, as the API's public summary picks them
 * (evidence/ops_view.public_evaluation). */
export function publicSummary() {
  const e = ops.evaluation
  return {
    data_as_of: dataAsOf,
    scored_at: status.scored_at,
    n_facilities: status.n_facilities,
    deciles: overview.deciles,
    evaluation: {
      test_months: e.test_months,
      rows: e.rows,
      positives: e.positives,
      ranking: {
        base_rate: e.ranking.base_rate,
        pr_auc: e.ranking.pr_auc,
        precision_at_10: e.ranking.precision_at_10,
        lift_at_10: e.ranking.lift_at_10,
      },
      pr_auc_interval: e.intervals.pr_auc,
      ece: e.probability.ece,
      baselines: e.baselines,
    },
  }
}

// The signed-in user's watchlist (backend/app/routers/accounts.py). Kept in localStorage, so it survives a reload of
// npm run dev:fixtures as the bucket keeps it for the API; tests clear localStorage between cases.
const WATCHLIST_KEY = "precursor-fixture-watchlist"
const KEEP_MS = 45 * 24 * 3600 * 1000

async function watchlist(input: RequestInfo | URL): Promise<Response> {
  if (input instanceof Request && input.method === "PUT") {
    const ccns: unknown = JSON.parse(await input.text()).ccns
    if (!Array.isArray(ccns) || ccns.length > 100 || !ccns.every((c) => /^[0-9A-Za-z]{6}$/.test(String(c))))
      return error(400, "bad_request", "A malformed CCN, or more than 100.")
    const saved = { ccns: [...new Set(ccns.map((c) => String(c).toUpperCase()))], saved_at: new Date().toISOString() }
    localStorage.setItem(WATCHLIST_KEY, JSON.stringify(saved))
  }
  const saved = JSON.parse(localStorage.getItem(WATCHLIST_KEY) ?? '{"ccns":[],"saved_at":null}')
  const expires = saved.saved_at && new Date(Date.parse(saved.saved_at) + KEEP_MS).toISOString()
  return json({ ccns: saved.ccns, saved_at: saved.saved_at, expires_at: expires ?? null })
}

// The team's access requests (backend/app/routers/admin.py): made-up requesters; an approval lasts until a reload.
// Approving pat@ shows a welcome email that didn't go out.
const accessRequests = [
  { id: "20261207T011948Z-f201b9d3", email: "sam.lee@acmemutual.example", company: "Acme Mutual", received_at: "2026-12-07T01:19:48Z", approved: false },
  { id: "20261206T201500Z-9e8d7c6b", email: "pat@bouncing.example", company: "Bouncing Re", received_at: "2026-12-06T20:15:00Z", approved: false },
  { id: "20261206T153002Z-0a1b2c3d", email: "kim@harborbrokers.example", company: "Harbor Brokers", received_at: "2026-12-06T15:30:02Z", approved: true },
]

function adminAccessRequests(path: string): Response {
  const approve = /^\/api\/v1\/admin\/access-requests\/([^/]+)\/approve$/.exec(path)
  if (!approve) return json({ requests: accessRequests })
  const item = accessRequests.find((r) => r.id === approve[1])
  if (!item) return error(404, "not_found", "That access request doesn't exist, or the bucket deleted it.")
  const first = !item.approved
  for (const r of accessRequests) if (r.email === item.email) r.approved = true
  return json({ ...item, welcome_sent: first ? !item.email.startsWith("pat@") : null })
}

export async function fixtureFetch(input: RequestInfo | URL): Promise<Response> {
  const url = new URL(input instanceof Request ? input.url : String(input), "http://fixtures")
  const path = url.pathname
  if (path === "/api/v1/public/summary") return json(publicSummary())
  if (path === "/api/v1/access-requests") return json({ received: true }, 202)
  if (path === "/api/v1/status") return json(status)
  if (path === "/api/v1/overview") return json(overview)
  if (path === "/api/v1/ops") return json(ops)
  if (path === "/api/v1/ops/report") return json(opsReport)
  if (path === "/api/v1/facilities") return json(listFacilities(url.searchParams))
  if (path === "/api/v1/watchlist") return watchlist(input)
  if (path.startsWith("/api/v1/admin/access-requests")) return adminAccessRequests(path)
  if (path === "/api/v1/evidence/search" && input instanceof Request && input.method === "POST") {
    // only the example questions' answers are recorded (SEARCHES in scripts/record_ui_fixtures.py)
    const question = String(JSON.parse(await input.text()).question ?? "").trim()
    const found = evidenceSearch.find((a) => a.question === question)
    return found
      ? json(found)
      : error(503, "not_recorded", "Recorded data has answers to the example questions only.")
  }
  if (path === "/api/v1/portfolio/brief" && input instanceof Request && input.method === "POST") {
    // only the demo book's brief is recorded (configs/demo_book.yaml), so any other book can't be answered here
    const ccns = new Set<string>(JSON.parse(await input.text()).ccns)
    return ccns.size === portfolioBook.length && portfolioBook.every((c) => ccns.has(c))
      ? json(portfolioBrief)
      : error(503, "not_recorded", "Recorded data has the demo book's brief only: paste the CCNs in configs/demo_book.yaml.")
  }
  const briefOf = path.match(/^\/api\/v1\/facilities\/([0-9A-Z]{6})\/brief$/)?.[1]
  if (briefOf && input instanceof Request && input.method === "POST") {
    const text = await input.text()
    const question = (text ? JSON.parse(text).question_type : undefined) ?? "overview"
    if (!QUESTION_TYPES.includes(question)) return error(400, "bad_request", "question_type isn't one of the questions.")
    const brief = briefs[`./brief/${briefOf}-${question}.json`]
    return brief ? json(brief.default) : error(404, "not_found", `No brief for CCN ${briefOf} in the fixtures.`)
  }
  const ccn = path.match(/^\/api\/v1\/facilities\/([0-9A-Z]{6})$/)?.[1]
  if (ccn) {
    const profile = profiles[`./facility/${ccn}.json`]
    return profile ? json(profile.default) : error(404, "not_found", `No facility profile for CCN ${ccn} in the fixtures.`)
  }
  return error(404, "not_found", `No fixture for ${path}.`)
}
