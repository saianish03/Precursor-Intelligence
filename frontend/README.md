# frontend/: the Precursor Intelligence workbench (React)

The app underwriters use: this month's scores, facility search, each facility's score with its drivers, citations
and penalties, the model's health, and what the CMS requirements say. It is served by the API's Cloud Run service from the
built `dist/` (`docs/adr/0001-ui-hosting-and-auth.md`).

**Stack:** React 19, Vite, TypeScript, Tailwind CSS 4, TanStack Query, React Router, a typed client generated from the
API contract (`openapi-fetch`), Vitest and Testing Library. Fonts are self-hosted (Public Sans, Merriweather, Roboto
Mono).

## Run it
```bash
cd frontend
npm ci
npm run dev:fixtures          # recorded real data, no API and no sign-in: http://localhost:5173
API_ORIGIN=http://localhost:8000 VITE_GOOGLE_CLIENT_ID=<client id> npm run dev   # against a local API
```

| Command | What it does |
|---|---|
| `npm run lint` / `npm run typecheck` | ESLint; TypeScript with no emit |
| `npm test` | Component and unit tests, on the recorded fixtures |
| `npm run build` | Typecheck, then the production build in `dist/` |
| `npm run gen:api` | Regenerate `src/api/schema.d.ts` from `src/api/openapi.yaml` |

## Layout
```
src/
  app/          shell (rail, freshness line), routes, Google sign-in
  api/          the contract (openapi.yaml), its generated types, the client and the query hooks
  components/   states (loading, empty, error), the evidence mark, shared table and scale pieces
  features/     overview, facilities, facility (profile), model (health), regulations (evidence search)
  lib/          formatting: dates as calendar days, probabilities, names
  styles/       design tokens (Tailwind theme) and base styles
fixtures/       recorded API responses and the fixture server (dev and tests only)
```

## Fixtures
Real data, recorded by `scripts/record_ui_fixtures.py` from one scored month in GCS; never edit them by hand:
```bash
uv run --extra pipeline --extra agents python scripts/record_ui_fixtures.py --root precursor-intel-mlops-data --v 2026-11
```
The list holds the 500 riskiest facilities and the demo book's (`configs/demo_book.yaml`), and the full profiles are the three riskiest, one in the 5th tenth, one in
the least risky tenth, one with no chain, and the three the tests read by CCN (145938, 445331, 555806). The model page's status, evaluation and gates come from the current
`build-evidence` build (`agents/evidence/_current.json`), the same files the API serves; the month must match it.
Agent 1's briefs (`brief/<ccn>-<question type>.json`, for every profile), Agent 3's model report (`ops_report.json`)
and Agent 4's brief of the demo book (`portfolio_brief.json`, its CCNs in `portfolio_book.json`, from
`configs/demo_book.yaml`) are the fallback templates' over that same build, recorded through the agent runner with no
model call, so `fallback` is true in each; their floats are rounded to 12 places, so a re-recording is identical on
any machine. So are Agent 2's answers to the evidence search's examples (`evidence_search.json`, one of them an
abstention). The fixture server answers a book brief for the demo book only, and a search for those questions only.

## Design
The product brief is `PRODUCT.md` at the repo root; the visual direction ("The Register": every claim ends in a
citation that resolves to its CMS record) is in `DESIGN.md`. Colours, type and sizes are
tokens in `src/styles/index.css`; use them rather than raw values.
- **Probabilities are model estimates.** Never write that a facility "will be cited".
- **Every score shows its month and model.**
- **Colour is never the only signal:** severity and the tenth also appear as text.
- **The signed-out pages show no facility, chain or CCN,** only the month's totals.

## Where each number comes from

`status` = `useStatus()`, `overview` = `useOverview()`, `summary` = `usePublicSummary()`, all in `src/api/queries.ts`.
"Month" is always `fmtMonth(data_as_of.score_month)`, for example "November 2026".

| Screen | On screen (November 2026 examples) | Source |
|---|---|---|
| Landing hero | "each of the 14,681 ... homes" | `summary.n_facilities` |
| Landing hero | "November 2026 scores · model v3 · public CMS data" | month and `summary.data_as_of.model_version` |
| Landing figures | 14,681 nursing homes scored | `summary.n_facilities`, caption "nursing homes scored, {Mon YYYY}" |
| Landing figures | 59.4% average risk in the riskiest tenth | `summary.deciles` row with `risk_decile === 1`, `.mean_p` |
| Landing figures | 65.2% "of our riskiest 10% were cited within 12 months" | `summary.evaluation.ranking.precision_at_10` (the API has no top-5% figure) |
| Landing figures | 1.85× better than chance | `summary.evaluation.ranking.lift_at_10` (precision in the riskiest 10% over the base rate), two decimals then "×", caption "as likely to be cited in our riskiest 10% as the average home" |
| Landing "What we predict" | "25.4% of homes got one" | `summary.evaluation.ranking.base_rate` |
| Landing map | the state columns | **an illustration, not data:** headline "Where risk sits, state by state."; `HoloMap decorative` with a fixed, made-up set of columns (no figures, names or tooltips), tagged "Illustration"; it doesn't read `/public/summary`. Line under the map "Sign in to see each state's share of the riskiest homes." |
| Landing "Inside the app" cards | no example facility, chain or state figures (signed-out pages show none) | card 3 shows "F689 · accident supervision" |
| Sign-in screen | "14,681 homes scored", "model v3 · scored Dec 3, 2026" | `summary.n_facilities`, `model_version`, `fmtDate(summary.scored_at)` |
| Top bar | "Scores for Nov 2026 · Model v3, LightGBM · Scored Dec 3, 2026" and pills | `status` (the current freshness line already does this; keep its logic) |
| Rail foot | "Production model v3 · LightGBM · Scored ... · 2 data flags" | `status.model_version`, `modelName(status.candidate)`, `status.scored_at`, `status.flags.length` (link to `/model#drift`) |
| Overview title | "November 2026" and its sentence | month; `status.n_facilities`, `model_version`, `status.base_rate` (the sentence around them is written into the page) |
| KPI 1 | Facilities scored | `status.n_facilities`; sub "model v{n}, scored {date}" |
| KPI 2 | Average in the riskiest tenth | `overview.deciles` tenth 1 `.mean_p`; sub "vs {tenth 10 mean_p} in the least risky tenth" |
| KPI 3 | Base rate, held-out month | `status.base_rate`; sub "of facilities had a G to L citation" |
| KPI 4 | Illinois homes in the riskiest tenth | the **top state**: the state with the most facilities in the riskiest tenth (highest `n_top_decile`; Illinois in November). Label "{State name} homes in the riskiest tenth", value its `n_top_decile`, sub "{share} of the {n} scored there" |
| Risk overview map | a column per state | `overview.states` without a null `state`: `value = n_top_decile / n`, `label = "{n_top_decile} of {n} homes in the riskiest tenth"`. AK, HI, PR and GU have no column on the map but stay in the tables |
| Risk overview side list | 5 states with the highest share | `overview.states` without a null `state`, with `n >= 20`, sorted by `n_top_decile / n`, highest first, top 5 (it may start with a small state such as Delaware: that's expected, it's a share) |
| Risk overview, a state picked | "Top 5 in {State}" | `useFacilities({ state, sort: "p_desc", limit: 5 })`; line "{share} of {n} homes in the riskiest tenth · average {mean_p}" from `overview.states` |
| Riskiest facilities | top 10 | `overview.riskiest.slice(0, 10)` |
| Average by tenth | 10 bars | `overview.deciles`, `mean_p` on a fixed 0 to 100% scale |
| States table | 10 states | `overview.states` sorted by `n_top_decile`, highest first, top 10 |
| Chains table | chains | `overview.chains` in the order the API gives |
| Executive brief | a panel of the month's figures | no AI part (Known gaps, below) |
| Facilities list | 50 per page | `useFacilities({ q, state, decile, chain, ccns, sort, offset, limit: 50 })` from the URL (existing) |
| Book line | "Not scored: ..." | `missing_ccns` of the same response |
| Your watchlist | rows for the starred CCNs | `useFacilities({ ccns: ccns.join(","), sort: "p_desc", limit: 100 })`: one page, since the watchlist holds at most 100 (the API caps `limit` at 100) |
| Watchlist KPIs | watched, average risk, in the riskiest tenth, expected | from those rows: count, mean of `p`, count with `risk_decile === 1`, sum of `p`; "vs {status.base_rate} base rate" |
| Facility page | everything | `useFacility(ccn)` (existing) |
| Model health | everything | `useOps()` (existing) |
| Every AI panel | the answer | `useBrief`, `usePortfolioBrief`, `useEvidenceSearch`, `useOpsReport` (existing) |

## Known gaps

What the app shows in a limited form, and why. Each could become a backend change later.

| The design showed | Why it isn't real data yet | What the app shows |
|---|---|---|
| Columns on the landing map, "Illinois holds 449 ..." | `/public/summary` has no per-state figures | An illustration: fixed, made-up columns tagged "Illustration", and a general headline |
| "65.2% of our top 5% were cited" | The summary has precision at 10%, not 5% | The 10% figure, captioned as such |
| Executive brief with an "AI interpretation" | No agent writes a whole-month brief | A white panel of figures, no AI part |
| Signing-in checklist | We can't see those steps | Left out |
| One column per home on the map (Illinois) | Rows have city and state, no coordinates | States only |
| A book brief for any list in fixture mode | The fixture server answers the demo book only | Works for any list on the real API; demo book only in fixtures |
| AI agents and Methodology pages from data | No API behind them | Text written into the app |
