# UI redesign: tasks and PRs

We rebuild the app in `frontend/` to look and work like the approved prototype,
[`prototype.html`](prototype.html) in this folder. Three people, six PRs, and no two open PRs edit the same file.

**How to read this file**

- Each PR below lists its **files**, then numbered **tasks**. Each task says what to **build**, where to **look** in the
  prototype, and when it is **done**.
- **This file wins over the prototype.** Where this file says nothing, copy the prototype exactly: layout, wording,
  order, colours, motion.
- **The prototype has fake parts** (sign-in, recorded answers, an Illinois-only map with home positions). Where the
  real API has no data for something, the task says what to ship instead. Never type a number into the code: every
  figure comes from the API field named in [Where each number comes from](#where-each-number-comes-from).
- **Owners:** Tanoj (colours, landing, sign-in, AI panels, Regulations, AI agents, Methodology), Nishanth (app shell,
  Overview, Facilities, watchlist, facility page), Anish (map, citations, Model health, final checks).
  Riya (Agents 1 and 4) and Aakash (Agent 2) review the screens that show their agent's answer.

**How to open the prototype:** double-click `prototype.html` (it opens in your browser). The intro plays, then the
landing page. Click **Sign in**, then **Continue with Google** (it is simulated) to reach the app. The pages are in the
left rail. The moon button in the top bar switches to dark mode.

## Progress

Update this table in every PR you open: set its status and add its link.

| PR | Owner | Branch | Scope | Can start | Can merge | Status | Link |
|---|---|---|---|---|---|---|---|
| 1 | Tanoj | `feat/ui-foundation` | Colours, dark theme, `AiPanel`, theme helper | now | when its checks pass | Merged | [#220](https://github.com/saianish03/Precursor-Intelligence/pull/220) |
| 2 | Nishanth | `feat/ui-shell` | Shell, routes, shared pieces, stubs | now | after PR 1 merges | Merged | [#222](https://github.com/saianish03/Precursor-Intelligence/pull/222) |
| 3 | Tanoj | `feat/ui-landing-ai` | Landing, sign-in, the five AI panels, Regulations, AI agents, Methodology | after PR 2 merges | any time | Merged | [#226](https://github.com/saianish03/Precursor-Intelligence/pull/226) |
| 4 | Nishanth | `feat/ui-watchlist`, then `feat/ui-screens` | 4a: the watchlist (4.3, 4.4); 4b: Overview, Facilities, facility page | after PR 2 merges | any time | Merged | [#225](https://github.com/saianish03/Precursor-Intelligence/pull/225) (4a), [#227](https://github.com/saianish03/Precursor-Intelligence/pull/227) (4b) |
| 5 | Anish | `feat/ui-map-citations` | Holographic map, citations chart and table, Model health | after PR 2 merges | any time | Merged | [#228](https://github.com/saianish03/Precursor-Intelligence/pull/228) |
| 6 | Anish | `feat/ui-final-checks` | Final checks across the app | after PRs 3, 4, 5 merge | when its checks pass | In review | [#237](https://github.com/saianish03/Precursor-Intelligence/pull/237) |

PR 2 can be written while PR 1 is open, using the names under [Shared names](#shared-names). It merges second.
PRs 3, 4 and 5 run at the same time. PR 6 runs last, when nothing else is open, so it may touch any file.

## Setup, checks and opening a PR

```
cd frontend
npm ci                    # Node 24 or newer
npm run dev:fixtures      # the app on recorded data at http://localhost:5173, no sign-in, no backend
```

- **Branch** from `dev` with the name in the table; the PR merges into `dev`.
- **Before asking for review**, all four pass in `frontend/`: `npm run lint`, `npm run typecheck`, `npm test`,
  `npm run build`.
- **Look at it:** open your pages in `npm run dev:fixtures` next to the same page in the prototype, in light and in
  dark. Put a light and a dark screenshot of each page you changed in the PR description.
- **In the PR description:** link this file, copy your PR's task list and tick what is done, and say anything you
  could not do.
- **Fixture mode skips sign-in.** The signed-out landing is visible there only at `/home` (as a signed-in user). The
  sign-in screen is checked in its test and with `npm run dev` (without fixtures), where it shows "Google sign-in
  couldn't load" when no client ID is set: that is expected.
- **Merge conflicts:** merge `dev` into your branch. Don't rebase or force-push a branch someone has reviewed.

## Rules

1. **Only your files.** The [file table](#who-owns-which-file) says who owns each one. Anyone may *import* any
   file; only its owner *edits* it. Need a change in someone else's file? Ask its owner.
2. **No raw colours.** Use the token classes (`bg-paper`, `text-ink`, `text-risk`, `border-rule`, `bg-accent-teal`,
   ...). Never write a hex value or `bg-white`/`text-black` in a component: dark mode then works by itself. The one
   exception is a `<canvas>` (the map), which reads the tokens with `getComputedStyle`.
3. **Nobody but Tanoj edits `styles/index.css`.** Need a colour or a class that isn't there? Ask Tanoj; he adds it in
   a small PR.
4. **Product rules stay:** a probability is called a model estimate; every score shows its month and model version;
   colour is never the only signal (pair it with text); nothing is made up (see [Known gaps](#known-gaps)).
5. **The signed-out landing shows no facility, chain or CCN**, only the month's totals.
6. **Every animation stops under reduced motion** (`prefers-reduced-motion: reduce`): the thing is shown in its final
   state at once.
7. **Remove the prototype's "Real" and "Real records" tags.** In the app everything is real. Keep "Illustrative
   scores" on the landing's street picture, which is made up.
8. **Tests:** every new component gets a test file beside it. Keep the existing tests passing; change a test only
   when its page changed on purpose.
9. **Shared test files** (`features/pages.test.tsx`, `features/a11y.test.tsx`): in PRs 3 to 5 add or edit only the
   cases for your own pages. If two PRs both add cases, the second to merge keeps both.
10. **No new npm packages** unless your task names one. PR 5 adds `topojson-client`; nobody else adds any.

## Who owns which file

All paths are under `frontend/` unless they start with `docs/` or are `DESIGN.md`. A test file belongs to the owner of
the file it tests.

| Owner | Files |
|---|---|
| Tanoj | `index.html`, `src/styles/index.css`, `src/lib/theme.ts` (new), `DESIGN.md` (repo root), `src/components/AiPanel.tsx` (new), `src/components/agent.tsx`, `src/components/evidence.tsx`, `src/app/auth.tsx`, `src/app/Wordmark.tsx`, everything in `src/features/landing/`, `src/features/overview/ExecutiveBrief.tsx`, `src/features/facility/BriefPanel.tsx`, `src/features/facilities/BookBrief.tsx`, `src/features/model/ModelReport.tsx`, everything in `src/features/regulations/`, `src/features/agents/`, `src/features/method/` |
| Nishanth | `src/app/Shell.tsx`, `src/app/routes.tsx`, `src/components/ui.tsx`, `src/components/states.tsx`, `src/lib/format.ts`, `src/lib/csv.ts`, `src/lib/keys.ts`, `src/lib/watchlist.ts` (new), `src/features/overview/OverviewPage.tsx`, `src/features/facilities/FacilitiesPage.tsx`, `src/features/facilities/FacilityTable.tsx`, everything in `src/features/watchlist/`, `src/features/facility/FacilityPage.tsx`, `src/features/facility/CaseBrief.tsx`, `src/features/facility/caseSentences.ts`, `src/features/facility/driverRecords.ts` |
| Anish | `src/components/HoloMap.tsx` (PR 2 creates a stub; Anish owns it from PR 5), `public/us-states-10m.json` (new), `src/lib/states.ts`, `src/features/facility/Citations.tsx` (PR 2 adds one wrapper; Anish owns it from PR 5), `src/features/model/ModelPage.tsx`; in PR 6, any file |
| Nobody (ask the team first) | `src/api/*`, `fixtures/*`, `src/main.tsx`, `src/test/*`, `package.json` (except PR 5's one package), `vite.config.ts`, everything outside `frontend/` |

PR 2 (Nishanth) also **creates** these stub files once, and their owners fill them later:
`src/components/HoloMap.tsx` (Anish), `src/features/landing/HomePage.tsx` (Tanoj),
`src/features/overview/ExecutiveBrief.tsx` (Tanoj), `src/features/agents/AgentsPage.tsx` (Tanoj),
`src/features/method/MethodPage.tsx` (Tanoj), `src/features/watchlist/WatchlistPage.tsx` (Nishanth). PR 2 also adds
the `Citations` wrapper to `src/features/facility/Citations.tsx`.

## Shared names

These names are fixed now, so PRs 2 to 5 can be written at the same time. Don't rename them; if one must change,
change it here first and tell the others.

### Theme

- `<html data-theme="light">` or `<html data-theme="dark">`. Default light. Saved in `localStorage` under
  `precursor-theme` (values `"light"` or `"dark"`).
- `index.html` (PR 1) has a small inline script that sets `data-theme` from `localStorage` before the page draws, so
  dark mode never flashes white.
- `src/lib/theme.ts` (PR 1) exports `useTheme(): { theme: "light" | "dark"; setTheme(t): void; toggle(): void }`.
  `setTheme` sets the attribute and saves it. The switch in the top bar (PR 2) only calls `toggle()`.
- Tailwind's `dark:` prefix works (`dark:bg-...`), but you should rarely need it: the tokens change by themselves.
- The AI panel is the same blue in both themes. The signed-out pages (landing, sign-in, `/home`) are navy in both
  themes: they use `brand`, `night` and `night-2`, which never change.

### Colour tokens

Use them as Tailwind classes: `bg-<name>`, `text-<name>`, `border-<name>`, `fill-<name>`, `stroke-<name>`, and with an
opacity like `bg-risk/20`.

| Token | Light | Dark | What it is for |
|---|---|---|---|
| `ground` | `#f7f7f5` | `#0f1113` | page background behind the panels |
| `paper` | `#ffffff` | `#171a1e` | panels, cards, inputs, table backgrounds |
| `ink` | `#14181f` | `#e8eaed` | body text, headings |
| `muted` | `#59606b` | `#a0a6ae` | notes, captions, table heads, second lines |
| `rule` | `#dcdcd8` | `#353a42` | control borders, panel borders |
| `rule-soft` | `#ececea` | `#262a30` | row lines, bar tracks, skeletons |
| `navy` | `#14284b` | `#121417` | the rail background |
| `navy-2` | `#1f3a68` | `#1d2126` | rail item hover and active fill |
| `rail-text` | `#d3dceb` | `#c4c9cf` | rail item text |
| `on-navy` | `#ffffff` | `#ffffff` | any text or icon on `navy`, `brand` or `night` (never use `text-paper` for this: paper turns dark in dark mode) |
| `brand` | `#14284b` | `#14284b` | signed-out pages: masthead, sign-in panel |
| `night`, `night-2` | `#08142a`, `#0d1f3d` | same | signed-out pages' dark sections, the Overview "Risk overview" panel |
| `link` | `#0f766e` | `#2dd4bf` | links, text buttons, the focus ring |
| `link-tint` | `#e1f2ef` | teal at 14% | evidence chip background |
| `risk` | `#c2361f` | `#ff7a66` | risk numbers as text, G to L severity |
| `risk-tint` | `#fde4dd` | coral at 16% | light background behind risk |
| `lowers` | `#22a06b` | `#6fcf97` | bars for features that lower risk |
| `attn`, `attn-tint` | `#965700`, `#fbefd6` | `#f0b45a`, amber at 14% | warning pills: "Gold data not verified", "Differs from the training data" |
| `mark`, `mark-edge` | `#fff4c2`, `#c99a00` | `#4a3d12`, `#f6c453` | a marked record (the evidence chips' highlight) |
| `sev-low` | `#e9e9e6` | `#2a2e34` | A to F severity badge background |
| `survey` | `#6b717b` | `#8d939c` | grey marks that must stay visible (3:1) |
| `sev-ij` | `#e2412b` | `#ff6b4a` | citation dots and keys: immediate jeopardy, J to L |
| `sev-harm` | `#8e2a1e` | `#d4554a` | actual harm, G to I |
| `sev-mid` | `#c07a1e` | `#e0a050` | D to F |
| `sev-min` | `#3b6ea5` | `#6f9fd8` | A to C |
| `accent-teal`, `accent-teal-2` | `#14b8a6`, `#0f766e` | `#2dd4bf`, `#5eead4` | primary buttons, KPI 1's line, the top bar's moving line |
| `accent-coral`, `accent-red` | `#ff6b4a`, `#e2412b` | same | rank badges 1 and 2, KPI 2 and 4 lines, raising bars, the probability gradient |
| `accent-amber` | `#f5a524` | same | rank badge 3, KPI 3's line, the "watch" pill |
| `accent-rose` | `#ff5d7a` | same | KPI 4's line |
| `accent-green` | `#22a06b` | same | the "low" pill |
| `on-accent` | `#ffffff` | `#0f1113` | text on a filled accent (the primary button) or on `risk` (a G to L badge) |
| `ai-from`, `ai-via`, `ai-to` | `#0b2152`, `#0e2d6a`, `#123b85` | same | the AI panel's gradient (you never need these: use `AiPanel`) |
| `ai-ink`, `ai-muted`, `ai-chip`, `ai-accent` | `#eaf3ff`, `#a8c2e8`, `#8fe4ff`, `#5cd6ff` | same | text, notes, chips and the pulsing dot on the AI panel |
| `ai-edge`, `ai-line` | light blue at 42%, at 18% | same | the AI panel's border and inner lines |

The accent colours are for lines, bars, pills, badges and big numbers. For small text use `link`, `risk` or `attn`,
which are dark enough to read.

**Inside an `AiPanel` the usual tokens are re-set for the blue**: `text-ink`, `text-muted`, `text-link`,
`border-rule-soft`, `bg-link-tint`, `bg-mark` all read correctly on the blue, so the content of an existing brief
works inside the panel unchanged.

### Other tokens and classes (PR 1)

| Name | Use |
|---|---|
| `rounded-panel` | 14px corners for panels and cards |
| `shadow-panel` | the soft panel shadow (stronger in dark) |
| `shadow-overlay` | floating things only: the mark bar, a chip's preview, a tooltip |
| `animate-rise` | a panel rising in on page open (0.5 s). Stagger with `style={{ animationDelay: "60ms" }}`, 60ms steps |
| `animate-flow` | the top bar's moving colour line |
| `font-sans`, `font-serif`, `font-mono` | Public Sans for everything; Merriweather only for an AI answer's prose; Roboto Mono for CCNs, F-tags, evidence and run IDs |
| `text-sm`, `text-base`, `text-xl`, `text-display` | 13px, 14px, 24px, 34px. Page titles use `text-3xl` (30px); KPI figures use `text-3xl` |
| `.ai-button` | the one filled button inside an `AiPanel` ("Write the brief") |

### Components and helpers

**`AiPanel`** (`src/components/AiPanel.tsx`, PR 1, Tanoj)

```tsx
<AiPanel title="Investigation brief" source="AI, from this page's records" actions={<button className="ai-button">Write the brief</button>}>
  ...the answer...
</AiPanel>
```

`AiPanel({ title: string; source: string; actions?: ReactNode; children: ReactNode; className?: string; id?: string })`
draws a `<section>` named by its title: the blue gradient, a faint grid, a light sweeping the top edge, an "AI" badge
before the title, a pulsing dot before the source line, and `actions` on the right of the header. Use it only for text
an agent wrote. Never for text the code builds from records (Case in brief, Executive brief): those go in a white
`Panel`.

**Shared pieces in `src/components/ui.tsx`** (PR 2, Nishanth). Existing exports stay. New:

| Export | Props | Looks like (prototype) |
|---|---|---|
| `Panel` | `{ title?: string; sub?: string; actions?: ReactNode; children; className?; id?; i?: number }` | white card, `rounded-panel`, `shadow-panel`, `border-rule-soft`; on hover the border turns into a teal, coral, amber gradient. Header: bold title, muted `sub` under it, `actions` on the right. `i` is its position on the page, for the rise-in stagger |
| `Kpi` | `{ label: string; value: number; format: (n: number) => string; sub: string; note?: ReactNode; tone: "teal" \| "coral" \| "amber" \| "rose" }` | Overview's four cards: a 3px gradient line on top in `tone`, the number counting up from 0 over 1 s, `coral` and `rose` numbers in `text-risk`; `note` under `sub` (the state card's data flag) |
| `Pill` | `{ tone: "risk" \| "watch" \| "low" \| "attn" \| "neutral"; children }` | small rounded label |
| `RankBadge` | `{ rank: number }` | 1 and 2 coral-to-red, 3 amber, others grey |
| `RiskMeter` | `{ p: number }` | the thin bar under a probability, 0 to 100% |
| `Probability` | `{ p: number }` | the percentage in the orange-to-red gradient text, then a `RiskMeter` |
| `button` | `(variant: "primary" \| "line" \| "text") => string` | class names for a `<button>`, `<a>` or `<Link>`: primary `bg-accent-teal-2 text-on-accent`, line white with a border, text a teal link |
| `PageHead` | `{ title: string; sub?: ReactNode; actions?: ReactNode }` | the page title block at the top of every page |
| `CountUp` | `{ value: number; format: (n: number) => string }` | a number counting up once when shown (instant under reduced motion). Screen readers get only the final value: the moving number is `aria-hidden` and `format(value)` sits beside it in `sr-only` text |

**`HoloMap`** (`src/components/HoloMap.tsx`, stub in PR 2, built in PR 5)

```ts
type StateValue = { state: string; value: number; label: string } // state: two-letter code, value: 0 to 1
HoloMap({ states: StateValue[]; onPickState?: (state: string) => void; selected?: string | null;
          autoSway?: boolean; ctrlZoom?: boolean; className?: string })
```

`value` sets the height of the state's column of light (1 = full height); `label` is the tooltip's second line, for
example "449 of 690 homes in the riskiest tenth". An empty `states` draws the map with no columns. The stub draws a
`night` box, 420px tall, with the text "Risk map", and calls nothing.

**`Citations`** (`src/features/facility/Citations.tsx`): PR 2 adds
`Citations({ citations: Citation[]; scoreMonth: string })`, which renders the existing `CitationStrip`, `SeverityGrid`
and `CitationTable` in that order. The facility page renders `<Citations>` and `<PenaltyTable>`. PR 5 rewrites what is
inside `Citations` and keeps its props.

**`useWatchlist`** (`src/lib/watchlist.ts`, PR 4): `useWatchlist(): { ccns: string[]; has(ccn): boolean;
toggle(ccn): void; clear(): void }`. Saved in `localStorage` under `precursor-watchlist` as a JSON array of CCNs, newest
first, **at most 100** (the API's page size, so the watchlist loads in one request): starring a 101st facility does
nothing but show the toast "Your watchlist holds up to 100 facilities". Every component that uses it updates when it
changes (also across browser tabs, via the `storage` event).
Until PR 4 merges, the rail's watchlist count (PR 2) shows nothing.
**Saved to the account** (`GET` and `PUT /api/v1/watchlist`, the accounts PR, `feat/api-accounts`): the hook reads
the list from the API instead of `localStorage` and saves the whole list on each change, with the same interface. The
API keeps a list 45 days after its last save (the agents bucket's lifecycle), so the hook also saves the same list once
a day when the user visits (when `saved_at` is before today): a watchlist lasts 45 days after the last visit, and
nobody is asked to save anything. Besides the interface above it has `add(ccns)` (adds the ones not yet watched, one
toast, one save) and `status` and `error` (the load, so a page can tell "loading" from "empty"). A change waits for the
saved list, and saves go out one at a time, so quick clicks land in order. The fixture server answers
`/api/v1/watchlist` from `localStorage` (`precursor-fixture-watchlist`), so `npm run dev:fixtures` keeps the list across
a reload.

**`toast(text)`** (`src/components/Toast.tsx`, PR 4): a short message at the bottom of the page, in a status region
named "Notifications" (`<Toaster />` sits in the shell).

**`FromList`** (exists in `FacilityTable.tsx`): `{ back: string; list: string[] }`, passed as router state when a
facility is opened from a list. The facility page uses it for the back link and Previous / Next.

**`BookBrief`** (`src/features/facilities/BookBrief.tsx`, Tanoj): `BookBrief({ ccns: string; autoStart?: boolean })`.
`ccns` is comma-separated; `autoStart` asks for the brief at once instead of waiting for "Write the book brief". PR 1
adds `autoStart`, so PR 4's watchlist can use it whichever of PRs 3 and 4 merges first.

**Stub pages** (PR 2 creates; each renders `<PageHead title="..." />` and the line "Coming in PR n"):
`ExecutiveBrief` (no props), `HomePage` (no props), `AgentsPage`, `MethodPage`, `WatchlistPage`.

## Where each number comes from

`status` = `useStatus()`, `overview` = `useOverview()`, `summary` = `usePublicSummary()`, all in `src/api/queries.ts`.
"Month" is always `fmtMonth(data_as_of.score_month)`, for example "November 2026".

| Screen | Prototype shows | Real source |
|---|---|---|
| Landing hero | "each of the 14,681 ... homes" | `summary.n_facilities` |
| Landing hero | "November 2026 scores · model v3 · public CMS data" | month and `summary.data_as_of.model_version` |
| Landing figures | 14,681 nursing homes scored | `summary.n_facilities`, caption "nursing homes scored, {Mon YYYY}" |
| Landing figures | 59.4% average risk in the riskiest tenth | `summary.deciles` row with `risk_decile === 1`, `.mean_p` |
| Landing figures | 65.2% "of our top 5% were cited within 12 months" | **changed:** `summary.evaluation.ranking.precision_at_10`, caption "of our riskiest 10% were cited within 12 months" (the API has no top-5% figure) |
| Landing figures | 1.85× better than chance | `summary.evaluation.ranking.lift_at_10` (precision in the riskiest 10% over the base rate), two decimals then "×", caption "as likely to be cited in our riskiest 10% as the average home" |
| Landing "What we predict" | "25.4% of homes got one" | `summary.evaluation.ranking.base_rate` |
| Landing map | "Illinois holds 449 of the riskiest homes" and the columns | **illustration, not data:** headline "Where risk sits, state by state."; `HoloMap decorative` with a fixed, made-up set of columns (no figures, names or tooltips), tagged "Illustration"; it doesn't read `/public/summary`. Line under the map "Sign in to see each state's share of the riskiest homes." |
| Landing "Inside the app" cards | example lines "Illinois · 449 ...", "Palm Garden of Mattoon · 92.1%" | **removed** (rule 5). Card 3 keeps "F689 · accident supervision" |
| Sign-in screen | "14,681 homes scored", "model v3 · scored Dec 3, 2026" | `summary.n_facilities`, `model_version`, `fmtDate(summary.scored_at)` |
| Top bar | "Scores for Nov 2026 · Model v3, LightGBM · Scored Dec 3, 2026" and pills | `status` (the current freshness line already does this; keep its logic) |
| Rail foot | "Production model v3 · LightGBM · Scored ... · 2 data flags" | `status.model_version`, `modelName(status.candidate)`, `status.scored_at`, `status.flags.length` (link to `/model#drift`) |
| Overview title | "November 2026" and its sentence | month; `status.n_facilities`, `model_version`, `status.base_rate` (sentence copied from the prototype) |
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
| Executive brief | three sections, one "AI interpretation" | **gap:** see task 3.7 |
| Facilities list | 50 per page | `useFacilities({ q, state, decile, chain, ccns, sort, offset, limit: 50 })` from the URL (existing) |
| Book line | "Not scored: ..." | `missing_ccns` of the same response |
| Your watchlist | rows for the starred CCNs | `useFacilities({ ccns: ccns.join(","), sort: "p_desc", limit: 100 })`: one page, since the watchlist holds at most 100 (the API caps `limit` at 100) |
| Watchlist KPIs | watched, average risk, in the riskiest tenth, expected | from those rows: count, mean of `p`, count with `risk_decile === 1`, sum of `p`; "vs {status.base_rate} base rate" |
| Facility page | everything | `useFacility(ccn)` (existing) |
| Model health | everything | `useOps()` (existing) |
| Every AI panel | the answer | `useBrief`, `usePortfolioBrief`, `useEvidenceSearch`, `useOpsReport` (existing) |

---

## PR 1: Foundation (Tanoj)

**Branch** `feat/ui-foundation`. **Waits for** nothing. **Files** `index.html`, `src/styles/index.css`,
`src/lib/theme.ts` + test, `src/components/AiPanel.tsx` + test, `src/app/Wordmark.tsx`,
`src/features/facilities/BookBrief.tsx` + test, `DESIGN.md`.

**1.1 Tokens.**
Build: in `src/styles/index.css`, every token in the two tables above with its light value in `@theme`, the dark
values under `[data-theme="dark"]` (with `color-scheme: dark`), the `dark` variant line
`@custom-variant dark (&:where([data-theme=dark], [data-theme=dark] *));`, `rounded-panel`, `shadow-panel` and the
`rise`, `flow`, `ai-scan` and `ai-pulse` animations.
Done when: `npm run dev:fixtures` still works; every existing page reads the same as before but in the new colours;
setting `document.documentElement.dataset.theme = "dark"` in the browser console turns the page charcoal.

**1.2 No glows.**
Build: no coloured shadows, glows, blurred blobs or colour washes behind content anywhere in the stylesheet. The only
shadows are `shadow-panel` and `shadow-overlay`.
Done when: searching the stylesheet finds no `radial-gradient` outside `.ai-panel` and no coloured `box-shadow`.

**1.3 Theme helper.**
Build: the inline script in `index.html` (reads `precursor-theme`, sets `data-theme` before the app loads, light if
missing or unreadable) and `src/lib/theme.ts` with `useTheme()` as described under Theme.
Done when: a test shows `toggle()` flips the attribute and the saved value, and the hook follows the attribute when
the `index.html` script (the only place that reads the saved theme) sets it.

**1.4 `AiPanel`.**
Build: the component as described above. Its CSS (in `index.css`, class `.ai-panel`): gradient `ai-from` to `ai-via`
to `ai-to` with two soft light patches inside the panel (as the prototype), a 22px grid fading toward the bottom, a 2px
light sweeping along the top edge every 3.6 s, the "AI" badge (mono, 10.5px, dark text on a light blue gradient), a
6px dot that pulses every 2 s before the source line, `ai-edge` border, `rounded-panel`. The sweep and the pulse stop
under reduced motion.
Look: prototype, Portfolio overview, the "Executive brief" panel at the bottom.
Done when: its test finds the section by its title, the source line, the actions and the children; it matches the
prototype's panel in light and dark.

**1.5 Wordmark on navy.**
Build: `Wordmark` and `LogoMark` use `text-on-navy` instead of `text-paper`.
Done when: the rail's logo is still white with `data-theme="dark"`.

**1.6 `BookBrief`'s `autoStart`.**
Build: the `autoStart?: boolean` prop under Shared names; with it, the brief is asked for on mount.
Done when: a test shows the brief is requested at once with `autoStart` and only on the button without it.

**1.7 `DESIGN.md`.**
Build: rewrite it for the new look: the colours and what each is for (the token table), the AI panel and when to use
it, dark mode, the motion list and the reduced-motion rule, panels and KPI cards, the navy signed-out pages. Keep the
rules that still hold: every claim ends in a citation (evidence chips), colour never alone, identifiers in mono,
fixed scales, the mark holds until dismissed. Remove what no longer holds ("rules, not cards", the three-sizes rule,
"oxblood only").
Done when: nothing in it contradicts this file or the prototype.

---

## PR 2: Shell, routes and shared pieces (Nishanth)

**Branch** `feat/ui-shell`. **Can merge after** PR 1. **Files** `src/app/Shell.tsx`, `src/app/routes.tsx`,
`src/components/ui.tsx`, `src/components/states.tsx`, plus the stub files and the `Citations` wrapper listed under
[Who owns which file](#who-owns-which-file).

**2.1 Rail.**
Build: 248px wide, `bg-navy`, sticky full height. Top: the `Wordmark` (links to `/`). Then, in this order, with a
lucide icon before each label:
"Home page" (`House`, to `/home`); a small group label **Risk**; "Portfolio overview" (`LayoutDashboard`, `/`),
"Facilities" (`Building2`, `/facilities`, also active on `/facilities/:ccn`), "Regulations" (`Scale`, `/regulations`),
"Your watchlist" (`Star`, `/watchlist`, with a count bubble showing the number of watched facilities, hidden at 0);
a group label **Trust**; "Model health" (`Activity`, `/model`), "AI agents" (`Bot`, `/agents`), "Methodology"
(`BookOpen`, `/method`). Active item: `bg-navy-2`, white text, `aria-current="page"`. At the bottom, the rail status
block (see the data table). Under 768px the rail becomes a top bar with a menu button (as today).
Look: prototype rail.
Done when: every link goes to its page, the active one is marked, the menu works on a phone width.

**2.2 Top bar.**
Build: sticky, white at 82% with a blur, and a 2px line along its bottom that flows teal, coral, amber
(`animate-flow`; still under reduced motion). Left: the freshness line (keep today's logic and pills). Middle: a search
box "Search name, city or CCN" with a `/` key hint; Enter opens `/facilities?q=<text>`; `/` and Ctrl+K (Cmd+K) focus
it. Right: a "Recorded data" pill when `useSession().fixtures` is true; the theme switch; the user's initials in a
teal circle; "Sign out" (calls `useSession().signOut`).
Theme switch: a 34px round button, moon icon in light (label "Dark mode", title "Switch to dark mode"), sun icon in
dark (title "Switch to light mode"), `aria-pressed` true in dark, calls `useTheme().toggle()`. The icons rotate and
slide as they swap (0.45 s).
Initials: from the email's part before `@`, split on `.`, `_` or `-`: the first letter of the first two parts
("sai.tanoj@..." gives "ST"); one part gives its first two letters; no email (fixtures) shows no circle.
Done when: the switch changes the theme and it survives a reload; search, `/` and Ctrl+K work.

**2.3 Routes.**
Build: inside the shell: `/` (Overview), `/facilities`, `/facilities/:ccn`, `/regulations`, `/watchlist`, `/model`,
`/agents`, `/method`. **Outside** the shell (no rail, no top bar): `/home`, rendering `HomePage`. Keep the not-found
and error pages, restyled.
Done when: each path shows its page or its stub.

**2.4 Stubs and the `Citations` wrapper.** Exactly as under Shared names. Done when the facility page renders through
`<Citations>` and looks as before.

**2.5 Shared pieces.**
Build: `Panel`, `Kpi`, `Pill`, `RankBadge`, `RiskMeter`, `Probability`, `button`, `PageHead`, `CountUp` in
`ui.tsx` as in the table. Restyle the existing `Section`, `DecileMeter`, `Bar`, `Severity`, `th`, `td`, and the
states in `states.tsx` (`Skeleton`, `ErrorPanel`, `Empty`) to the new look. Each page's panels rise in on open with
the 60ms stagger.
Done when: each new piece has a test; existing pages use the restyled pieces without breaking.

---

## PR 3: Landing, sign-in and AI (Tanoj)

**Branch** `feat/ui-landing-ai`. **Can start after** PR 2 merges. **Files** `src/app/auth.tsx`,
`src/features/landing/*`, `src/features/overview/ExecutiveBrief.tsx`, `src/features/facility/BriefPanel.tsx`,
`src/features/facilities/BookBrief.tsx`, `src/features/model/ModelReport.tsx`, `src/components/agent.tsx`,
`src/components/evidence.tsx`, `src/features/regulations/*`, `src/features/agents/*`, `src/features/method/*`.

**3.1 Opening animation.**
Build: on the signed-out landing (not on `/home`), a full-screen navy layer: the logo mark draws in line by line
(the coral short line last), then "**Precursor** Intelligence" and "Nursing-home risk, monthly", and a "Click to skip"
hint. It closes after 2.5 s, on a click, or on any key. Under reduced motion it is not shown.
Look: reload the prototype. Done when: the whole mark is visible before it closes (no line cut off).

**3.2 Landing.**
Build: the navy page in the prototype's order: sticky nav (logo, "How it works", "What we predict", "Risk map",
"Sign in"); the hero (eyebrow, three-line headline, lede, "Sign in with Google" and "Explore the risk map" buttons,
the trust line, and the street picture with its replaying scan and "Illustrative scores" tag); the four figures; Risk
map; How it works (four steps); What we predict (the severity grid); Inside the app (three cards); the closing part;
the footer. Each part fills the screen and the page snaps part by part (off under reduced motion and on small
screens, as the prototype). Figures from [the data table](#where-each-number-comes-from); they count up once when
seen.
Auto-tour: a small bar at the bottom with pause/play, one dot per part and a progress line. It moves through
Overview (7.5 s), Risk map (6.5 s), How it works (5.5 s), What we predict (5 s), Inside the app (5 s), Get access
(stops). The reader scrolling pauses it; if still playing, it picks up from the nearest part after 6 s. A dot jumps
to its part. Hidden under reduced motion.
Risk map part: `HoloMap` with `ctrlZoom` and `autoSway`, see the data table for the headline and the empty states;
clicking it opens the sign-in screen.
Done when: it matches the prototype except the changes in the data table; with the summary loading, the figures show
skeletons; if the summary fails, the figures and the map headline's numbers are left out and both sign-in buttons
still work.

**3.3 Closing part.**
Build: kicker "Make more informed decisions"; the headline "Discover. Prioritize. / Understand. / Investigate.
Verify. Decide." on three lines exactly like that, each word rising in after the one before (160ms apart), "Decide."
in coral; the line under it; on the right "Precursor is onboarding its first underwriting teams." and a white
"Request access" button (see 3.4).
Done when: it matches the prototype at 1440px and stacks on a phone.

**3.4 Sign-in screen.**
Build: every "Sign in" and "Request access" button on the signed-out landing opens the sign-in screen (state inside
`SignIn` in `auth.tsx`, not a route: the router isn't loaded before sign-in). Layout from the prototype: navy left
side (logo, "Welcome back.", the three points, the footer line with real figures), white card on the right ("Sign in
to Precursor", "Access is limited to approved insurer accounts.", **Google's own button** rendered into a ref there,
then "No access yet?"). Under "No access yet?": the prototype's form (work email, company, "Request access"), sent
to `POST /api/v1/access-requests` (the accounts PR); on 202 "Thanks, the Precursor team will be in touch.", on 429 or
503 the error's message. A "‹ Back" link returns to the landing. Leave out the prototype's animated checklist (we can't
know those steps). The 403 and 503 screens keep their logic and take this look.
Done when: the Google button appears on the screen when a client ID is set, and the problem line shows when it can't
load.

**3.5 `HomePage` (`/home`).**
Build: the same landing for a signed-in user, without the intro and without sign-in: every "Sign in", "Sign in with
Google" and "Request access" button reads "Open dashboard" and goes to `/`; clicking the map goes to `/`.
Done when: from the rail's "Home page" you see the landing and can get back with one click.

**3.6 The four agent panels in `AiPanel`.**
Build: Investigation brief (`BriefPanel`, source "AI, from this page's records", the question select and "Write the
brief" as `.ai-button`), Book brief (`BookBrief`, "AI, from this book's records", "Write the book brief"), Regulations
answer (title "Answer", "AI, quoting the CMS requirements"), Model report (`ModelReport`, "AI, from this page's
records", "Write the report"). Keep their logic (asking only on click, the daily-cap notice, the template note,
errors, chips, "n more"). The "agent is writing" state shows the title, the seconds and five skeleton lines that
shimmer in light blue. Answers: summary in Merriweather, section titles, chips, the footer line.
`BookBrief` works from both Facilities (a pasted book) and Your watchlist (`<BookBrief ccns={...} autoStart />`, the
prop PR 1 adds).
Done when: each panel matches the prototype and the existing tests for them pass.

**3.7 Executive brief.**
Build: a **white** `Panel` (not `AiPanel`: no agent writes it), title "Executive brief", sub "from this month's
numbers, no AI". Two sections from the prototype, filled from `overview` and `status`: "Book position" and "Where risk
is concentrated" (name the two states with the most facilities in the riskiest tenth, and the chain with the most expected citations). Leave out
"Recommended focus" and "Regenerate". End with "For a book of your own, paste CCNs on Facilities" linking to
`/facilities`.
Done when: every number in it comes from the API.

**3.8 Regulations page.**
Build: `PageHead` "Regulations" with the prototype's sentence; a white panel with the question box (Enter asks,
Shift+Enter adds a line), "Search the requirements", "Or try one:" and today's three example questions (they are
cached, so they answer at once; leave out the prototype's fourth, "one it should refuse", which isn't); the answer `AiPanel` under it: "Asked: ..." then two columns, "What CMS says" (each quote in a box with its
F-tag and wording month) and "What it says, in plain words" (claims with chips); the refusal box; the fallback note;
the footer line. An F-tag link elsewhere in the app opens `/regulations?q=What does F0689 require?` with the question **filled in,
not asked** (as today, `links.ts`): the reader presses "Search the requirements", so a click never spends a live
Agent 2 run against the daily cap.
Done when: it matches the prototype's Regulations page.

**3.9 AI agents and Methodology pages.**
Build: copy both pages' text and layout from the prototype word for word, except: in the agents table, "Facility
page" links to `/facilities` and "Facilities · book" links to `/facilities`.
Done when: both pages match the prototype.

---

## PR 4: Screens (Nishanth)

**Branch** `feat/ui-screens`. **Can start after** PR 2 merges. **Files** `src/lib/watchlist.ts`,
`src/features/overview/OverviewPage.tsx`, `src/features/facilities/FacilitiesPage.tsx`,
`src/features/facilities/FacilityTable.tsx`, `src/features/watchlist/*`, `src/features/facility/FacilityPage.tsx`,
`src/features/facility/CaseBrief.tsx`, `src/lib/format.ts`, `src/lib/csv.ts`.

**4.1 Portfolio overview (`/`).**
Build, top to bottom: `PageHead` (month, the sentence); four `Kpi` cards (teal, coral, amber, rose; see the data
table); the "Risk overview" panel in `night` with the `HoloMap` on the left (`autoSway`, `selected` = picked state,
`onPickState` shows that state's top 5) and, on the right, the side list (5 states with share, a bar and
"{n_top_decile} of {n} homes in the riskiest tenth"; clicking one shows "Top 5 in {State}" with "‹ All states", each
home opening its page), then the "Read it:" line; then a 12-column grid: Riskiest facilities (8 columns; `RankBadge`,
facility name and CCN, place, chain, `Probability`; "Search all facilities" button), Average probability by tenth (4),
States table (6), Chains table (6), `<ExecutiveBrief />` (12).
State links go to `/facilities?state=XX&decile=1`; chain links to `/facilities?chain=ID`; facility links pass
`FromList` with the list they were in.
Done when: it matches the prototype's Portfolio overview, apart from the map until PR 5.

**4.2 Facilities (`/facilities`).**
Build: keep today's search, filters, URL parameters, sorting, paging (50), book paste, CSV and keys (`/`, `j`, `k`,
Enter), restyled to the prototype: one white panel with the filters row, "Paste a book of CCNs", the book line, the
chain line, the count line with "Download CSV", the table (Facility, Place, Chain, Tenth of the month with the decile
meter, Probability in the gradient, a star button), Previous / Next. With a book: `<BookBrief>` in a panel under it.
Done when: it matches the prototype and the existing Facilities tests pass.

**4.3 `useWatchlist` and the star buttons.**
Build: `src/lib/watchlist.ts` as under Shared names. A star button (outline, filled amber when watched,
`aria-pressed`, label "Add to your watchlist" / "Remove from your watchlist") and a wide watch button ("Add to
watchlist" / "On your watchlist") in `src/features/watchlist/`. A short toast "Added to your watchlist" / "Removed
from your watchlist". The rail's count reads `useWatchlist().ccns.length` (wire it in `Shell.tsx`).
Done when: starring anywhere updates the rail count and survives a reload.

**4.4 Your watchlist (`/watchlist`).**
Under the title: "Saved to your account; kept 45 days after your last visit."
Build: `PageHead` "Your watchlist" with the sentence, "Download CSV" and "Write a book brief for these". Empty: the empty panel with "Add this
month's 5 riskiest homes" (from `overview.riskiest`) and "Browse facilities". Otherwise: four KPIs (data table);
"Highest risk on your watchlist" (the riskiest row, its place and chain, its probability large, its tenth and
`chanceInWords`); "Where your watchlist sits" (counts by tenth 1 to 10, shaded, then "Chains on your watchlist" with
counts); "Watched facilities" table (Facility, Place, Chain, Tenth of the month, Risk, a star to remove). "Write a
book brief for these" shows `<BookBrief ccns={ccns.join(",")} autoStart />` under the table on the same page and
scrolls to it.
Done when: it matches the prototype's watchlist page.

**4.5 Facility page (`/facilities/:ccn`).**
Build: top line: "‹ {back label}" (from `FromList.back`: `/` gives "Portfolio overview", `/watchlist` "Your
watchlist", anything else "Facilities") and, when `FromList.list` has more than one, "‹ Previous {ccn}", "{i} of
{n}", "Next {ccn} ›". Header panel: name, CCN in mono, address, beds, chain link or "Independent"; the wide watch
button and "Print or save as PDF"; on the right the probability (large, gradient), the sentence ("Model probability
of a G to L citation in the next 12 months. {chanceInWords}, {x}× the base rate of {base}.") and the decile meter
with "{tenth}, percentile {n}". Below, two columns, **nothing sticky**: left "What moves the score" (raising bars in
coral, lowering in `lowers`, growing in from 0, each driver's chips and data flag), `<Citations>`, `<PenaltyTable>`;
right `CaseBrief`, `BriefPanel`, "About this score", the chain panel. Keep printing and the evidence marks working.
Done when: it matches the prototype's facility page in light and dark.

---

## PR 5: Map, citations and Model health (Anish)

**Branch** `feat/ui-map-citations`. **Can start after** PR 2 merges. **Files** `src/components/HoloMap.tsx` + test,
`public/us-states-10m.json`, `src/lib/states.ts`, `src/features/facility/Citations.tsx` + test,
`src/features/model/ModelPage.tsx`, `package.json` (only `topojson-client`).

**5.1 `HoloMap`.**
Build: a `<canvas>` that fills its box (it resizes with it, at the device pixel ratio up to 2), on a `night`
background. The 48 contiguous states and DC from us-atlas `states-10m.json` (ISC licence; save it in `public/`, fetch it once,
convert with `topojson-client`), drawn in perspective as dotted fills with thin outlines. For each state in `states`
that is on the map, a column of light at its centre (states off the map, such as AK, HI, PR and GU, get no column but
stay in the hidden list below and in the page's tables; callers drop rows whose `state` is null before passing them): height by `value`, coral when `value >= 0.5`, teal-cyan otherwise, a ring at its
foot, the columns growing up over 0.9 s when the data arrives, and the state's code above it.
Interaction: hover a column or a state for a tooltip (state name, then `label`); click picks it (`onPickState`) and
keeps it highlighted (`selected`); drag rotates (shift-drag or zoomed-in drag pans); wheel zooms (only with Ctrl or Cmd
held when `ctrlZoom`, otherwise a hint "Hold Ctrl and scroll to zoom" shows for 1.2 s); pinch zooms; double-click
zooms in; buttons +, −, the zoom percentage and reset, bottom right. `autoSway` rocks it gently.
It draws nothing while off screen or hidden. Under reduced motion: no sway, no growing, no pulsing rings.
Colours come from the tokens via `getComputedStyle` (rule 2). For screen readers: `role="img"` with a label naming the
five highest states and their values, and a visually hidden list of all states with their labels.
Look: prototype landing "Risk map" and the Overview "Risk overview" panel. **Ignore** the prototype's Illinois view
with one column per home: we have no home positions.
Done when: a test renders it with three states and calls `onPickState` from the hidden list's buttons; it runs
smoothly on a laptop.

**5.2 Citations chart.**
Build, inside `Citations`: an SVG 36 months wide ending at the score month, year ticks, two bands ("G to L" on top,
"Below G" under it). One dot per survey date (all of that date's citations): in the G to L band if its worst
severity is G or worse, otherwise below; radius `min(13, 5 + 2.2 × √count)`; colour by worst severity
(`sev-ij`, `sev-harm`, `sev-mid`, `sev-min`); the count inside when more than 1. Tooltip on hover or focus: date,
"{n} citations, worst {letter}", the first four F-tags then "and {n} more". The chart is one tab stop; arrows, Home and
End move between dots; Enter, Space or a click selects a date: the table jumps to the page holding that date's worst
citation, highlights that date's rows, and marks the worst citation (the existing evidence mark). The legend line from
the prototype under it. Then the severity grid (existing `SeverityGrid`, restyled).
Done when: it matches the prototype; keyboard and mouse both select a date.

**5.3 Citation table.**
Build: columns Survey date, F-tag (mono link to `/regulations?q=What does {F-tag} require?`), Category (without
"Deficiencies"), Severity (badge), Survey (Standard, Complaint, Standard and Complaint, Other), Corrected. 10 rows per
page; under it "Showing {a} to {b} of {n} citations" and the pager: "‹ Previous", page numbers (first, last, and the
current one with its neighbours, "…" between gaps), "Next ›". Every column sorts: click once for its default order
(newest or most severe first for Survey date, Corrected and Severity; A to Z for the others), again to reverse; ties
newest first; `aria-sort` on the header. "Only G to L citations" checkbox above it; changing it or the sort goes to
page 1. An evidence chip for a citation on another page moves the table to that page (and unticks "Only G to L" if it
hides it) before marking it.
Done when: a test covers paging, sorting both ways, the filter and a chip jumping pages.

**5.4 Model health (`/model`).**
Build: keep every section and number the page has today, restyled and laid out as the prototype: left 7 columns (How
well it ranks and calibrates, Calibration chart and table, Calibration by state); right 5 columns (`<ModelReport />`
first, Against simple rules, Data behind this month, Data flags, Sanity checks, Promotion gates with pass / skip /
fail pills).
Done when: it matches the prototype's Model health and the existing Gates tests pass.

---

## PR 6: Final checks (Anish)

**Branch** `feat/ui-final-checks`. **Can start after** PRs 3, 4 and 5 merge. **Files** any.

**6.1** Every page in light and dark: no text below 4.5:1 contrast (3:1 for large text and marks), nothing invisible,
no raw hex left in components.
**6.2** Reduced motion: turn it on in the OS and walk every page; nothing moves, nothing is stuck invisible.
**6.3** `a11y.test.tsx` and `pages.test.tsx` cover `/home`, `/watchlist`, `/agents`, `/method` and the sign-in screen.
**6.4** The whole app in `npm run dev:fixtures` side by side with the prototype at 1440px and at a phone width; fix
what differs, or list it in the PR if it's a known gap.
**6.5** Update `DESIGN.md` if anything changed during PRs 3 to 5 (ask Tanoj to review).
Done when: the four checks pass and the PR lists what was fixed.

## Known gaps

The prototype shows these, but the API doesn't support them yet. Each ships in the limited form below. Each could
become a backend ticket later.

| Prototype shows | Why it can't be real yet | Ships as | Task |
|---|---|---|---|
| Columns on the landing map, "Illinois holds 449 ..." | `/public/summary` has no per-state figures | An illustration: fixed, made-up columns tagged "Illustration", and a general headline | 3.2 |
| "65.2% of our top 5% were cited" | The summary has precision at 10%, not 5% | The 10% figure, captioned as such | 3.2 |
| Executive brief with an "AI interpretation" | No agent writes a whole-month brief | A white panel of figures, no AI part | 3.7 |
| Request access form | ~~No endpoint receives a request~~ Backed by `POST /api/v1/access-requests` (accounts PR) | The prototype's form | 3.4 |
| Signing-in checklist | We can't see those steps | Left out | 3.4 |
| Watchlist saved to your account | ~~No server storage~~ Backed by `GET`/`PUT /api/v1/watchlist` (accounts PR): kept 45 days after its last save, saved again on each day's visit | Saved to the account | 4.3, 4.4 |
| One column per home on the map (Illinois) | Rows have city and state, no coordinates | States only | 5.1 |
| A book brief for any list in fixture mode | The fixture server answers the demo book only | Works for any list on the real API; demo book only in fixtures | 3.6 |
| AI agents and Methodology pages from data | No API behind them | Text written into the app | 3.9 |
