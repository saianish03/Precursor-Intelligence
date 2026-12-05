# UI redesign: tasks and PRs

We rebuild the app in `frontend/` to match the approved prototype, [`prototype.html`](prototype.html) in this folder
(open it in a browser; "Sign in" there is simulated). Three people, six PRs, and no two PRs open at the same time edit
the same file.

**Owners:** Tanoj (brand, landing, AI panels), Nishanth (app shell and screens), Anish (map, charts, final checks).
Riya (Agents 1 and 4) and Aakash (Agent 2) review the screens that show their agent's output.

## Progress

Update this table in each PR you open: set its status and add its link.

| PR | Owner | Scope | Waits for | Status | Link |
|---|---|---|---|---|---|
| 1 | Tanoj | Foundation: colours, dark theme, AI panel | nothing | Not started | |
| 2 | Nishanth | Foundation: shell, routes, shared pieces, stubs | PR 1 merged | Not started | |
| 3 | Tanoj | Landing and sign-in, the five AI sections, Regulations, AI agents, Methodology | PRs 1 and 2 | Not started | |
| 4 | Nishanth | Overview, Facilities, Your watchlist, facility page | PRs 1 and 2 | Not started | |
| 5 | Anish | Holographic map, citations chart and table, Model health | PRs 1 and 2 | Not started | |
| 6 | Anish | Final checks across the whole app | PRs 3, 4 and 5 | Not started | |

PRs 1 and 2 are small and go first; Nishanth can build PR 2 at the same time as PR 1 using the token names below.
PRs 3, 4 and 5 then run in parallel. PR 6 runs last, when nothing else is open, so it may touch any file.

## Rules

- **Branches:** each PR is its own branch off `dev` and merges into `dev`.
- **Checks before asking for review:** in `frontend/`, `npm run lint`, `npm run typecheck`, `npm test` and
  `npm run build` all pass, and `npm run dev:fixtures` looks like the prototype page you changed.
- **Only your files.** The table under each person lists them. Need a change in someone else's file? Ask its owner.
- **Stubs:** PRs 1 and 2 create placeholder files that another person fills later, so nobody waits. Keep a stub's
  export name and props; fill in the inside.
- **Shared test files** (`features/pages.test.tsx`, `features/a11y.test.tsx`): in PRs 3 to 5 edit only the cases for
  your own pages. Expect at most a small rebase.
- **Nobody else edits `styles/index.css`.** Use the tokens through Tailwind classes; ask Tanoj for a new token.
- **README rules stay:** probabilities are model estimates, every score shows its month and model, colour is never
  the only signal, and nothing is made up: a gap ships in the limited form listed under Known gaps.

## Contracts

Agree on these now; they let PRs 2 to 5 be written in parallel.

**Theme.** The switch (PR 2) sets `data-theme="light"` or `"dark"` on `<html>` and saves it in `localStorage` under
`precursor-theme` (default light). The tokens (PR 1) define both themes and a Tailwind variant:
`@custom-variant dark (&:where([data-theme=dark], [data-theme=dark] *));`. Use token classes, never raw hex, and
dark mode follows by itself.

**Token names.** Existing names stay (`navy`, `ground`, `paper`, `ink`, `muted`, `rule`, `rule-soft`, `link`, `risk`,
`attn`, `mark`, `sev-low`, …); PR 1 changes their values to the prototype's and adds:

| Token | Light (prototype) | Use |
|---|---|---|
| `accent-teal`, `accent-teal-2` | `#14b8a6`, `#0f766e` | primary buttons, links, KPI 1 |
| `accent-coral`, `accent-red` | `#ff6b4a`, `#e2412b` | risk numbers, rank 1 to 2, raising bars |
| `accent-amber` | `#f5a524` | rank 3, KPI 3, the "watch" pill |
| `accent-green` | `#22a06b` | lowering bars, the "low" pill |
| `ai-from`, `ai-to` | `#0b2152`, `#123b85` | the AI panel's blue gradient |
| `ai-ink`, `ai-muted`, `ai-edge`, `ai-chip` | `#eaf3ff`, `#a8c2e8`, `#6eb9ff` at 42%, `#8fe4ff` | text, lines and chips on the AI panel |

Dark theme: neutral charcoal (`ground #0f1113`, `paper #171a1e`, `ink #e8eaed`, `muted #a0a6ae`), same accents, and the
AI panel stays blue. No glows or colour washes behind content: colour lives in crisp lines, pills and numbers.

**`components/AiPanel.tsx`** (PR 1, Tanoj):
`AiPanel({ title, source, actions?, children, className? })` draws the blue panel with the "AI" badge; `source` is
the line under the title, such as "AI, from this page's records".

**`components/HoloMap.tsx`** (stub in PR 2, built in PR 5):
`HoloMap({ states, onPickState?, autoSway?, ctrlZoom?, className? })`, where `states` is
`{ state: string; value: number; label?: string }[]` (`value` 0 to 1 tints the state). `ctrlZoom` makes the wheel
zoom only with Ctrl or Cmd held, so the landing page still scrolls. The stub draws a placeholder box of the same size.

**`features/facility/Citations.tsx`**: PR 2 adds `Citations({ citations, scoreMonth })`, which composes the existing
`CitationStrip`, `SeverityGrid` and `CitationTable`; the facility page renders `<Citations>` and `<PenaltyTable>`. PR 5
rewrites the inside and keeps both signatures.

**`lib/watchlist.ts`** (PR 4, Nishanth): `useWatchlist()` returns `{ ccns, has, toggle, clear }`, stored in
`localStorage` under `precursor-watchlist`.

**Stub pages** (PR 2 creates, owner fills): `features/overview/ExecutiveBrief.tsx` (Tanoj),
`features/landing/HomePage.tsx` for the signed-in "Home page" link (Tanoj), `features/agents/AgentsPage.tsx` (Tanoj),
`features/method/MethodPage.tsx` (Tanoj), `features/watchlist/WatchlistPage.tsx` (Nishanth).

## Tanoj

Files: `styles/index.css`, `DESIGN.md` (repo root), `components/AiPanel.tsx`, `components/agent.tsx`,
`components/evidence.tsx`, `app/auth.tsx`, `app/Wordmark.tsx`, `features/landing/`, `features/overview/ExecutiveBrief.tsx`,
`features/facility/BriefPanel.tsx`, `features/facilities/BookBrief.tsx`, `features/model/ModelReport.tsx`,
`features/regulations/`, `features/agents/`, `features/method/`.

**PR 1: Foundation**
- [ ] Tokens for light and dark, the `dark` variant, the accent and AI tokens above
- [ ] White app with crisp colour, no glows or colour washes behind content
- [ ] `AiPanel`: blue gradient, faint grid, "AI" badge, pulsing dot by the source line, a light sweeping the top edge (off under reduced motion)
- [ ] `DESIGN.md` rewritten for the new look (keep "every claim ends in a citation")

**PR 3: Landing, sign-in and AI**
- [ ] Opening logo animation (logo draws in full, then the wordmark), click to skip
- [ ] Landing: navy throughout, hero, the street of homes, key figures from `/public/summary`, auto-tour with pause and dots, full-page snapping
- [ ] Landing sections: Risk map (`HoloMap`, Ctrl to zoom), How it works, What we predict, Inside the app
- [ ] Closing section "Discover. Prioritize. Understand. Investigate. Verify. Decide." with Request access, then the footer
- [ ] Sign-in screen in the landing's navy; Google's button stays where `auth.tsx` renders it
- [ ] `HomePage`: the landing for a signed-in user, buttons say "Open dashboard"
- [ ] The five AI sections in `AiPanel`: Executive brief, Investigation brief, Book brief, Regulations answer, Model report; the "agent is writing" state
- [ ] Regulations page restyle
- [ ] AI agents page and Methodology page

## Nishanth

Files: `app/Shell.tsx`, `app/routes.tsx`, `components/ui.tsx`, `components/states.tsx`, `lib/format.ts`,
`lib/watchlist.ts`, `features/overview/OverviewPage.tsx`, `features/facilities/FacilitiesPage.tsx`,
`features/facilities/FacilityTable.tsx`, `features/watchlist/`, `features/facility/FacilityPage.tsx`,
`features/facility/CaseBrief.tsx`, `features/facility/caseSentences.ts`, `features/facility/driverRecords.ts`.

**PR 2: Foundation**
- [ ] Rail: navy, groups Risk (Portfolio overview, Facilities, Regulations, Your watchlist with its count) and Trust (Model health, AI agents, Methodology), plus Home page
- [ ] Top bar: freshness line, search, "Recorded data" pill in fixture mode, light/dark switch, initials, sign out
- [ ] Routes: `/watchlist`, `/agents`, `/method`, `/home`, and every stub file listed under Contracts
- [ ] `HoloMap` stub and the `Citations` wrapper (Contracts)
- [ ] Shared pieces in `ui.tsx`: panel (white, rounded, colour edge on hover), KPI card (colour line on top, coloured number), pills, rank badge, small risk meter, buttons, panels rising in on page open (off under reduced motion)

**PR 4: Screens**
- [ ] Overview: four KPI cards, risk overview panel (`HoloMap` with the highest-risk states beside it), riskiest 10 with rank badges and risk meters and "Search all facilities", average by tenth, states table, chains table, `ExecutiveBrief`
- [ ] Facilities: search and filters, table with gradient probabilities and star buttons, paste a book, CSV, `BookBrief`
- [ ] Your watchlist: `lib/watchlist.ts`, the page, "Write a book brief for these" rendering `BookBrief` on the same page
- [ ] Facility page: header with the score and watch button; left What moves the score (gradient bars that grow in), `Citations`, `PenaltyTable`; right Case in brief, `BriefPanel`, About this score, Chain panel; nothing sticky; previous and next

## Anish

Files: `components/HoloMap.tsx` and its state-shapes file, `features/facility/Citations.tsx`,
`features/model/ModelPage.tsx`; in PR 6 any file.

**PR 5: Map, citations and Model health**
- [ ] `HoloMap`: canvas, perspective, real state boundaries (us-atlas `states-10m.json`, ISC licence, simplified to the 48 states and DC, shipped as a static file), tint by `value`, click a state, wheel and pinch zoom, double-click, +/−/reset, gentle sway, pause when off screen, reduced motion
- [ ] Citations chart: G to L and Below G bands, a dot per survey date sized by count and coloured by worst severity, tooltip, click or arrow keys select the date and jump the table to it
- [ ] Citation table: 10 per page, page numbers, Previous and Next, sortable columns (ascending and descending), "Only G to L" filter that resets to page 1
- [ ] Model health restyle, `ModelReport` placed in it

**PR 6: Final checks**
- [ ] Every page in light and dark; no unreadable colour
- [ ] Reduced motion on every animation
- [ ] `a11y.test.tsx` and `pages.test.tsx` cover the new pages
- [ ] Whole app on `npm run dev:fixtures` side by side with the prototype; fix what differs

## Known gaps

The prototype shows these; the API does not back them yet, so each ships in the limited form below.

| Prototype shows | Gap | Ships as | Owner |
|---|---|---|---|
| Coloured states on the landing map | `/public/summary` has no per-state figures | Untinted states; tint once the API adds a `states` list | Anish |
| Executive brief on Overview | No agent writes a whole-month brief | Built from `/overview` numbers, marked "from the data", no AI part | Tanoj |
| Request access | No endpoint receives the request | A contact address | Tanoj |
| Your watchlist | No server storage | Saved in the browser only | Nishanth |
| Homes on the map | Rows have city and state, no coordinates | States only | Anish |
| Book brief for any list | The fixture server answers the demo book only | Real API in production; demo book in fixtures | Tanoj |
| AI agents and Methodology pages | No API behind them | Text written into the app | Tanoj |
