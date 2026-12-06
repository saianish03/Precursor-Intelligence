---
name: Precursor Intelligence
description: Monthly nursing-home risk scores where every claim resolves to its CMS record.
colors:
  navy: "#14284b"
  navy-2: "#1f3a68"
  rail-text: "#d3dceb"
  on-navy: "#ffffff"
  brand: "#14284b"
  night: "#08142a"
  night-2: "#0d1f3d"
  ground: "#f7f7f5"
  paper: "#ffffff"
  ink: "#14181f"
  muted: "#59606b"
  rule: "#dcdcd8"
  rule-soft: "#ececea"
  link: "#0f766e"
  link-tint: "#e1f2ef"
  risk: "#c2361f"
  risk-tint: "#fde4dd"
  lowers: "#22a06b"
  attn: "#965700"
  attn-tint: "#fbefd6"
  mark: "#fff4c2"
  mark-edge: "#c99a00"
  sev-low: "#e9e9e6"
  survey: "#6b717b"
  sev-ij: "#e2412b"
  sev-harm: "#8e2a1e"
  sev-mid: "#c07a1e"
  sev-min: "#3b6ea5"
  accent-teal: "#14b8a6"
  accent-teal-2: "#0f766e"
  accent-coral: "#ff6b4a"
  accent-red: "#e2412b"
  accent-amber: "#f5a524"
  accent-rose: "#ff5d7a"
  accent-green: "#22a06b"
  on-accent: "#ffffff"
  ai-from: "#0b2152"
  ai-via: "#0e2d6a"
  ai-to: "#123b85"
  ai-ink: "#eaf3ff"
  ai-muted: "#a8c2e8"
  ai-chip: "#8fe4ff"
  ai-accent: "#5cd6ff"
typography:
  display:
    fontFamily: "Public Sans Variable, Public Sans, system-ui, sans-serif"
    fontSize: "2.125rem"
    fontWeight: 700
    lineHeight: 1
    fontFeature: "\"tnum\""
  page-title:
    fontFamily: "Public Sans Variable, Public Sans, system-ui, sans-serif"
    fontSize: "1.875rem"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "-0.01em"
  headline:
    fontFamily: "Public Sans Variable, Public Sans, system-ui, sans-serif"
    fontSize: "1.5rem"
    fontWeight: 700
    lineHeight: 1.2
  title:
    fontFamily: "Public Sans Variable, Public Sans, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 700
    lineHeight: 1.5
  body:
    fontFamily: "Public Sans Variable, Public Sans, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "\"tnum\""
  label:
    fontFamily: "Public Sans Variable, Public Sans, system-ui, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 600
    lineHeight: 1.45
  identifier:
    fontFamily: "Roboto Mono, ui-monospace, monospace"
    fontSize: "0.75rem"
    fontWeight: 400
    lineHeight: 1.45
  prose:
    fontFamily: "Merriweather, Georgia, serif"
    fontWeight: 400
rounded:
  sm: "3px"
  md: "4px"
  panel: "14px"
spacing:
  cell-y: "6px"
  cell-x: "8px"
  control-y: "6px"
  control-x: "12px"
  panel: "20px"
  rail: "248px"
  page-x-mobile: "16px"
  page-x: "28px"
  gap: "18px"
components:
  panel:
    backgroundColor: "{colors.paper}"
    rounded: "{rounded.panel}"
    padding: "20px"
  ai-panel:
    backgroundColor: "{colors.ai-via}"
    textColor: "{colors.ai-ink}"
    rounded: "{rounded.panel}"
    padding: "20px"
  ai-badge:
    textColor: "#062044"
    backgroundColor: "{colors.ai-chip}"
    typography: "{typography.identifier}"
    rounded: "{rounded.md}"
    padding: "4px 6px"
  button-primary:
    backgroundColor: "{colors.accent-teal-2}"
    textColor: "{colors.on-accent}"
    rounded: "{rounded.md}"
    padding: "6px 12px"
  button-line:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "6px 12px"
  ai-button:
    backgroundColor: "{colors.ai-accent}"
    textColor: "#04173a"
    rounded: "{rounded.md}"
    padding: "6px 12px"
  input-field:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.md}"
    padding: "6px 10px"
  evidence-chip:
    backgroundColor: "{colors.link-tint}"
    textColor: "{colors.link}"
    typography: "{typography.identifier}"
    rounded: "{rounded.sm}"
    padding: "1px 6px"
  evidence-chip-marked:
    backgroundColor: "{colors.mark}"
    textColor: "{colors.ink}"
  severity-harm:
    backgroundColor: "{colors.risk}"
    textColor: "{colors.on-accent}"
    rounded: "{rounded.sm}"
    padding: "0 4px"
  severity-no-harm:
    backgroundColor: "{colors.sev-low}"
    textColor: "{colors.ink}"
    rounded: "{rounded.sm}"
    padding: "0 4px"
  flag-attention:
    backgroundColor: "{colors.attn-tint}"
    textColor: "{colors.attn}"
    typography: "{typography.label}"
    rounded: "{rounded.sm}"
    padding: "2px 8px"
  nav-item:
    textColor: "{colors.rail-text}"
    padding: "9px 20px"
  nav-item-active:
    backgroundColor: "{colors.navy-2}"
    textColor: "{colors.on-navy}"
---

# Design System: Precursor Intelligence

## Overview

**Creative North Star: "The evidence desk, lit up."**

The signed-in app is a bright white desk: white panels on a warm off-white ground, crisp colour in thin lines, pills,
badges and the numbers that matter, and gentle motion when a page opens. What an agent wrote sits apart in an
electric-blue panel, so the reader always knows which words are the AI's and which are the records'. The signed-out
pages (landing and sign-in) are navy from top to bottom. A switch in the top bar turns the app navy.
The landing has its own switch: a visitor who picks light gets the landing on the app's ground and paper, in navy
type with the app's text-safe accents, and the risk map's band stays navy; the choice is saved and the app follows
it. With nothing saved the landing is navy (`.landing-light` and `.landing-dark`, `styles/index.css`).

The approved look is the prototype at `docs/ui-redesign/prototype.html`; `docs/ui-redesign/TASKS.md` says who builds
which part. Where this file and the prototype differ, this file is the rule and the prototype the picture.

**What has not changed:** every number sits next to the record it came from, and those records can be opened (the
citation rail). Probabilities are model estimates and every score shows its month and model version. Colour is never
the only signal.

**Key characteristics:**
- A 248px navy rail with grouped navigation (Risk, Trust), a sticky white top bar with a flowing teal, coral and amber
  line along its foot, and white panels with 14px corners.
- Colour without glow. No coloured shadows, blurred blobs or colour washes behind content: the user called that
  "screenbleed". Colour lives in a 3px line on a KPI card, a rank badge, a risk meter, a gradient probability, a pill.
- The AI panel: a blue gradient with a faint grid, an "AI" badge and a pulsing dot. The one place with a lit look.
- Tabular figures everywhere, and Roboto Mono for anything the reader may copy: CCNs, F-tags, evidence and run IDs.
- Fixed scales: a 10-step decile meter, 0-to-100% probability bars, a 36-month citation axis.

## Colors

All colours are tokens in `frontend/src/styles/index.css`, used as Tailwind classes (`bg-paper`, `text-risk`,
`border-rule`, `bg-accent-teal`, `text-on-navy`). A component never writes a raw colour; that is what lets dark mode
work without per-component changes. The front matter above lists the light values.

### Surfaces and text
- **Ground** (ground): the page behind the panels. **Paper** (paper): panels, cards, inputs, tables.
- **Ink** (ink): text and headings. **Muted** (muted): notes, captions, table heads, second lines.
- **Rule** (rule): control and panel borders. **Soft rule** (rule-soft): row lines, bar tracks, skeletons.

### Navy
- **Navy** (navy) and **Navy, raised** (navy-2): the rail and its active item. **Rail text** (rail-text): its labels.
- **On navy** (on-navy): any text or icon on navy, brand or night. It stays white in both themes; never use paper for
  this, since paper turns dark in dark mode.
- **Brand**, **Night**, **Night 2** (brand, night, night-2): the signed-out pages and the Overview's map panel. They
  are navy in both themes.

### Meaning
- **Link teal** (link) on **Link tint** (link-tint): links, text buttons, the focus ring, evidence chips.
- **Risk** (risk) on **Risk tint** (risk-tint): risk figures as text and G to L severity badges.
- **Lowers** (lowers): bars for the features that lower a score, so raising and lowering differ in hue and in list.
- **Attention** (attn) on **Attention tint** (attn-tint): data flags and warnings ("Gold data not verified").
- **Mark** (mark) with **Mark edge** (mark-edge): a record the reader has marked, the marked chip, text selection.
- **Severity marks** (sev-ij, sev-harm, sev-mid, sev-min): the citation chart's dots and keys, J to L, G to I, D to F,
  A to C. J to L also carries a second ring, so the two reds in the G to L band never rest on colour alone; in dark mode
  sev-harm is `#bd3f35`, 16 apart from sev-ij (Delta E, normal vision). **No-harm grey** (sev-low) and **Survey grey**
  (survey) for the quiet ones.

### Accents
Teal, coral, red, amber, rose and green (accent-*) are for lines, bars, pills, badges and large numbers: the KPI
cards' top lines, rank badges 1 to 3, the risk meter, the probability gradient (orange to red), the top bar's line,
primary buttons. They are too light for small text: small text uses link, risk or attn. Text on a filled accent or on
risk uses **On accent** (on-accent): white, and near-black in dark mode, where the fills get lighter.

### The AI blue
ai-from, ai-via and ai-to make the AI panel's gradient; ai-ink, ai-muted, ai-chip and ai-accent its text, notes,
chips and dot; ai-edge and ai-line its border and inner lines. The blue is the same in both themes.

### Named rules
**The No Screenbleed Rule.** No glow, coloured shadow, blurred blob or colour wash behind content. The only shadows
are the panel's and the overlay's. The AI panel's light patches are inside its own border.

**The Blue Means AI Rule.** The blue panel holds only what an agent wrote. A summary the code builds from records
(Case in brief, the Executive brief) is a white panel, however important.

**The Teal Can Be Followed Rule.** Teal text is a link, a chip or a text button. Static text is never teal.

**The Decile Ramp Rule.** The decile colour mixes risk into paper, 100% for the riskiest tenth down to 10%. The same
ramp on every screen.

**The Same-Size Loading Rule.** A loading state has the loaded state's words and boxes, with a placeholder (`Gap`,
`components/ui.tsx`) the size of the number that will go there: the freshness line, the Overview's subtitle and KPI
cards, the landing's figures. Nothing moves when the data arrives.

## Dark mode

`<html data-theme="dark">` switches every token to navy: ground `#0a1424`, paper `#111e33`, ink `#e7ecf3`, muted
`#a3afc0`, and the rail keeps the brand navy `#14284b`, as in light mode. Teal, risk, lowers and attention move a step lighter so they still
read; the accents stay. The AI panel, brand and night do not change. The choice is saved in the browser under
`precursor-theme` (`frontend/src/lib/theme.ts`), and an inline script in `index.html` applies it before the page
draws. Dark mode is screen only: a page printed from it prints light. Tailwind's `dark:` prefix exists for the rare
case a token can't cover.

In dark mode navy is close to the page and the panels (`#14284b` on paper `#111e33`). So nothing that must be seen
against the page uses navy: a bar, a dot or a selected pager button uses ink, and a floating box (a toast, a chart
tooltip) uses night with a faint on-navy ring, as the ring is what sets it apart from a navy page.

Dark mode was neutral charcoal until 2026-12-06, after an all-blue "Midnight" theme had been tried and rejected so
blue would stay the AI's colour. It is navy now (the product owner's call before the demo). The AI panel stays apart
by its own brighter blue gradient and glowing edge, not by the page being grey.

## Typography

**Interface:** Public Sans Variable, with tabular figures, for everything.
**Identifiers:** Roboto Mono, for CCNs, F-tags, evidence IDs and run IDs.
**AI prose:** Merriweather, only for an agent's answer (its summary and sections) and quoted regulation text.

### Hierarchy
- **Page title** (700, 1.875rem): one per page, in the page head.
- **Display** (700, 2.125rem): the facility's probability, in the orange-to-red gradient.
- **Headline** (700, 1.5rem): the facility name on its page; KPI figures use the page-title size.
- **Title** (700, 0.875rem): panel titles. **Body** (400, 0.875rem). **Label** (600, 0.8125rem): table heads, form
  labels, pills; most tables are set at this size.
- **Identifier** (Roboto Mono, 0.75rem in chips and ID columns, 0.92em inline).

**The Tabular Figures Rule.** `font-variant-numeric: tabular-nums` is set on the body and never turned off.

**The One Notation Rule.** An identifier is always mono, and evidence IDs wrap only after their colons.

The signed-out pages use larger display sizes for their headlines (up to about 4rem); they are the one place that does.

## Layout

From 768px the shell is a 248px sticky rail and the content column; below it the rail becomes a top bar with a menu
button. The top bar holds the freshness line, the search box, the "Recorded data" pill in fixture mode, the theme
switch, the user's initials and Sign out. Pages use a 12-column grid with 18px gaps: 8/4 and 6/6 on Overview, 7/5 on
Model health. The facility page is a header panel, then two columns from 1280px (evidence on the left, the briefs and
"About this score" on the right) and one column below that, so the citation table keeps its width; nothing is sticky.
Panels have 20px padding; table cells 6px by 8px. A table fits the box it is given, not the window: the citation table's
Corrected and the penalty table's Record columns show when the table itself is 40rem wide or more, and on a phone the
AI agents table puts its last two columns under each agent. Nothing scrolls sideways from 390px up.

## Elevation and depth

Panels rest on `shadow-panel`, a soft grey shadow (darker in dark mode). On hover a panel's border turns into a
teal, coral and amber gradient. The overlay shadow is kept for what floats above the page: the mark bar, a chip's
preview, a tooltip. Nothing else casts a shadow.

## Motion

Motion says "this just arrived" or "this is live", never decoration for its own sake.

- **Rise** (`animate-rise`, 0.5s): panels and KPI cards rise in when a page opens, 60ms apart.
- **Count-up** (1s): KPI figures and the landing's figures count up once when shown.
- **Grow** (0.9s): driver bars and the map's columns grow from 0.
- **The map:** a gentle sway (`autoSway`) and a pulsing ring at each column's foot; it draws nothing off screen.
- **Flow** (`animate-flow`, 8s loop): the top bar's colour line.
- **AI scan** (3.6s loop) and **AI pulse** (2s loop): the light along the AI panel's top edge and the dot by its source.
- **Theme switch**: the sun and moon rotate as they swap (0.45s).

**The Reduced Motion Rule.** Under `prefers-reduced-motion: reduce` nothing moves: every animation shows its final
state at once, and the loops stop (the skeleton pulse among them). The base layer of `index.css` enforces it; the
map, the count-ups and the landing's scan check it in code, and a dragged map stays where it was left.

## Shapes

Panels and cards: 14px corners. Controls, buttons and the mark bar: 4px. Chips, badges, flags and skeletons: 3px.
Rank badges and the theme switch are circles; the citation chart's dots are circles. Bars and decile cells are
square-ended. Lines are 1px; outlines are 2px, for focus (teal) and for a marked record (mark edge).

## Components

### Panel
White, 14px corners, soft rule border, the panel shadow, 20px padding. The header has the bold title, an optional
muted line under it, and the panel's actions on the right.

### KPI card
A panel with a 3px gradient line along its top (teal, coral, amber or rose, in that order across the row), a 600-weight
label, a large figure that counts up (risk figures in risk), and a muted line under it. It lifts 3px on hover.

### The AI panel (signature)
`frontend/src/components/AiPanel.tsx`. A `<section>` named by its title, on the blue gradient with a faint 22px grid
fading toward the bottom and a light sweeping its top edge. Before the title, an "AI" badge (mono, dark on light
blue); under it the source line ("AI, from this page's records") with a pulsing dot; the panel's actions on the right.
The one filled button inside it is `.ai-button`, light blue with dark text ("Write the brief"). Inside the panel the
usual tokens are re-set for the blue, so chips, links, rules, marks and muted text read correctly with no extra
classes. While an agent writes, the panel shows what is being written, the seconds so far (not announced) and five
shimmering skeleton lines. The answer is the summary and sections in Merriweather, each section's records as chips
(the first three, then "n more"; four show whole), and a footer with the caveat, the question, the data month and the
model version. A fallback answer carries an amber "Written by the fixed template" flag. The daily cap is an amber
notice with when it lifts and no retry. On paper the panel prints as plain dark text on white.

Five panels use it: the Investigation brief (facility page), the Book brief (Facilities and Your watchlist), the
Regulations answer, the Model report (Model health). The Executive brief on Overview is not one of them until an
agent writes it.

### Buttons
- **Primary:** teal fill (accent-teal-2) with on-accent text (white, near-black in dark mode), 4px. One per form at
  most.
- **Line:** paper fill, rule border, 600-weight label. Hover tints the border teal.
- **Text button:** teal 600-weight text that underlines on hover (Sign out, Clear, "n more").
- **Focus:** a 2px teal outline, offset 2px, on every interactive element (light blue inside the AI panel).

### Pills, badges and meters
- **Pills:** small rounded labels for states: risk, watch (amber), low (green), attention. Model health's promotion
  gates are pills with an icon: passed (low), failed (risk), skipped (neutral).
- **Rank badge:** a circle with the rank; 1 and 2 coral-to-red and 3 amber, all with `night` text (white on coral is only 2.82:1), others grey.
- **Risk meter:** a thin track under a probability with a fill to the probability on a 0-to-100% scale.
- **Probability:** the percentage in an `attn`-to-`risk` gradient (both 5:1 or more on paper), then the risk meter.
- **Severity badge:** a bold letter on a 3px tile: risk with on-accent type for G to L, the chart's amber (sev-mid) with
  night type for D to F, no-harm grey with ink for A to C.
  Its title states the class, so colour is never the only signal.
- **Data flag:** 600-weight attention type on the attention tint, linking to the evidence behind it.

### Chips
- **Evidence chip:** mono 0.75rem in link teal on the link tint, 3px, 1px by 6px; underlines on hover. Activating it
  marks the record: the chip turns mark yellow with a gold outline, and the record scrolls into view. In a table row it
  shows the short ID, without the kind and CCN (`2026-08-20:F0600`); a full ID gets its own column when there's room.

### Inputs
Paper fill, rule border, 4px, 6px by 10px, body type, labels above in 600 weight. The global focus ring.

### Navigation
- **Rail:** the logo (mark, name, "Nursing-home risk, monthly"), then "Home page", the **Risk** group (Portfolio
  overview, Facilities, Regulations, Your watchlist with its count) and the **Trust** group (Model health, AI agents,
  Methodology), each with an icon; the active item on navy-2. At its foot, the production model, the scored date and
  the data flags.
- **Top bar:** white at 82% with a blur, the flowing line along its foot.

### The Citation Rail
Any record on a page (a score, a driver, a citation, a penalty, a chain) carries its evidence ID as a chip wherever it
appears. Activating a chip or a chart mark highlights that record in mark yellow with a 2px gold outline (drawn inset),
brings it into view (turning a table's page, and unticking a filter that hides it), focuses it, and
opens the mark bar ("Marked `id`" with Clear), a live region. The mark holds until Escape or Clear, which return focus
to what made it. Hovering or focusing a chip previews its record in one line beside it. A marked record is kept in the
URL (`#mark=<id>`).

### Case in Brief
The facility's case in up to four sentences counted in code from the page's records (the top raising drivers, the
36-month citation history, the fines and payment denials, the chain), every clause ending in its chips. A white panel,
"from this month's records, no AI", in Public Sans: it is the record, not the AI's reading of it.

### On Paper
Printing draws every citation and every record a driver counts, hides the rail, the top bar, the mark bar and the
controls, keeps the colour that carries meaning, prints chips as plain mono IDs, keeps a row or a driver whole on one
page, and writes the facility, CCN, data month, model version and caveat in every page's bottom margin. It always
prints light.

### Fixed-Scale Marks
- **Decile meter:** ten small cells, the facility's tenth filled from the decile ramp, risk growing to the right, with
  its text label.
- **Bar:** a track in soft rule with a fill on a fixed scale and the value as text; a reference rate is a dashed line.
- **Citation chart:** 36 months ending at the score month, a "G to L" band over a "Below G" band, one dot per survey
  date sized by its citation count and coloured by its worst severity. The count is white with a night halo, drawn
  above every dot; a count that would overlap another is left out, the largest kept. One tab stop; arrows, Home and
  End move along it; selecting a date marks its worst citation and takes the table, 10 rows a page, to it.
- **Risk map** (`components/HoloMap.tsx`): the contiguous states on a tilted plane in night, a column of light per
  state (coral at 0.5 and over, teal under). It always fits its box (its scale is at most 0.6 of the box's height); a
  state code that would overlap one already drawn is left out; a hidden list of every state, one button each, shows a
  button when it has keyboard focus. With `ctrlZoom` the wheel zooms only with Ctrl or Cmd held. A vertical swipe over
  it scrolls the page on a phone.

### The signed-out pages
Navy from top to bottom (brand and night): an opening logo animation, a sticky nav, the hero with the street of homes,
the month's figures, the risk map, how it works, what we predict, inside the app, and the close, "Discover.
Prioritize. Understand. Investigate. Verify. Decide.", with Request access. An auto-tour moves through the parts and
pauses when the reader scrolls. They show the month's totals only: no facility, chain or CCN.

## Brand

The logo is a register mark beside or above the name: a vertical rule and four horizontal lines, the second split by a
short line, like a page with one entry flagged. "Precursor" is bold and "Intelligence" regular, in Public Sans.

- **Mark geometry:** a 45 by 26 unit grid: the rule 3 by 26, the lines 38 by 2 at 7-unit pitch, the second split 13,
  gap 3, then 22. It is drawn at 26px, so each unit is a whole pixel. At 16 to 48px (the favicon) it switches to a
  32-unit grid with heavier lines: rule 4 by 28, lines 20 by 4 at 8-unit pitch, the second split 8, gap 2, then 10.
- **In the UI:** on-navy with the short line in coral, the oxblood's on-navy form (`frontend/src/app/Wordmark.tsx`), as on the signed-out pages: stacked in the rail and the status screens,
  side by side in the phone's top bar. The mark is decorative (`aria-hidden`); the name is the text.
- **The opening animation** draws the mark line by line in white with the short line in coral, then the name.
- **Outside the UI:** the favicon and app icons keep the short line in oxblood, as the brand sheet draws it.

## Do's and Don'ts

### Do
- **Do** show the data month, model version and caveat next to every score.
- **Do** attach an evidence chip or a record anchor to every claim, so the citation rail can resolve it.
- **Do** use token classes only, so dark mode follows by itself.
- **Do** put an agent's words in the AI panel and nothing else there.
- **Do** keep the decile meter, the 0-to-100% bars and the 36-month axis fixed, so any two facilities compare at a
  glance.
- **Do** pair every colour signal with text: severity letters, decile labels, bar values as text, flag wording.
- **Do** stop every animation under reduced motion.
- **Do** give a loading state the loaded state's size (the Same-Size Loading Rule).
- **Do** write a difference between two rates in points ("−14.5 pts"), not percent.

### Don't
- **Don't** add glows, coloured shadows or colour washes behind content.
- **Don't** use teal for text that can't be followed, or small text in an accent colour.
- **Don't** put text the code wrote from records in the blue panel.
- **Don't** show a facility, chain or CCN on the signed-out pages.
- **Don't** let a mark clear on blur or hover-out. It holds until the reader dismisses it.
