import { ArrowRight, Building2, Check, Clock, Database, Globe, Moon, Scale, Sun, type LucideIcon } from "lucide-react"
import { useEffect, useRef, useState, type CSSProperties, type MouseEvent, type ReactNode } from "react"
import type { Schemas } from "@/api/client"
import { usePublicSummary } from "@/api/queries"
import { LogoMark } from "@/app/Wordmark"
import { HoloMap, type StateValue } from "@/components/HoloMap"
import { CountUp, Gap } from "@/components/ui"
import { cn, fmtInt, fmtMonth } from "@/lib/format"
import { setTheme } from "@/lib/theme"
import { Intro } from "./Intro"
import { prefersReducedMotion, useSeen } from "./motion"
import { Street } from "./Street"
import { Tour } from "./Tour"

type Summary = Schemas["PublicSummary"]

/** The landing's sign-in buttons, and how they read for a reader already signed in. */
const SIGNED_OUT = {
  nav: "Sign in",
  navShort: "Sign in",
  hero: "Sign in with Google",
  map: "Sign in to explore it",
  mapLine: "Sign in to see each state's share of the riskiest homes.",
  close: "Request access",
}
const DASHBOARD = {
  nav: "Open dashboard",
  // the header's button on a phone, where "Open dashboard" doesn't fit beside the logo
  navShort: "Dashboard",
  hero: "Open dashboard",
  map: "Open dashboard",
  mapLine: "Open the dashboard to see each state's share of the riskiest homes.",
  close: "Open dashboard",
}

const wrap = "mx-auto w-full max-w-[1200px] px-5"
/** One part of the page: it fills the screen, and the page snaps to it (styles/index.css, .landing-part). */
const part = "landing-part scroll-mt-16 min-[1100px]:min-h-[calc(100dvh-4rem)]"
const kicker = "font-mono text-xs font-medium tracking-[0.13em] text-accent-teal uppercase"
const h2 = "mt-2.5 max-w-[820px] text-[clamp(1.625rem,3vw,2.625rem)] leading-[1.1] font-bold tracking-[-0.025em] text-on-navy"
const sub = "mt-3.5 max-w-[640px] text-[1.03125rem] leading-relaxed text-on-navy/70"

/** "Nov 2026". */
const shortMonth = (iso: string) =>
  new Date(`${iso.slice(0, 7)}-01T00:00:00Z`).toLocaleDateString("en-US", {
    timeZone: "UTC",
    month: "short",
    year: "numeric",
  })

/** The landing's own look, kept apart from the app's theme: the app's switch never turns the landing light. */
const LOOK_KEY = "precursor-landing"

function savedLight() {
  try {
    return localStorage.getItem(LOOK_KEY) === "light"
  } catch {
    return false // storage blocked: navy
  }
}

function saveLight(light: boolean) {
  try {
    if (light) localStorage.setItem(LOOK_KEY, "light")
    else localStorage.removeItem(LOOK_KEY)
  } catch {
    // storage blocked: the look holds until the page closes
  }
}

/**
 * The signed-out landing, navy unless the visitor chose light on it (the app then opens light too): the opening animation, then the parts in order (the hero and its four
 * figures, the risk map, how it works, what we predict, inside the app, the close), with an auto-tour. Every figure is
 * from the open public summary, totals only: no facility, chain or CCN. Without the summary the page still pitches
 * and signs in. `onSignIn` is every "Sign in" and "Request access"; `intro` plays the opening (left out under reduced
 * motion). `signedIn` is the same page for a reader already signed in (`/home`): each of those buttons reads "Open
 * dashboard".
 */
export function Landing({
  onSignIn,
  intro = false,
  signedIn = false,
}: {
  onSignIn: () => void
  intro?: boolean
  signedIn?: boolean
}) {
  const cta = signedIn ? DASHBOARD : SIGNED_OUT
  const summary = usePublicSummary()
  const s = summary.data
  const [reduced] = useState(prefersReducedMotion)
  // the tour drives the part-by-part snapping, which only a wide, tall screen has (index.css .landing-part, the same
  // condition): elsewhere its bar would sit over the content and it would scroll a phone's page by itself
  const [tour] = useState(() => !reduced && (window.matchMedia?.("(min-width: 1100px) and (min-height: 800px)").matches ?? false))
  const [opening, setOpening] = useState(() => intro && !reduced)
  const [light, setLight] = useState(savedLight)
  const month = s ? fmtMonth(s.data_as_of.score_month) : null

  // the whole page is navy, overscroll included, and snaps part by part while the landing is shown
  useEffect(() => {
    document.documentElement.classList.add("landing-on")
    return () => document.documentElement.classList.remove("landing-on")
  }, [])
  useEffect(() => {
    document.documentElement.classList.toggle("landing-light-page", light)
    return () => document.documentElement.classList.remove("landing-light-page")
  }, [light])
  // light carries into the app; navy is the landing's own look and leaves the app's theme as it was
  const switchLook = () => {
    saveLight(!light)
    if (!light) setTheme("light")
    setLight(!light)
  }

  const jump = (id: string) => (e: MouseEvent) => {
    e.preventDefault()
    document.getElementById(id)?.scrollIntoView({ behavior: reduced ? "auto" : "smooth" })
  }

  return (
    <div className={cn("min-h-dvh bg-night text-on-navy", light && "landing-light")}>
      {opening && <Intro onClose={() => setOpening(false)} />}
      <header className="sticky top-0 z-30 border-b border-accent-teal/12 bg-night/85 backdrop-blur-md landing-light:bg-night/95">
        <div className={cn(wrap, "flex h-16 items-center justify-between gap-4")}>
          <a href="#l-top" onClick={jump("l-top")} className="flex items-center gap-[11px] text-base tracking-[-0.015em] sm:text-lg">
            <LogoMark accent />
            <span className="whitespace-nowrap">
              <span className="font-extrabold">Precursor</span>
              <span className="max-[389px]:hidden"> Intelligence</span>
            </span>
          </a>
          <nav aria-label="Website" className="flex items-center gap-3 text-[0.90625rem] sm:gap-6">
            {[
              ["l-how", "How it works"],
              ["l-predict", "What we predict"],
              ["l-map", "Risk map"],
            ].map(([id, label]) => (
              <a key={id} href={`#${id}`} onClick={jump(id!)} className="hidden text-on-navy/70 hover:text-on-navy md:inline">
                {label}
              </a>
            ))}
            <LookSwitch light={light} onSwitch={switchLook} />
            <button
              type="button"
              onClick={onSignIn}
              aria-label={cta.nav}
              className="rounded-[7px] border border-on-navy/30 px-3 py-[7px] sm:px-4 font-semibold whitespace-nowrap text-on-navy hover:border-on-navy/60"
            >
              <span className="sm:hidden">{cta.navShort}</span>
              <span className="hidden sm:inline">{cta.nav}</span>
            </button>
          </nav>
        </div>
      </header>

      <main>
        {/* with the tour, a band under the figures for its bar, which floats at the foot of the screen */}
        <div id="l-top" className={cn(part, "flex flex-col", tour && "pb-16")}>
          <Hero s={s} loading={summary.isPending} month={month} onSignIn={onSignIn} label={cta.hero} onMap={jump("l-map")} />
          <Figures s={s} failed={summary.isError} ready={!opening} />
        </div>

        <section
          id="l-map"
          aria-labelledby="l-map-title"
          className={cn(part, "landing-dark flex flex-col border-b border-accent-teal/12 bg-night pt-[72px] text-center text-on-navy")}
        >
          <div className={wrap}>
            <p className={kicker}>Risk map</p>
            <h2
              id="l-map-title"
              className="mx-auto mt-4 max-w-[820px] text-[clamp(1.75rem,3.4vw,2.875rem)] leading-[1.08] font-bold tracking-[-0.026em]"
            >
              Where risk sits, state by state.
            </h2>
            <p className="mx-auto mt-3.5 max-w-[640px] text-[1.0625rem] leading-relaxed text-on-navy/70">
              Each column of light is a state; its height is the share of that state's homes in the national riskiest
              tenth.
            </p>
          </div>
          <LandingMap onOpen={onSignIn} action={cta.map} />
          <p className="pb-20 text-sm text-on-navy/70">{cta.mapLine}</p>
        </section>

        <section
          id="l-how"
          aria-labelledby="l-how-title"
          className={cn(part, "flex flex-col justify-center border-b border-accent-teal/12 bg-night-2 py-12")}
        >
          <div className={wrap}>
            <p className={kicker}>How it works</p>
            <h2 id="l-how-title" className={h2}>
              Public CMS records in, a calibrated score with its evidence out.
            </h2>
            <ol className="landing-pipe relative mt-11 grid gap-6 min-[600px]:grid-cols-2 max-[899px]:after:hidden min-[900px]:grid-cols-4 min-[900px]:before:absolute min-[900px]:before:inset-x-6 min-[900px]:before:top-6 min-[900px]:before:h-0.5 min-[900px]:before:bg-accent-teal/18">
              <Step icon={Database} title="Collect" delay={0}>
                Every monthly CMS release: citations, inspections, penalties, staffing and quality measures.
              </Step>
              <Step icon={Clock} title="Rebuild" delay={1.2}>
                Each home's record as it looked each month, using only what was public at the time.
              </Step>
              <Step icon={ActivityIcon} title="Score" delay={2.4}>
                A tested model gives every home a probability and the top reasons behind it.
              </Step>
              <Step icon={Check} title="Check" delay={3.6}>
                Calibration, accuracy and data-drift checks run before every release.
              </Step>
            </ol>
          </div>
        </section>

        <section
          id="l-predict"
          aria-labelledby="l-predict-title"
          className={cn(part, "flex flex-col justify-center border-b border-accent-teal/12 py-12")}
        >
          <div className={cn(wrap, "grid items-center gap-14 min-[900px]:grid-cols-2")}>
            <div>
              <p className={kicker}>What we predict</p>
              <h2 id="l-predict-title" className={h2}>
                The citations that matter for a liability book.
              </h2>
              <p className={sub}>
                Inspectors grade every deficiency on the CMS scope and severity grid, A to L. We predict G or worse: a
                resident was actually harmed or put in immediate jeopardy.
                {s && ` On held-out months, ${(s.evaluation.ranking.base_rate * 100).toFixed(1)}% of homes got one.`}
              </p>
            </div>
            <SeverityGrid />
          </div>
        </section>

        <section
          id="l-product"
          aria-labelledby="l-product-title"
          className={cn(part, "flex flex-col justify-center border-b border-accent-teal/12 py-12")}
        >
          <div className={wrap}>
            <p className={kicker}>Inside the app</p>
            <h2 id="l-product-title" className={h2}>
              From the national picture to one home's evidence in three clicks.
            </h2>
            <div className="mt-10 grid gap-[22px] min-[900px]:grid-cols-3">
              <Card icon={Globe} title="A 3D risk map" onOpen={onSignIn}>
                Every state as a column of light; pick a state to see its riskiest homes.
              </Card>
              <Card icon={Building2} title="One page per home" onOpen={onSignIn}>
                Probability, its tenth, the top reasons, and 36 months of citations and penalties.
              </Card>
              <Card icon={Scale} title="Evidence you can check" onOpen={onSignIn} example="F689 · accident supervision">
                AI briefs keep the record's facts apart from AI wording; regulations are quoted word for word.
              </Card>
            </div>
          </div>
        </section>

        <div id="l-close" className={cn(part, "flex flex-col justify-between bg-night-2")}>
          <Close onSignIn={onSignIn} label={cta.close} />
          <footer className="border-t border-accent-teal/12">
            <div className={cn(wrap, "flex flex-wrap justify-between gap-4 pt-6 pb-[34px] text-[0.78125rem] text-on-navy/55 landing-light:text-on-navy/75")}>
              <span>
                <span className="font-bold text-on-navy">Precursor</span> Intelligence
              </span>
              <span>Built on public CMS data. Not endorsed by CMS. Scores indicate regulatory risk, not insurance claims.</span>
            </div>
          </footer>
        </div>
      </main>
      {tour && <Tour start={!opening} />}
    </div>
  )
}

/** Light or navy, as the app's own switch (Shell.tsx ThemeSwitch): pressed when navy, the dark look. */
function LookSwitch({ light, onSwitch }: { light: boolean; onSwitch: () => void }) {
  const icon = "absolute size-[17px] transition-[transform,opacity] duration-450 ease-[cubic-bezier(.2,.8,.2,1)] motion-reduce:transition-none"
  return (
    <button
      type="button"
      onClick={onSwitch}
      aria-pressed={!light}
      title={light ? "Switch to dark mode" : "Switch to light mode"}
      className="relative grid size-[34px] shrink-0 place-items-center overflow-hidden rounded-full border border-on-navy/30 text-on-navy hover:border-on-navy/60"
    >
      <span className="sr-only">Dark mode</span>
      <Moon aria-hidden className={cn(icon, !light && "-translate-y-6 rotate-90 opacity-0")} />
      <Sun aria-hidden className={cn(icon, "text-accent-amber", light && "translate-y-6 -rotate-90 opacity-0")} />
    </button>
  )
}

function Eyebrow({ children }: { children: ReactNode }) {
  return (
    <p className="inline-flex items-center gap-[9px] font-mono text-xs tracking-[0.12em] text-on-navy/70 uppercase">
      <i aria-hidden className="landing-blink inline-block size-[7px] rounded-full bg-accent-coral" />
      {children}
    </p>
  )
}

function Hero({
  s,
  loading,
  month,
  onSignIn,
  label,
  onMap,
}: {
  s: Summary | undefined
  loading: boolean
  month: string | null
  onSignIn: () => void
  label: string
  onMap: (e: MouseEvent) => void
}) {
  return (
    <section
      aria-labelledby="l-hero-title"
      className="landing-grid relative flex flex-1 items-center border-b border-accent-teal/10"
    >
      <div
        className={cn(
          wrap,
          "grid items-center gap-9 py-14 min-[1100px]:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)] min-[1100px]:gap-20",
        )}
      >
        <div>
          <Eyebrow>For long-term-care liability insurers</Eyebrow>
          <h1
            id="l-hero-title"
            className="mt-4 text-[clamp(1.875rem,3.4vw,3rem)] leading-[1.04] font-extrabold tracking-[-0.03em] text-on-navy min-[520px]:whitespace-nowrap"
          >
            Every nursing home.{" "}
            <br />
            Scored every month.{" "}
            <br />
            <span className="text-accent-coral">Before the citation.</span>
          </h1>
          <p className="mt-[18px] max-w-[520px] text-[1.09375rem] leading-relaxed text-on-navy/70">
            Precursor gives{" "}
            {s ? (
              `each of the ${fmtInt(s.n_facilities)} CMS-certified nursing homes`
            ) : loading ? (
              // the same words around a placeholder count, so the sentence doesn't gain a line when it arrives
              <>
                each of the <Gap className="w-14 bg-on-navy/10" /> CMS-certified nursing homes
              </>
            ) : (
              "every CMS-certified nursing home"
            )}{" "}
            in the U.S. a calibrated chance of a serious health citation in the next 12 months, with the inspection,
            staffing and penalty records behind it.
          </p>
          <div className="mt-7 flex flex-wrap gap-2.5">
            <button
              type="button"
              onClick={onSignIn}
              className="rounded-full bg-accent-teal-2 px-[22px] py-3 text-[0.9375rem] font-semibold text-on-accent transition-transform active:scale-[0.98]"
            >
              {label}
            </button>
            <a
              href="#l-map"
              onClick={onMap}
              className="rounded-full border border-on-navy/30 px-[22px] py-3 text-[0.9375rem] font-semibold text-on-navy hover:border-on-navy/60"
            >
              Explore the risk map
            </a>
          </div>
          <p className="mt-5 font-mono text-xs text-on-navy/55 landing-light:text-on-navy/75">
            {s && month ? (
              `${month} scores · model v${s.data_as_of.model_version} · public CMS data`
            ) : loading ? (
              <>
                <Gap className="w-24 bg-on-navy/10" /> scores · model v<Gap className="w-2 bg-on-navy/10" /> · public CMS data
              </>
            ) : (
              "Public CMS data"
            )}
          </p>
        </div>
        <Street scoreMonth={s?.data_as_of.score_month} />
      </div>
    </section>
  )
}

/**
 * The four figures under the hero, counting up once when seen. Skeletons while the summary loads; left out if it
 * can't be read.
 */
function Figures({ s, failed, ready }: { s: Summary | undefined; failed: boolean; ready: boolean }) {
  if (failed) return null
  const pct = (n: number) => `${n.toFixed(1)}%`
  const figures = s ? figuresOf(s, pct) : null
  return (
    <section aria-label="Key figures" className="border-b border-accent-teal/10 bg-night-2">
      <dl className={cn(wrap, "grid grid-cols-2 min-[900px]:grid-cols-4")}>
        {figures
          ? figures.map((f) => (
              <div key={f.caption} className={figureBox}>
                <dt className="text-[0.84375rem] text-on-navy/70">{f.caption}</dt>
                <dd
                  className={cn(
                    "text-[2.125rem] leading-[1.1] font-bold tracking-[-0.026em]",
                    f.risk ? "text-accent-coral" : "text-on-navy",
                  )}
                >
                  {/* mounted once the intro has gone, so the count is seen */}
                  {ready && <CountUp value={f.value} format={f.format} />}
                </dd>
              </div>
            ))
          : // the figures' own boxes and captions with a placeholder number, so the band keeps its height when they arrive
            LOADING_CAPTIONS.map((caption) => (
              <div key={caption} aria-hidden className={figureBox}>
                <span className="text-[0.84375rem] text-on-navy/70">{caption}</span>
                <span className="text-[2.125rem] leading-[1.1] font-bold">
                  <Gap className="w-32 bg-on-navy/10" />
                </span>
              </div>
            ))}
      </dl>
    </section>
  )
}

const figureBox =
  "flex flex-col-reverse justify-end py-[22px] pr-5 min-[900px]:border-r min-[900px]:border-accent-teal/12 min-[900px]:pl-5 min-[900px]:first:pl-0 min-[900px]:last:border-r-0"
// figuresOf's captions without the month, for the skeleton
const LOADING_CAPTIONS = [
  "nursing homes scored",
  "average risk in the riskiest tenth",
  "of our riskiest 10% were cited within 12 months",
  "as likely to be cited in our riskiest 10% as the average home",
]

/** The landing's four figures (frontend/README.md, "Where each number comes from"). */
function figuresOf(s: Summary, pct: (n: number) => string) {
  const top = s.deciles.find((d) => d.risk_decile === 1)
  const r = s.evaluation.ranking
  return [
    { value: s.n_facilities, format: fmtInt, caption: `nursing homes scored, ${shortMonth(s.data_as_of.score_month)}` },
    ...(top ? [{ value: top.mean_p * 100, format: pct, caption: "average risk in the riskiest tenth", risk: true }] : []),
    { value: r.precision_at_10 * 100, format: pct, caption: "of our riskiest 10% were cited within 12 months" },
    {
      value: r.lift_at_10,
      format: (n: number) => `${n.toFixed(2)}×`,
      caption: "as likely to be cited in our riskiest 10% as the average home",
    },
  ]
}

/**
 * What the risk map looks like: made-up columns on the app's own map, not data (each one's height is invented, and the
 * "Illustration" tag says so). It is drawn once the section is in view, so the columns rise as the reader arrives; under
 * reduced motion they stand at their heights. Nothing on it is clickable but the button.
 */
const ILLUSTRATION: StateValue[] = (
  [
    ["IL", 0.82], ["LA", 0.7], ["MO", 0.58], ["OK", 0.52], ["AR", 0.46], ["TX", 0.44], ["GA", 0.4], ["KY", 0.36],
    ["OH", 0.34], ["IN", 0.32], ["CA", 0.3], ["PA", 0.28], ["FL", 0.26], ["TN", 0.25], ["MI", 0.22], ["NY", 0.2],
    ["NC", 0.19], ["WI", 0.17], ["KS", 0.15], ["VA", 0.14], ["AZ", 0.12], ["MN", 0.11], ["WA", 0.09], ["CO", 0.08],
  ] as const
).map(([state, value]) => ({ state, value, label: "" }))

function LandingMap({ onOpen, action }: { onOpen: () => void; action: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const seen = useSeen(ref)
  return (
    <div
      ref={ref}
      data-testid="landing-map"
      className="relative mx-auto mt-6 mb-3 flex min-h-[300px] w-full max-w-[1200px] flex-1 flex-col overflow-hidden rounded-panel border border-accent-teal/15"
    >
      {/* mounted from the start, so the page never jumps when it appears; the columns rise once the section is seen */}
      <HoloMap states={seen ? ILLUSTRATION : []} decorative autoSway className="h-auto min-h-[300px] flex-1" />
      <span className="absolute top-4 left-4 rounded border border-on-navy/15 px-2 py-1 font-mono text-[0.6875rem] tracking-[0.14em] text-on-navy/60 uppercase">
        Illustration
      </span>
      <button
        type="button"
        onClick={onOpen}
        aria-label={`Risk map: ${action.toLowerCase()}`}
        className="absolute bottom-5 left-1/2 -translate-x-1/2 rounded-full border border-on-navy/25 bg-night/80 px-4 py-2 text-sm font-semibold whitespace-nowrap text-on-navy backdrop-blur-sm hover:border-on-navy/60"
      >
        {action} →
      </button>
    </div>
  )
}

/** The pulse line (the prototype's "Score" icon). */
function ActivityIcon({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      className={className}
    >
      <path d="M3 12h4l2-5 4 10 2-5h6" />
    </svg>
  )
}

function Step({
  icon: Icon,
  title,
  delay,
  children,
}: {
  icon: LucideIcon | typeof ActivityIcon
  title: string
  delay: number
  children: ReactNode
}) {
  return (
    <li className="relative grid content-start gap-2">
      <span
        className="landing-badge grid size-[50px] place-items-center rounded-xl border-2 border-accent-teal/30 bg-night-2 text-accent-teal"
        style={{ animationDelay: `${delay}s` }}
      >
        <Icon aria-hidden className="size-[22px]" />
      </span>
      <h3 className="mt-1.5 text-lg font-bold text-on-navy">{title}</h3>
      <p className="text-on-navy/70">{children}</p>
    </li>
  )
}

const SEVERITY: [string, string[], "ij" | "ah" | null][] = [
  ["Immediate jeopardy", ["J", "K", "L"], "ij"],
  ["Actual harm", ["G", "H", "I"], "ah"],
  ["Potential for harm", ["D", "E", "F"], null],
  ["Minimal harm", ["A", "B", "C"], null],
]

/** The CMS scope and severity grid; G to L light up, G first, when it comes into view. */
function SeverityGrid() {
  const ref = useRef<HTMLTableElement>(null)
  const on = useSeen(ref)
  return (
    <div>
      <table ref={ref} className="w-full border-separate border-spacing-1.5">
        <caption className="sr-only">CMS scope and severity grid: G to L is what Precursor predicts</caption>
        <thead>
          <tr>
            <td />
            {["Isolated", "Pattern", "Widespread"].map((c) => (
              <th key={c} scope="col" className="font-mono text-[0.71875rem] font-normal text-on-navy/70 uppercase">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {SEVERITY.map(([level, letters, kind]) => (
            <tr key={level}>
              <th scope="row" className="w-[9.5rem] pr-2 text-left text-base font-normal text-on-navy max-sm:w-[7.5rem]">
                {level}
              </th>
              {letters.map((l, i) => (
                <td
                  key={l}
                  // G, H, I light first, then J, K, L
                  style={{ transitionDelay: kind ? `${(kind === "ah" ? 0.1 : 0.5) + i * 0.1}s` : undefined }}
                  className={cn(
                    "h-14 rounded-md border text-center text-xl font-extrabold transition-colors duration-400",
                    on && kind === "ij"
                      ? "border-accent-coral bg-accent-coral text-night"
                      : on && kind === "ah"
                        ? "border-accent-coral/50 bg-accent-coral/28 text-on-navy"
                        : "border-accent-teal/8 bg-on-navy/5 text-on-navy/35 landing-light:text-on-navy/55",
                  )}
                >
                  {l}
                  <span className="sr-only">{kind ? ", predicted" : ", not counted"}</span>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-3 flex flex-wrap gap-3.5 text-[0.78125rem] text-on-navy/70">
        {[
          ["bg-accent-coral", "Immediate jeopardy"],
          ["bg-accent-coral/28", "Actual harm"],
          ["bg-on-navy/8", "Not counted"],
        ].map(([c, label]) => (
          <span key={label} className="inline-flex items-center gap-1.5">
            <i aria-hidden className={cn("inline-block size-2.5 rounded-[2px]", c)} />
            {label}
          </span>
        ))}
      </p>
    </div>
  )
}

function Card({
  icon: Icon,
  title,
  onOpen,
  example,
  children,
}: {
  icon: LucideIcon
  title: string
  onOpen: () => void
  example?: string
  children: ReactNode
}) {
  return (
    <button
      type="button"
      onClick={onOpen}
      className="flex flex-col gap-2.5 rounded-xl border border-accent-teal/14 bg-on-navy/4 px-6 py-[26px] text-left text-on-navy transition-[translate,border-color] duration-200 hover:-translate-y-1 hover:border-accent-teal/40"
    >
      <span className="grid size-11 place-items-center rounded-[10px] bg-accent-teal/12 text-accent-teal">
        <Icon aria-hidden className="size-[22px]" />
      </span>
      <span className="text-lg font-bold">{title}</span>
      <span className="flex-1 text-on-navy/70">{children}</span>
      {example && (
        <span className="rounded-md border border-accent-teal/15 bg-night/60 px-2.5 py-2 font-mono text-[0.78125rem]">
          {example}
        </span>
      )}
    </button>
  )
}

const WORDS = [["Discover.", "Prioritize."], ["Understand."], ["Investigate.", "Verify.", "Decide."]]

/** Rising in after `delay` ms once `on`; shown at once under reduced motion. */
const rise = (on: boolean, delay: number): { className: string; style?: CSSProperties } =>
  on
    ? {
        className: "animate-word-in opacity-0 motion-reduce:animate-none motion-reduce:opacity-100",
        style: { animationDelay: `${delay}ms` },
      }
    : { className: "opacity-0 motion-reduce:opacity-100" }

/** The closing part: the words rise in one after another, 160 ms apart, "Decide." in coral. */
function Close({ onSignIn, label }: { onSignIn: () => void; label: string }) {
  const ref = useRef<HTMLElement>(null)
  const seen = useSeen(ref)
  const order = WORDS.flat()
  const after = rise(seen, 1050)
  const right = rise(seen, 1250)
  return (
    <section ref={ref} aria-labelledby="l-close-title" className="flex flex-1 items-center">
      <div
        className={cn(
          wrap,
          "grid items-end gap-[clamp(28px,4.5vw,64px)] py-14 min-[800px]:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]",
        )}
      >
        <div>
          <p className="flex items-center gap-3.5 font-mono text-xs tracking-[0.2em] text-on-navy/70 uppercase before:h-px before:w-14 before:bg-on-navy/35">
            Make more informed decisions
          </p>
          <h2
            id="l-close-title"
            className="mt-[22px] max-w-[900px] text-[clamp(2.125rem,3.6vw,3.625rem)] leading-[1.06] font-extrabold tracking-[-0.03em] text-on-navy"
          >
            {WORDS.map((line) => (
              <span key={line[0]} className="block">
                {line.map((w) => {
                  const r = rise(seen, order.indexOf(w) * 160)
                  return (
                    <span key={w}>
                      <span
                        className={cn("inline-block", w === "Decide." && "text-accent-coral", r.className)}
                        style={r.style}
                      >
                        {w}
                      </span>{" "}
                    </span>
                  )
                })}
              </span>
            ))}
          </h2>
          <p className={cn("mt-6 max-w-[560px] text-lg leading-relaxed text-on-navy/70", after.className)} style={after.style}>
            Built for underwriters, MGAs and risk engineers. Precursor supports your judgment: it never recommends
            approving or declining coverage.
          </p>
        </div>
        <div className={cn("border-t-2 border-on-navy/55 pt-[22px] pb-1.5", right.className)} style={right.style}>
          <p className="text-[1.03125rem] text-on-navy">Precursor is onboarding its first underwriting teams.</p>
          <button
            type="button"
            onClick={onSignIn}
            className="group mt-[26px] inline-flex items-center gap-2.5 rounded-[2px] bg-on-navy px-6 py-[15px] text-base font-bold text-brand"
          >
            {label}
            <ArrowRight aria-hidden className="size-4 transition-transform group-hover:translate-x-1" />
          </button>
        </div>
      </div>
    </section>
  )
}
