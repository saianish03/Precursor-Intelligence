import {
  Activity,
  BookOpen,
  Bot,
  Building2,
  House,
  LayoutDashboard,
  Menu,
  Moon,
  Scale,
  Search,
  Star,
  Sun,
  X,
  type LucideIcon,
} from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router"
import { useStatus } from "@/api/queries"
import { Toaster } from "@/components/Toast"
import { Gap, Pill } from "@/components/ui"
import { cn, fmtDate, fmtMonth, modelName } from "@/lib/format"
import { isShortcut } from "@/lib/keys"
import { useTheme } from "@/lib/theme"
import { useWatchlist } from "@/lib/watchlist"
import { useSession } from "./auth"
import { Wordmark } from "./Wordmark"

type Item = { to: string; label: string; icon: LucideIcon; end?: boolean }

// A string is a group label.
const NAV: (Item | string)[] = [
  { to: "/home", label: "Home page", icon: House },
  "Risk",
  { to: "/", label: "Portfolio overview", icon: LayoutDashboard, end: true },
  { to: "/facilities", label: "Facilities", icon: Building2 },
  { to: "/regulations", label: "Regulations", icon: Scale },
  { to: "/watchlist", label: "Your watchlist", icon: Star },
  "Trust",
  { to: "/model", label: "Model health", icon: Activity },
  { to: "/agents", label: "AI agents", icon: Bot },
  { to: "/method", label: "Methodology", icon: BookOpen },
]

const flagsText = (n: number) => `${n} data flag${n > 1 ? "s" : ""}`

export function Shell() {
  const [open, setOpen] = useState(false)
  const { pathname } = useLocation()
  const [lastPath, setLastPath] = useState(pathname)
  if (pathname !== lastPath) {
    setLastPath(pathname)
    setOpen(false)
  }
  return (
    <div className="min-h-dvh md:grid md:grid-cols-[248px_minmax(0,1fr)] print:block">
      <a href="#main" className="sr-only z-30 bg-paper p-2 focus:not-sr-only focus:fixed focus:top-2 focus:left-2">
        Skip to content
      </a>
      <div className="flex flex-col bg-navy text-rail-text md:sticky md:top-0 md:h-dvh md:overflow-y-auto print:hidden">
        <div className="flex items-center justify-between px-5 py-4 md:block md:pt-5 md:pb-4">
          <Link to="/" className="rounded-sm">
            <Wordmark />
          </Link>
          <button
            type="button"
            className="rounded p-2 text-on-navy md:hidden"
            aria-expanded={open}
            aria-controls="primary-nav"
            onClick={() => setOpen((o) => !o)}
          >
            {open ? <X aria-hidden className="size-5" /> : <Menu aria-hidden className="size-5" />}
            <span className="sr-only">Menu</span>
          </button>
        </div>
        <nav id="primary-nav" aria-label="Primary" className={cn("grid gap-0.5 px-2.5 pb-3 md:grid", !open && "hidden")}>
          {NAV.map((n) =>
            typeof n === "string" ? (
              <p key={n} className="px-2.5 pt-3.5 pb-1.5 font-mono text-[0.625rem] tracking-[0.13em] text-rail-text/70 uppercase">
                {n}
              </p>
            ) : (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) =>
                  cn(
                    "flex items-center gap-3 rounded-md px-2.5 py-2 font-medium text-rail-text hover:bg-navy-2 hover:text-on-navy",
                    isActive && "bg-navy-2 font-semibold text-on-navy shadow-[inset_3px_0_0_var(--color-accent-teal)]",
                  )
                }
              >
                <n.icon aria-hidden className="size-[18px] shrink-0" />
                {n.label}
                {n.to === "/watchlist" && <WatchCount />}
              </NavLink>
            ),
          )}
        </nav>
        <RailStatus />
      </div>
      <div className="min-w-0">
        <TopBar />
        {/* at least a screen tall, so the footer starts below the fold and doesn't jump down when a page's data lands */}
        <main id="main" className="min-h-dvh px-4 py-6 md:px-7 print:min-h-0 print:p-0">
          <Outlet />
        </main>
        {/* the caveat under every page (on paper the facility page writes it in each page's margin instead) */}
        <footer className="mx-4 border-t border-rule-soft py-5 text-[0.8125rem] text-muted md:mx-7 print:hidden">
          Built on public CMS data. Not endorsed by CMS. Scores indicate regulatory risk, not a prediction of insurance
          claims. Decisions remain with the underwriter.
        </footer>
        <Toaster />
      </div>
    </div>
  )
}

/** How many facilities the reader watches, beside "Your watchlist"; nothing at 0. */
function WatchCount() {
  const n = useWatchlist().ccns.length
  if (!n) return null
  return <span className="ml-auto rounded-full bg-accent-teal/20 px-1.5 text-xs font-bold text-on-navy">{n}</span>
}

/** The model behind every score, at the rail's foot. */
function RailStatus() {
  const s = useStatus().data
  if (!s) return null
  return (
    <aside
      aria-label="Production model"
      className="mx-3 mt-auto mb-4 hidden rounded-lg border border-on-navy/10 bg-on-navy/5 px-3.5 py-3 text-sm md:block"
    >
      <p className="font-semibold text-on-navy">Production model v{s.model_version}</p>
      <p className="mt-0.5">
        {modelName(s.candidate)} · Scored {fmtDate(s.scored_at)}
      </p>
      {s.flags.length > 0 && (
        <p className="mt-1.5 flex items-center gap-1.5">
          <span aria-hidden className="size-1.5 rounded-full bg-accent-amber" />
          {/* named apart from the top bar's link of the same words */}
          <Link to="/model#drift" aria-label={`See the ${flagsText(s.flags.length)}`} className="text-on-navy hover:underline">
            {flagsText(s.flags.length)}
          </Link>
        </p>
      )}
    </aside>
  )
}

/** The month and model behind every number on the page, then search, the theme and who is signed in. */
function TopBar() {
  const session = useSession()
  return (
    <header className="relative z-20 flex flex-wrap items-center gap-x-5 gap-y-2.5 bg-paper/82 px-4 py-2.5 text-sm text-muted backdrop-blur-md md:sticky md:top-0 md:px-7 print:static print:px-0">
      <Freshness />
      <span className="ml-auto flex w-full items-center gap-3 sm:w-auto print:hidden">
        <FacilitySearch />
        {session.fixtures && <Pill tone="neutral">Recorded data</Pill>}
        <ThemeSwitch />
        {session.email && (
          <span
            title={session.email}
            className="grid size-8 shrink-0 place-items-center rounded-full bg-accent-teal-2 text-sm font-bold text-on-accent"
          >
            <span aria-hidden>{initials(session.email)}</span>
            <span className="sr-only">Signed in as {session.email}</span>
          </span>
        )}
        {!session.fixtures && (
          <button type="button" onClick={session.signOut} className="font-semibold text-link hover:underline">
            Sign out
          </button>
        )}
      </span>
      <span
        aria-hidden
        className="absolute inset-x-0 bottom-0 h-0.5 animate-flow bg-[linear-gradient(90deg,var(--color-accent-teal),var(--color-accent-coral),var(--color-accent-amber),var(--color-accent-teal))] bg-size-[300%_100%] opacity-85 print:hidden"
      />
    </header>
  )
}

function Freshness() {
  const status = useStatus()
  const s = status.data
  // the loaded line's words with placeholder values, so the bar wraps the same way before and after (no shift)
  if (status.isPending)
    return (
      <span className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
        <span>
          Scores for <Gap className="w-24" />
        </span>
        <span>
          Model <Gap className="w-28" />
        </span>
        <span className="hidden min-[1366px]:inline">
          Scored <Gap className="w-20" />
        </span>
      </span>
    )
  if (!s) return <span className="text-attn">The month being served couldn't be loaded.</span>
  return (
    <span className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
      <span>
        Scores for <b className="font-semibold text-ink">{fmtMonth(s.score_month)}</b>
      </span>
      <span>
        Model <b className="font-semibold text-ink">v{s.model_version}, {modelName(s.candidate)}</b>
      </span>
      {/* below 1366 px the bar keeps one row without it; the rail's foot also says when the month was scored */}
      <span className="hidden min-[1366px]:inline">
        Scored <b className="font-semibold text-ink">{fmtDate(s.scored_at)}</b>
      </span>
      {!s.gold_verified && (
        <Link to="/model#data" className="rounded-full bg-attn-tint px-2.5 py-0.5 font-semibold text-attn">
          Gold data not verified
        </Link>
      )}
      {s.stale_refresh && (
        <Link to="/model#data" className="rounded-full bg-attn-tint px-2.5 py-0.5 font-semibold text-attn">
          Labels from an older month
        </Link>
      )}
      {s.flags.length > 0 && (
        <Link to="/model#drift" className="text-link hover:underline">
          {flagsText(s.flags.length)}
        </Link>
      )}
    </span>
  )
}

/**
 * Opens Facilities on what was typed. "/" and Ctrl+K (Cmd+K) reach it from anywhere. On Facilities it keeps the page's
 * filters and book, as the page's own box does, and goes back to the first page.
 */
function FacilitySearch() {
  const navigate = useNavigate()
  const { pathname, search } = useLocation()
  const box = useRef<HTMLInputElement>(null)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const slash = e.key === "/" && isShortcut(e)
      const k = e.key.toLowerCase() === "k" && (e.ctrlKey || e.metaKey) && !e.altKey
      if (!slash && !k) return
      e.preventDefault()
      box.current?.focus()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])
  return (
    <form
      role="search"
      onSubmit={(e) => {
        e.preventDefault()
        const q = box.current?.value.trim()
        if (!q) return
        const params = new URLSearchParams(pathname === "/facilities" ? search : "")
        params.set("q", q)
        params.delete("offset")
        navigate(`/facilities?${params}`)
      }}
      className="flex min-w-0 flex-1 items-center gap-2 rounded-md border border-rule bg-paper px-2.5 py-1.5 focus-within:border-link sm:w-56 sm:flex-none lg:w-72"
    >
      <Search aria-hidden className="size-4 shrink-0" />
      <input
        ref={box}
        type="search"
        aria-label="Search name, city or CCN"
        placeholder="Search name, city or CCN"
        maxLength={80}
        onKeyDown={(e) => e.key === "Escape" && e.currentTarget.blur()}
        className="w-full min-w-0 bg-transparent text-ink outline-none"
      />
      <kbd aria-hidden className="rounded-sm border border-rule px-1.5 font-mono text-[0.65625rem]">
        /
      </kbd>
    </form>
  )
}

function ThemeSwitch() {
  const { theme, toggle } = useTheme()
  const dark = theme === "dark"
  const icon =
    "absolute size-[17px] transition-[transform,opacity] duration-450 ease-[cubic-bezier(.2,.8,.2,1)] motion-reduce:transition-none"
  return (
    <button
      type="button"
      onClick={toggle}
      aria-pressed={dark}
      title={dark ? "Switch to light mode" : "Switch to dark mode"}
      className="relative grid size-[34px] shrink-0 place-items-center overflow-hidden rounded-full border border-rule bg-paper text-ink hover:border-accent-teal hover:text-link"
    >
      <span className="sr-only">Dark mode</span>
      <Moon aria-hidden className={cn(icon, dark && "-translate-y-6 rotate-90 opacity-0")} />
      <Sun aria-hidden className={cn(icon, "text-accent-amber", !dark && "translate-y-6 -rotate-90 opacity-0")} />
    </button>
  )
}

/** "sai.tanoj@…" gives "ST"; a name of one part gives its first two letters. */
export function initials(email: string) {
  const [first = "", second] = (email.split("@", 1)[0] ?? "").split(/[._-]/).filter(Boolean)
  return (second ? first.charAt(0) + second.charAt(0) : first.slice(0, 2)).toUpperCase()
}
