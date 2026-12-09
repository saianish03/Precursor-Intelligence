import { useQueryClient } from "@tanstack/react-query"
import { Building2, ChevronLeft, LayoutGrid, Scale, type LucideIcon } from "lucide-react"
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react"
import { api, ApiError, call, setUnauthorized } from "@/api/client"
import { usePublicSummary, useStatus } from "@/api/queries"
import { useDocumentTitle } from "@/components/ui"
import { Landing } from "@/features/landing/Landing"
import { cn, fmtDate, fmtInt, fmtMonth } from "@/lib/format"
import { ForgotPassword, PasswordSignIn, SetPassword } from "./passwords"
import { cardText, cardTitle, field, fieldLabel, lineButton } from "./signInStyles"
import { LogoMark } from "./Wordmark"

/*
 * Google sign-in (docs/adr/0001-ui-hosting-and-auth.md, decision 3): Google Identity Services gives an ID token, which
 * the app trades once for a server session (POST /api/v1/session). The session is an HttpOnly cookie the page can't
 * read, so it survives a reload, not the browser closing (it has no Max-Age), and lasts at most 12 hours. On load the
 * app asks who is signed in (GET /api/v1/session); a 401 from any call means the session has ended and shows sign-in
 * again; a 403 means the account isn't on the allowlist. Sign-out ends the session (DELETE). Fixture mode skips sign-in.
 *
 * Email + password (passwords.tsx) signs in to the same session, when the API serves it (GET /api/v1/session/options).
 * Closing the tab signs out too (ADR 0001 as amended 2026-12-08): a tab signed in only with a marker in sessionStorage,
 * which the browser drops with the tab, so a new tab or window asks for sign-in again even while the cookie is valid.
 * Google's automatic sign-in is off for the same reason; the browser's password manager makes signing in one click.
 */
type GoogleId = {
  initialize(o: { client_id: string; callback: (r: { credential: string }) => void; auto_select?: boolean }): void
  renderButton(el: HTMLElement, o: Record<string, unknown>): void
  prompt(): void
  disableAutoSelect(): void
}
declare global {
  interface Window {
    google?: { accounts: { id: GoogleId } }
  }
}

const FIXTURES = import.meta.env.VITE_FIXTURES === "true"
const CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID as string | undefined

const TAB_KEY = "pi_signed_in_here"
function tabSignedIn(): boolean {
  try {
    return sessionStorage.getItem(TAB_KEY) === "1"
  } catch {
    return false // storage blocked: sign in each time, never skip it
  }
}
function markTab(signedIn: boolean) {
  try {
    if (signedIn) sessionStorage.setItem(TAB_KEY, "1")
    else sessionStorage.removeItem(TAB_KEY)
  } catch {
    // storage blocked: this tab asks again on its next load
  }
}

/** An emailed link's token (#set=<token>), taken out of the address at once so it isn't kept in history. */
function takeSetToken(): string | null {
  const hash = globalThis.location?.hash ?? ""
  if (!hash.startsWith("#set=")) return null
  history.replaceState(null, "", location.pathname + location.search)
  return decodeURIComponent(hash.slice("#set=".length)) || null
}

type Session = { email: string | null; fixtures: boolean; signOut: () => void }
const SessionContext = createContext<Session>({ email: null, fixtures: FIXTURES, signOut: () => {} })
export const useSession = () => useContext(SessionContext)

type Gate =
  | { state: "checking" } // a page has loaded: is there a session already?
  | { state: "out"; problem?: ApiError } // signed out, or a sign-in the API refused (403) or couldn't check (503)
  | { state: "in"; email: string }

/** On load, and on "Try again" after the session couldn't be read: is there a session already? */
async function checkSession(): Promise<Gate> {
  // a tab this browser didn't sign in (a new tab or window, or after closing the old one): sign in again
  if (!tabSignedIn()) return { state: "out" }
  let answer
  try {
    answer = await api.GET("/api/v1/session")
  } catch {
    // no answer at all (offline, a dropped connection): not a sign-out, so the same screen as a 503, with Try again
    return { state: "out", problem: new ApiError(0, undefined, "The server could not be reached. Try again.") }
  }
  const { data, error, response } = answer
  if (data) return { state: "in", email: data.email }
  // a session whose account has lost its access: end it, and say why
  if (response.status === 403) void api.DELETE("/api/v1/session").catch(() => {})
  if (response.status === 401) return { state: "out" }
  return { state: "out", problem: new ApiError(response.status, error, `Sign-in failed (${response.status}).`) }
}

export function AuthGate({ children }: { children: ReactNode }) {
  const [gate, setGate] = useState<Gate>({ state: "checking" })
  const [retrying, setRetrying] = useState(false)
  const credential = useRef<string | null>(null) // the last Google ID token, for "Try again" while it's valid
  const [setToken, setSetToken] = useState(takeSetToken)
  const [forgot, setForgot] = useState(false) // open sign-in at "Forgot password?" (an expired link's way on)
  const queryClient = useQueryClient()
  const signedIn = useCallback((email: string) => {
    markTab(true)
    setSetToken(null)
    setGate({ state: "in", email })
  }, [])
  const refused = useCallback((problem: ApiError) => setGate({ state: "out", problem }), [])
  const signedOut = useCallback(() => {
    markTab(false)
    setGate({ state: "out" })
    queryClient.clear()
  }, [queryClient])
  const signOut = useCallback(() => {
    window.google?.accounts.id.disableAutoSelect()
    void api.DELETE("/api/v1/session").catch(() => {}) // the cookie is cleared by the answer; the gate closes now
    signedOut()
  }, [signedOut])
  useEffect(() => setUnauthorized(signedOut), [signedOut])
  useEffect(() => {
    // a link pasted into a tab that already has the app open changes only the address, without a new page load
    const onHash = () => {
      const token = takeSetToken()
      if (token) setSetToken(token)
    }
    window.addEventListener("hashchange", onHash)
    return () => window.removeEventListener("hashchange", onHash)
  }, [])
  useEffect(() => {
    if (!FIXTURES) void checkSession().then(setGate)
  }, [])
  const onToken = useCallback(async (token: string) => {
    credential.current = token
    let answer
    try {
      answer = await api.POST("/api/v1/session", { body: { credential: token } })
    } catch {
      setGate({ state: "out", problem: new ApiError(0, undefined, "The server could not be reached. Try again.") })
      return
    }
    const { data, error, response } = answer
    if (data) signedIn(data.email)
    else setGate({ state: "out", problem: new ApiError(response.status, error, `Sign-in failed (${response.status}).`) })
  }, [signedIn])

  if (FIXTURES) {
    return (
      <SessionContext.Provider value={{ email: null, fixtures: true, signOut: () => {} }}>{children}</SessionContext.Provider>
    )
  }
  if (gate.state === "checking") return <div aria-busy="true" className="min-h-dvh bg-night" />
  if (gate.state === "out") {
    const problem = gate.problem
    if (problem?.status === 403) return <NoAccess message={problem.message} onAnotherAccount={signOut} />
    if (problem) {
      const retry = async () => {
        setRetrying(true)
        if (credential.current) await onToken(credential.current)
        else setGate(await checkSession())
        setRetrying(false)
      }
      return <Unavailable problem={problem} onRetry={retry} busy={retrying} />
    }
    if (setToken)
      return (
        <SignInLayout onBack={() => setSetToken(null)}>
          <SetPassword
            token={setToken}
            onSignedIn={signedIn}
            onRefused={refused}
            onForgot={() => {
              setSetToken(null)
              setForgot(true)
            }}
          />
        </SignInLayout>
      )
    return <SignIn key={String(forgot)} onToken={onToken} onSignedIn={signedIn} onRefused={refused} startAtForgot={forgot} />
  }
  return (
    <SessionContext.Provider value={{ email: gate.email, fixtures: false, signOut }}>
      <AllowlistCheck signOut={signOut}>{children}</AllowlistCheck>
    </SessionContext.Provider>
  )
}

function NoAccess({ message, onAnotherAccount }: { message: string; onAnotherAccount: () => void }) {
  return (
    <SignInLayout>
      <h1 className={cardTitle}>This account doesn't have access</h1>
      <p className={cardText}>
        {message} Ask the Precursor team to add your email to the allowlist, then sign in again.
      </p>
      <button type="button" onClick={onAnotherAccount} className={cn(lineButton, "mt-6")}>
        Sign in with another account
      </button>
    </SignInLayout>
  )
}

function Unavailable({ problem, onRetry, busy }: { problem: ApiError; onRetry: () => void; busy: boolean }) {
  return (
    <SignInLayout>
      <h1 className={cardTitle}>Sign-in can't be checked right now</h1>
      <p className={cardText}>
        The service couldn't confirm your sign-in. This is on our side, not your account.
      </p>
      {problem.requestId && (
        <p className="mt-2 text-sm text-on-navy/70">
          Request <code>{problem.requestId}</code>
        </p>
      )}
      <button type="button" onClick={onRetry} disabled={busy} className={cn(lineButton, "mt-6 disabled:opacity-60")}>
        {busy ? "Checking…" : "Try again"}
      </button>
    </SignInLayout>
  )
}

/** A session the API stops honouring mid-way (the account left the allowlist: 403; the session store or Google can't be reached: 503) gets its own screen. */
function AllowlistCheck({ children, signOut }: { children: ReactNode; signOut: () => void }) {
  const status = useStatus()
  // A refetch clears the query's error while it runs, so the 503 is kept here until a check succeeds or fails
  // otherwise: "Try again" then shows it's checking instead of flashing the app.
  const [unavailable, setUnavailable] = useState<ApiError | null>(null)
  const current = status.error instanceof ApiError && status.error.code === "sign_in_unavailable" ? status.error : null
  if (current && unavailable !== current) setUnavailable(current)
  if (unavailable && !current && (status.isSuccess || status.isError)) setUnavailable(null)
  if (unavailable) {
    return <Unavailable problem={unavailable} onRetry={() => status.refetch()} busy={status.isFetching} />
  }
  if (status.error instanceof ApiError && status.error.status === 403) {
    return <NoAccess message={status.error.message} onAnotherAccount={signOut} />
  }
  return children
}

/**
 * Signed out: the landing page, whose every "Sign in" and "Request access" opens the sign-in screen. The screen is
 * state here, not a route: the router isn't loaded before sign-in. Google's script loads with the landing (so One Tap
 * can offer a returning account), and its button is drawn into the screen each time the screen opens.
 */
type SignInProps = {
  onToken: (token: string) => void
  onSignedIn: (email: string) => void
  onRefused: (problem: ApiError) => void
  startAtForgot: boolean
}

function SignIn({ onToken, onSignedIn, onRefused, startAtForgot }: SignInProps) {
  const [open, setOpen] = useState(startAtForgot)
  // the opening animation plays once: not again on coming back from the sign-in screen
  const [opened, setOpened] = useState(startAtForgot)
  const [forgot, setForgot] = useState<string | null>(startAtForgot ? "" : null) // the email to reset, while open
  const [password, setPassword] = useState(false) // whether the API serves password sign-in
  const [google, setGoogle] = useState<GoogleId | null>(null)
  const [failed, setFailed] = useState(!CLIENT_ID)
  const button = useRef<HTMLDivElement>(null)
  useEffect(() => {
    // a failure leaves Google sign-in only: no form for a sign-in the API might not serve
    void api
      .GET("/api/v1/session/options")
      .then(({ data }) => setPassword(data?.password === true))
      .catch(() => {})
  }, [])
  useEffect(() => {
    if (!CLIENT_ID) return
    const script = document.createElement("script")
    script.src = "https://accounts.google.com/gsi/client"
    script.async = true
    script.onload = () => {
      const id = window.google?.accounts.id
      if (!id) return setFailed(true)
      // no automatic sign-in: a closed tab or browser means signing in again, with one click on an offered account
      id.initialize({ client_id: CLIENT_ID, callback: (r) => onToken(r.credential), auto_select: false })
      id.prompt()
      setGoogle(id)
    }
    script.onerror = () => setFailed(true)
    document.head.append(script)
    return () => script.remove()
  }, [onToken])
  useEffect(() => {
    if (open && forgot === null && google && button.current)
      google.renderButton(button.current, {
        theme: "outline",
        size: "large",
        text: "continue_with",
        shape: "rectangular",
        width: 320,
      })
  }, [open, forgot, google])
  useDocumentTitle(open ? (forgot === null ? "Sign in" : "Reset your password") : undefined) // WCAG 2.4.2
  if (!open)
    return (
      <Landing
        intro={!opened}
        onSignIn={() => {
          setOpened(true)
          setOpen(true)
          window.scrollTo(0, 0)
        }}
      />
    )
  if (forgot !== null)
    return (
      <SignInLayout onBack={() => setForgot(null)}>
        <ForgotPassword email={forgot} onBack={() => setForgot(null)} />
      </SignInLayout>
    )
  return (
    <SignInLayout onBack={() => setOpen(false)}>
      <h1 className={cardTitle}>Sign in to Precursor</h1>
      <p className={cardText}>Access is limited to approved insurer accounts.</p>
      {password && (
        <>
          <PasswordSignIn onSignedIn={onSignedIn} onRefused={onRefused} onForgot={setForgot} />
          <p className={divider}>or</p>
        </>
      )}
      <div ref={button} className={failed ? undefined : password ? "min-h-11" : "mt-6 min-h-11"} />
      {failed && (
        <p role="alert" className="mt-3 text-sm text-accent-coral">
          Google sign-in couldn't load{CLIENT_ID ? "" : " (no client ID is configured for this build)"}. Reload the page
          to try again.
        </p>
      )}
      <p className="mt-7 flex items-center gap-3 text-sm text-on-navy/70 before:h-px before:flex-1 before:bg-accent-teal/20 after:h-px after:flex-1 after:bg-accent-teal/20">
        No access yet?
      </p>
      <RequestAccess />
    </SignInLayout>
  )
}

const divider =
  "my-5 flex items-center gap-3 text-sm text-on-navy/70 before:h-px before:flex-1 before:bg-accent-teal/20 after:h-px after:flex-1 after:bg-accent-teal/20"

type Sent = { state: "idle" } | { state: "sending" } | { state: "sent" } | { state: "failed"; message: string }

/** "No access yet?": a work email and a company, sent to the Precursor team. */
function RequestAccess() {
  const [sent, setSent] = useState<Sent>({ state: "idle" })
  if (sent.state === "sent") {
    return (
      <p role="status" className="mt-4 text-center text-on-navy/85">
        Thanks, the Precursor team will be in touch.
      </p>
    )
  }
  return (
    <form
      className="mt-1"
      onSubmit={async (e) => {
        e.preventDefault()
        const form = new FormData(e.currentTarget)
        setSent({ state: "sending" })
        try {
          await call(
            api.POST("/api/v1/access-requests", {
              body: { email: String(form.get("email")).trim(), company: String(form.get("company")).trim() },
            }),
          )
          setSent({ state: "sent" })
        } catch (error) {
          setSent({ state: "failed", message: error instanceof Error ? error.message : "The request couldn't be sent." })
        }
      }}
    >
      <label className={fieldLabel}>
        Work email
        <input name="email" type="email" required autoComplete="email" placeholder="name@insurer.com" className={field} />
      </label>
      <label className={fieldLabel}>
        Company
        <input
          name="company"
          required
          maxLength={120}
          autoComplete="organization"
          placeholder="Insurer or MGA"
          className={field}
        />
      </label>
      <button type="submit" disabled={sent.state === "sending"} className={cn(lineButton, "mt-3.5 disabled:opacity-60")}>
        {sent.state === "sending" ? "Sending..." : "Request access"}
      </button>
      {sent.state === "failed" && (
        <p role="alert" className="mt-2.5 text-sm text-accent-coral">
          {sent.message}
        </p>
      )}
    </form>
  )
}

/** One of the sign-in screen's three points. */
function Point({ icon: Icon, title, children }: { icon: LucideIcon; title: string; children: ReactNode }) {
  return (
    <li className="grid grid-cols-[44px_1fr] items-start gap-3.5">
      <span className="grid size-11 place-items-center rounded-[11px] border border-accent-teal/25 bg-accent-teal/12 text-accent-teal">
        <Icon aria-hidden className="size-[21px]" />
      </span>
      <span className="text-base text-on-navy/70">
        <span className="mb-0.5 block text-[0.96875rem] font-bold text-on-navy">{title}</span>
        {children}
      </span>
    </li>
  )
}

/**
 * The sign-in screen's frame, navy in both themes: the left side with the logo, "Welcome back.", the three points and
 * the month's figures; the card on the right holds sign-in, or the 403 and 503 screens.
 */
function SignInLayout({ children, onBack }: { children: ReactNode; onBack?: () => void }) {
  const summary = usePublicSummary()
  const s = summary.data
  const card = useRef<HTMLDivElement>(null)
  // the screen replaces the page: focus moves to its card, so a screen reader starts there
  useEffect(() => card.current?.focus(), [])
  return (
    <main className="grid min-h-dvh bg-night text-on-navy lg:grid-cols-[minmax(0,1.1fr)_minmax(0,0.9fr)]">
      <div className="flex flex-col px-6 pt-7 pb-7 sm:px-9">
        <p className="flex items-center gap-2.5 text-lg text-on-navy">
          <LogoMark accent />
          <span>
            <span className="font-bold">Precursor</span> Intelligence
          </span>
        </p>
        <div className="flex max-w-[480px] flex-1 flex-col justify-center py-10">
          {s && (
            <p className="inline-flex items-center gap-2 font-mono text-xs tracking-[0.11em] text-accent-teal uppercase before:size-[7px] before:rounded-full before:bg-accent-teal">
              {fmtMonth(s.data_as_of.score_month)} scores are ready
            </p>
          )}
          <p className="mt-3.5 text-[clamp(2rem,3.4vw,2.875rem)] leading-[1.1] font-bold tracking-[-0.03em]">
            Welcome back.
          </p>
          <p className="mt-2.5 text-[1.03125rem] leading-relaxed text-on-navy/70">
            Sign in to see where serious-citation risk sits in your book this month.
          </p>
          <ul className="mt-8 grid gap-5.5">
            <Point icon={LayoutGrid} title={s ? `${fmtInt(s.n_facilities)} homes scored` : "Every home scored"}>
              Every CMS-certified nursing home, refreshed monthly
            </Point>
            <Point icon={Building2} title="The reasons behind each score">
              Citations, staffing and penalties for every home
            </Point>
            <Point icon={Scale} title="Evidence you can check">
              AI briefs with sources, regulations quoted word for word
            </Point>
          </ul>
        </div>
        <p className="text-[0.78125rem] text-on-navy/55">
          Built on public CMS data
          {s && ` · model v${s.data_as_of.model_version} · scored ${fmtDate(s.scored_at)}`}
        </p>
      </div>
      <div className="grid place-items-center border-accent-teal/12 bg-night-2 px-6 py-10 lg:border-l">
        <div className="w-full max-w-[400px]">
          {onBack && (
            <button
              type="button"
              onClick={onBack}
              className="mb-3 inline-flex items-center gap-0.5 text-sm font-semibold text-on-navy/70 hover:text-on-navy"
            >
              <ChevronLeft aria-hidden className="size-4" /> Back
            </button>
          )}
          <div ref={card} tabIndex={-1} className="rounded-2xl border border-accent-teal/20 bg-brand px-8 py-8.5 outline-none">
            {children}
          </div>
        </div>
      </div>
    </main>
  )
}
