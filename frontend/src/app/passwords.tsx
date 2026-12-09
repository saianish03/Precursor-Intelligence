import { useState, type FormEvent } from "react"
import { api, ApiError } from "@/api/client"
import { cn } from "@/lib/format"
import { cardText, cardTitle, field, fieldLabel, lineButton, primaryButton } from "./signInStyles"

/*
 * Email + password sign-in (backend/app/routers/passwords.py), shown only when GET /api/v1/session/options says the API
 * serves it. The fields carry the autocomplete names browsers' password managers look for (username, current-password,
 * new-password), so the browser offers to save the login and fills it in next time: the app itself never stores a
 * password. A 403 (the email no longer has access) goes to the gate's own screen; every other refusal is said here.
 */

type Done = { onSignedIn: (email: string) => void; onRefused: (problem: ApiError) => void }

/** The server's rule (backend/app/passwords.py rule_problem), checked here first so the answer is instant. */
export function passwordProblem(password: string, email: string): string | null {
  // characters, not UTF-16 units, and Unicode letter classes, as Python's len, islower, isupper and isalnum count
  const length = [...password].length
  if (length < 8 || length > 128) return "Use 8 to 128 characters."
  const kinds = [/\p{Ll}/u, /\p{Lu}/u, /[0-9]/, /[^\p{L}\p{N}]/u].filter((k) => k.test(password)).length
  if (kinds < 3) return "Use at least 3 of: lower-case letters, capital letters, digits and symbols."
  const address = email.trim().toLowerCase()
  const name = address.split("@")[0] ?? ""
  if (password.trim().toLowerCase() === address || (name.length >= 3 && password.toLowerCase().includes(name)))
    return "Your password can't be or contain your email."
  return null
}

type Answer<T> = { data?: T; error?: unknown; response: Response }

/** The data, or an ApiError (status 0: no answer at all). */
async function send<T>(pending: Promise<Answer<T>>): Promise<T | ApiError> {
  let answer: Answer<T>
  try {
    answer = await pending
  } catch {
    return new ApiError(0, undefined, "The server could not be reached. Try again.")
  }
  if (answer.data !== undefined) return answer.data
  return new ApiError(answer.response.status, answer.error as never, `Sign-in failed (${answer.response.status}).`)
}

function Problem({ message }: { message: string | null }) {
  return message ? (
    <p role="alert" className="mt-2.5 text-sm text-accent-coral">
      {message}
    </p>
  ) : null
}

const linkButton = "text-sm font-semibold text-accent-teal hover:underline"

export function PasswordSignIn({ onSignedIn, onRefused, onForgot }: Done & { onForgot: (email: string) => void }) {
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [email, setEmail] = useState("")
  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const password = String(new FormData(e.currentTarget).get("password"))
    setBusy(true)
    setMessage(null)
    const result = await send(api.POST("/api/v1/session/password", { body: { email: email.trim(), password } }))
    setBusy(false)
    if (!(result instanceof ApiError)) return onSignedIn(result.email)
    if (result.status === 403) return onRefused(result)
    setMessage(result.message)
  }
  return (
    <form className="mt-6" onSubmit={submit}>
      <label className={fieldLabel}>
        Email
        <input
          name="email"
          type="email"
          required
          autoComplete="username"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          className={field}
        />
      </label>
      <label className={fieldLabel}>
        Password
        <input name="password" type="password" required autoComplete="current-password" className={field} />
      </label>
      <div className="mt-2 text-right">
        <button type="button" className={linkButton} onClick={() => onForgot(email.trim())}>
          Forgot password?
        </button>
      </div>
      <button type="submit" disabled={busy} className={cn(primaryButton, "mt-3 disabled:opacity-60")}>
        {busy ? "Signing in…" : "Sign in"}
      </button>
      <Problem message={message} />
    </form>
  )
}

/** "Forgot password?": the same answer whether or not the email has access (the server takes 4 s either way). */
export function ForgotPassword({ email: start, onBack }: { email: string; onBack: () => void }) {
  const [state, setState] = useState<"idle" | "sending" | "sent">("idle")
  const [email, setEmail] = useState(start)
  const [message, setMessage] = useState<string | null>(null)
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setState("sending")
    setMessage(null)
    const result = await send(api.POST("/api/v1/password/forgot", { body: { email: email.trim() } }))
    if (result instanceof ApiError) {
      setState("idle")
      return setMessage(result.message)
    }
    setState("sent")
  }
  return (
    <>
      <h1 className={cardTitle}>Reset your password</h1>
      {state === "sent" ? (
        <p role="status" className={cn(cardText, "mt-3")}>
          If {email.trim()} can sign in, we've emailed it a link to choose a password. The link works once, for 1 hour.
          If it isn't in your inbox within a few minutes, check Junk or your email quarantine.
        </p>
      ) : (
        <form onSubmit={submit}>
          <p className={cardText}>Enter your email and we'll send a link to choose a new password.</p>
          <label className={fieldLabel}>
            Email
            <input
              name="email"
              type="email"
              required
              autoComplete="username"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className={field}
            />
          </label>
          <button type="submit" disabled={state === "sending"} className={cn(primaryButton, "mt-4 disabled:opacity-60")}>
            {state === "sending" ? "Sending…" : "Send the link"}
          </button>
          <Problem message={message} />
        </form>
      )}
      <button type="button" onClick={onBack} className={cn(lineButton, "mt-4")}>
        Back to sign in
      </button>
    </>
  )
}

/** The page an emailed link (#set=<token>) opens: choose the password, and be signed in. */
export function SetPassword({ token, onSignedIn, onRefused, onForgot }: Done & { token: string; onForgot: () => void }) {
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState<ApiError | string | null>(null)
  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const form = new FormData(e.currentTarget)
    const email = String(form.get("email")).trim()
    const password = String(form.get("password"))
    const weak = passwordProblem(password, email)
    if (weak) return setProblem(weak)
    setBusy(true)
    setProblem(null)
    const result = await send(api.POST("/api/v1/password/set", { body: { token, email, password } }))
    setBusy(false)
    if (!(result instanceof ApiError)) return onSignedIn(result.email)
    if (result.status === 403) return onRefused(result)
    setProblem(result)
  }
  const expired = problem instanceof ApiError && problem.code === "link_expired"
  return (
    <>
      <h1 className={cardTitle}>Choose your password</h1>
      <p className={cardText}>
        At least 8 characters, with 3 of: lower-case letters, capital letters, digits and symbols. Your browser can save
        it for next time.
      </p>
      <form onSubmit={submit}>
        <label className={fieldLabel}>
          Email
          <input name="email" type="email" required autoComplete="username" className={field} />
        </label>
        <label className={fieldLabel}>
          New password
          <input name="password" type="password" required autoComplete="new-password" className={field} />
        </label>
        <button type="submit" disabled={busy} className={cn(primaryButton, "mt-4 disabled:opacity-60")}>
          {busy ? "Saving…" : "Set password and sign in"}
        </button>
        <Problem message={problem instanceof ApiError ? problem.message : problem} />
      </form>
      {expired && (
        <button type="button" onClick={onForgot} className={cn(lineButton, "mt-4")}>
          Ask for a new link
        </button>
      )}
    </>
  )
}
