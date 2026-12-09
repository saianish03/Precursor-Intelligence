// Sign-in with fixture mode off: auth.tsx reads the env when it loads, so each test loads a fresh copy of the app
// (and of Testing Library, whose automatic cleanup only knows its own copy).
let cleanup = () => {}
async function renderGate(env: Record<string, string>) {
  vi.stubEnv("VITE_FIXTURES", "false")
  for (const [k, v] of Object.entries(env)) vi.stubEnv(k, v)
  vi.resetModules()
  const [{ render, screen, cleanup: c }, { QueryClient, QueryClientProvider }, { AuthGate, useSession }] = await Promise.all([
    import("@testing-library/react"),
    import("@tanstack/react-query"),
    import("./auth"),
  ])
  cleanup = c
  // the app behind the gate: who is signed in, and a way out
  const App = () => {
    const session = useSession()
    return (
      <>
        <p>the app</p>
        <p>signed in as {session.email}</p>
        <button type="button" onClick={session.signOut}>
          Sign out
        </button>
      </>
    )
  }
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <AuthGate>
        <App />
      </AuthGate>
    </QueryClientProvider>,
  )
  return screen
}

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
const problem = (status: number, code: string, message: string, request_id = "r1") =>
  json(status, { error: { code, message, request_id, retry_after_s: null } })
/** The API's answer to "who is signed in?" on a page load with no session. */
const noSession = (input: Request) =>
  input.url.endsWith("/api/v1/session") && input.method === "GET"
    ? problem(401, "unauthenticated", "Sign in to continue.", "r0")
    : null
const never = () => new Promise<Response>(() => {})

/** This tab signed in before (sessionStorage outlives a reload, not the tab). */
const signedInHere = () => sessionStorage.setItem("pi_signed_in_here", "1")
const session = (email = "pat@insurer.com") => json(200, { email, expires_at: "2026-12-06T21:00:00Z" })

afterEach(() => {
  cleanup()
  sessionStorage.clear()
  history.replaceState(null, "", "/")
  vi.unstubAllEnvs()
  vi.unstubAllGlobals()
  delete window.google
  document.head.querySelectorAll("script").forEach((s) => s.remove())
})

describe("sign-in", () => {
  it("shows a signed-out user the landing page, whose sign-in opens the sign-in screen and comes back", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: Request) => noSession(input) ?? never()))
    const screen = await renderGate({})
    const { act } = await import("@testing-library/react")
    await act(async () => (await screen.findByRole("button", { name: "Sign in" })).click())
    expect(screen.getByRole("heading", { level: 1, name: "Sign in to Precursor" })).toBeInTheDocument()
    expect(screen.getByText("Access is limited to approved insurer accounts.")).toBeInTheDocument()
    expect(screen.getByRole("alert")).toHaveTextContent("no client ID is configured")
    expect(screen.getByRole("textbox", { name: "Work email" })).toBeInTheDocument()
    expect(screen.getByRole("textbox", { name: "Company" })).toBeInTheDocument()
    expect(screen.queryByText("the app")).not.toBeInTheDocument()
    await act(async () => screen.getByRole("button", { name: "Back" }).click())
    expect(screen.queryByRole("heading", { name: "Sign in to Precursor" })).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Sign in" })).toBeInTheDocument()
  })

  it("sends a request for access, and shows the server's message when it is refused", async () => {
    const answers = [
      { status: 429, body: { error: { code: "rate_limited", message: "Too many requests. Try again in an hour.", request_id: "r1", retry_after_s: 3600 } } },
      { status: 202, body: { received: true } },
    ]
    const fetch = vi.fn(async (input: Request) => {
      const signedOut = noSession(input)
      if (signedOut) return signedOut
      if (!input.url.endsWith("/api/v1/access-requests")) return never()
      const a = answers.shift()!
      return json(a.status, a.body)
    })
    vi.stubGlobal("fetch", fetch)
    const screen = await renderGate({})
    const { default: userEvent } = await import("@testing-library/user-event")
    const user = userEvent.setup()
    await user.click(await screen.findByRole("button", { name: "Sign in" }))
    await user.type(screen.getByRole("textbox", { name: "Work email" }), "pat@insurer.com")
    await user.type(screen.getByRole("textbox", { name: "Company" }), "Example Mutual")
    await user.click(screen.getByRole("button", { name: "Request access" }))
    expect(await screen.findByText("Too many requests. Try again in an hour.")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Request access" }))
    expect(await screen.findByRole("status")).toHaveTextContent("Thanks, the Precursor team will be in touch.")
    const sent = fetch.mock.calls.map(([r]) => r).filter((r) => r.url.endsWith("/api/v1/access-requests"))
    expect(sent).toHaveLength(2)
    expect(await sent[1]!.json()).toEqual({ email: "pat@insurer.com", company: "Example Mutual" })
  })

  it("shows its own screen when the API refuses the account (403)", async () => {
    // signing in trades the Google ID token for a session; the API refuses an account that isn't on the allowlist
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: Request) => noSession(input) ?? problem(403, "forbidden", "This account isn't on the allowlist.")),
    )
    const renderButton = vi.fn()
    let signedIn: (r: { credential: string }) => void = () => {}
    window.google = {
      accounts: {
        id: {
          initialize: (o) => (signedIn = o.callback),
          renderButton,
          prompt: () => {},
          disableAutoSelect: () => {},
        },
      },
    }
    const screen = await renderGate({ VITE_GOOGLE_CLIENT_ID: "test-client" })
    const signIn = await screen.findByRole("button", { name: "Sign in" })
    const { act } = await import("@testing-library/react")
    const payload = btoa(JSON.stringify({ email: "someone@example.com" }))
    await act(async () => {
      document.head.querySelector("script")!.dispatchEvent(new Event("load"))
    })
    expect(renderButton).not.toHaveBeenCalled()
    // Google's own button, drawn on the sign-in screen when it opens
    await act(async () => signIn.click())
    expect(renderButton).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    await act(async () => signedIn({ credential: `h.${payload}.s` }))
    expect(await screen.findByRole("heading", { name: "This account doesn't have access" })).toBeInTheDocument()
    expect(screen.getByText(/This account isn't on the allowlist\./)).toBeInTheDocument()
    expect(screen.queryByText("the app")).not.toBeInTheDocument()
  })

  it("says sign-in can't be checked right now when the API can't reach Google (503), and can retry", async () => {
    const fetch = vi.fn(
      async (input: Request) =>
        noSession(input) ?? problem(503, "sign_in_unavailable", "Sign-in can't be checked right now. Try again shortly.", "r2"),
    )
    vi.stubGlobal("fetch", fetch)
    let signedIn: (r: { credential: string }) => void = () => {}
    window.google = {
      accounts: {
        id: {
          initialize: (o) => (signedIn = o.callback),
          renderButton: () => {},
          prompt: () => {},
          disableAutoSelect: () => {},
        },
      },
    }
    const screen = await renderGate({ VITE_GOOGLE_CLIENT_ID: "test-client" })
    await screen.findByRole("button", { name: "Sign in" })
    const { act } = await import("@testing-library/react")
    const payload = btoa(JSON.stringify({ email: "someone@example.com" }))
    // One Tap signs a returning account in from the landing, without opening the screen
    await act(async () => {
      document.head.querySelector("script")!.dispatchEvent(new Event("load"))
      signedIn({ credential: `h.${payload}.s` })
    })
    expect(await screen.findByRole("heading", { name: "Sign-in can't be checked right now" })).toBeInTheDocument()
    expect(screen.queryByText("the app")).not.toBeInTheDocument()
    expect(screen.getByText("r2")).toBeInTheDocument()
    // the retry sends the same token again and stays pending: the button says it's checking and can't be pressed twice
    fetch.mockImplementation(never)
    const calls = fetch.mock.calls.length
    await act(async () => screen.getByRole("button", { name: "Try again" }).click())
    expect(fetch.mock.calls.length).toBeGreaterThan(calls)
    expect(await screen.findByRole("button", { name: "Checking…" })).toBeDisabled()
  })

  it("keeps a signed-in user signed in through a reload: the session is a cookie the page never sees", async () => {
    signedInHere() // a reload of a tab that signed in
    const fetch = vi.fn(async (input: Request) =>
      input.url.endsWith("/api/v1/session") ? json(200, { email: "pat@insurer.com", expires_at: "2026-12-06T21:00:00Z" }) : never(),
    )
    vi.stubGlobal("fetch", fetch)
    const screen = await renderGate({ VITE_GOOGLE_CLIENT_ID: "test-client" })
    // straight into the app, with no Google sign-in
    expect(await screen.findByText("the app")).toBeInTheDocument()
    expect(screen.getByText("signed in as pat@insurer.com")).toBeInTheDocument()
    expect(document.head.querySelector("script[src*='accounts.google.com']")).toBeNull()
    // and no token in any request: the browser sends the HttpOnly cookie itself
    expect(fetch.mock.calls.map(([r]) => r.headers.get("Authorization"))).not.toContain(expect.anything())
  })

  it("on a reload, ends a session whose account lost its access and says why (403)", async () => {
    signedInHere() // a reload of a tab that signed in
    const fetch = vi.fn(async (input: Request) => {
      if (!input.url.endsWith("/api/v1/session")) return never()
      if (input.method === "DELETE") return new Response(null, { status: 204 })
      return problem(403, "forbidden", "This account isn't on the allowlist.")
    })
    vi.stubGlobal("fetch", fetch)
    const screen = await renderGate({})
    expect(await screen.findByRole("heading", { name: "This account doesn't have access" })).toBeInTheDocument()
    expect(fetch.mock.calls.some(([r]) => r.method === "DELETE")).toBe(true)
    expect(screen.queryByText("the app")).not.toBeInTheDocument()
  })

  it("on a reload, says the session can't be checked when the API can't read it (503), and Try again checks again", async () => {
    signedInHere() // a reload of a tab that signed in
    const answers = [
      problem(503, "sign_in_unavailable", "Sign-in can't be checked right now. Try again shortly.", "r3"),
      json(200, { email: "pat@insurer.com", expires_at: "2026-12-06T21:00:00Z" }),
    ]
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: Request) => (input.url.endsWith("/api/v1/session") ? answers.shift()! : never())),
    )
    const screen = await renderGate({})
    expect(await screen.findByRole("heading", { name: "Sign-in can't be checked right now" })).toBeInTheDocument()
    expect(screen.getByText("r3")).toBeInTheDocument()
    const { default: userEvent } = await import("@testing-library/user-event")
    await userEvent.setup().click(screen.getByRole("button", { name: "Try again" }))
    expect(await screen.findByText("signed in as pat@insurer.com")).toBeInTheDocument()
  })

  it("on a reload with no connection, says the session can't be checked rather than signing out, and Try again checks again", async () => {
    signedInHere() // a reload of a tab that signed in
    let online = false
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: Request) => {
        if (!online) throw new TypeError("Failed to fetch")
        return input.url.endsWith("/api/v1/session")
          ? json(200, { email: "pat@insurer.com", expires_at: "2026-12-06T21:00:00Z" })
          : never()
      }),
    )
    const screen = await renderGate({})
    expect(await screen.findByRole("heading", { name: "Sign-in can't be checked right now" })).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Sign in" })).not.toBeInTheDocument()
    online = true
    const { default: userEvent } = await import("@testing-library/user-event")
    await userEvent.setup().click(screen.getByRole("button", { name: "Try again" }))
    expect(await screen.findByText("signed in as pat@insurer.com")).toBeInTheDocument()
  })

  it("signs out: ends the session on the server, then shows the landing", async () => {
    signedInHere() // a reload of a tab that signed in
    const fetch = vi.fn(async (input: Request) => {
      if (input.url.endsWith("/api/v1/session") && input.method === "GET")
        return json(200, { email: "pat@insurer.com", expires_at: "2026-12-06T21:00:00Z" })
      if (input.url.endsWith("/api/v1/session") && input.method === "DELETE") return new Response(null, { status: 204 })
      return never()
    })
    vi.stubGlobal("fetch", fetch)
    window.google = { accounts: { id: { initialize: () => {}, renderButton: () => {}, prompt: () => {}, disableAutoSelect: vi.fn() } } }
    const screen = await renderGate({})
    const { default: userEvent } = await import("@testing-library/user-event")
    await userEvent.setup().click(await screen.findByRole("button", { name: "Sign out" }))
    expect(fetch.mock.calls.some(([r]) => r.url.endsWith("/api/v1/session") && r.method === "DELETE")).toBe(true)
    expect(window.google.accounts.id.disableAutoSelect).toHaveBeenCalled()
    expect(await screen.findByRole("button", { name: "Sign in" })).toBeInTheDocument()
    expect(screen.queryByText("the app")).not.toBeInTheDocument()
  })
})

describe("password sign-in and closing the tab", () => {
  /** An API with password sign-in on: answers by path, never otherwise (so the landing's other calls just wait). */
  function passwordApi(routes: Record<string, (r: Request) => Response | Promise<Response>>) {
    return vi.fn(async (input: Request) => {
      const path = new URL(input.url).pathname
      if (path === "/api/v1/session/options") return json(200, { password: true })
      const route = routes[`${input.method} ${path}`]
      if (route) return route(input)
      return noSession(input) ?? never()
    })
  }
  async function openSignIn(screen: Awaited<ReturnType<typeof renderGate>>) {
    const { default: userEvent } = await import("@testing-library/user-event")
    const user = userEvent.setup()
    await user.click(await screen.findByRole("button", { name: "Sign in" }))
    return user
  }

  it("asks a new tab to sign in even while the cookie is valid, without asking the API", async () => {
    const fetch = vi.fn(async (input: Request) => (input.url.endsWith("/api/v1/session") ? session() : never()))
    vi.stubGlobal("fetch", fetch)
    const screen = await renderGate({})
    expect(await screen.findByRole("button", { name: "Sign in" })).toBeInTheDocument()
    expect(screen.queryByText("the app")).not.toBeInTheDocument()
    expect(fetch.mock.calls.some(([r]) => r.url.endsWith("/api/v1/session"))).toBe(false)
  })

  it("shows no password form when the API doesn't serve it", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: Request) =>
        input.url.endsWith("/api/v1/session/options") ? json(200, { password: false }) : (noSession(input) ?? never()),
      ),
    )
    const screen = await renderGate({})
    await openSignIn(screen)
    expect(screen.queryByLabelText("Password")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Forgot password?" })).not.toBeInTheDocument()
  })

  it("signs in with a password the browser can save, marks the tab, and says why a password was refused", async () => {
    const answers = [problem(401, "wrong_password", "That email and password don't match."), session()]
    const fetch = passwordApi({ "POST /api/v1/session/password": () => answers.shift()! })
    vi.stubGlobal("fetch", fetch)
    const screen = await renderGate({})
    const user = await openSignIn(screen)
    const email = await screen.findByRole("textbox", { name: "Email" })
    const password = screen.getByLabelText("Password")
    expect(email).toHaveAttribute("autocomplete", "username")
    expect(password).toHaveAttribute("autocomplete", "current-password")
    await user.type(email, "pat@insurer.com")
    await user.type(password, "Wrong-pass1")
    await user.click(screen.getByRole("button", { name: "Sign in" }))
    expect(await screen.findByText("That email and password don't match.")).toHaveAttribute("role", "alert")
    await user.clear(password)
    await user.type(password, "Harbour-light7")
    await user.click(screen.getByRole("button", { name: "Sign in" }))
    expect(await screen.findByText("signed in as pat@insurer.com")).toBeInTheDocument()
    expect(sessionStorage.getItem("pi_signed_in_here")).toBe("1")
    const sent = fetch.mock.calls.map(([r]) => r).filter((r) => r.url.endsWith("/session/password"))
    expect(await sent[1]!.json()).toEqual({ email: "pat@insurer.com", password: "Harbour-light7" })
  })

  it("sends a reset link from Forgot password, with the email already typed", async () => {
    const fetch = passwordApi({ "POST /api/v1/password/forgot": () => json(202, { requested: true }) })
    vi.stubGlobal("fetch", fetch)
    const screen = await renderGate({})
    const user = await openSignIn(screen)
    await user.type(await screen.findByRole("textbox", { name: "Email" }), "pat@insurer.com")
    await user.click(screen.getByRole("button", { name: "Forgot password?" }))
    expect(screen.getByRole("heading", { name: "Reset your password" })).toBeInTheDocument()
    expect(screen.getByRole("textbox", { name: "Email" })).toHaveValue("pat@insurer.com")
    await user.click(screen.getByRole("button", { name: "Send the link" }))
    expect(await screen.findByRole("status")).toHaveTextContent("works once, for 1 hour")
    const sent = fetch.mock.calls.map(([r]) => r).find((r) => r.url.endsWith("/password/forgot"))
    expect(await sent!.json()).toEqual({ email: "pat@insurer.com" })
    await user.click(screen.getByRole("button", { name: "Back to sign in" }))
    expect(screen.getByRole("heading", { name: "Sign in to Precursor" })).toBeInTheDocument()
  })

  it("opens an emailed link: takes the token out of the address, checks the rule, sets the password and signs in", async () => {
    history.replaceState(null, "", "/#set=key.secret")
    const fetch = passwordApi({ "POST /api/v1/password/set": () => session("sam@insurer.com") })
    vi.stubGlobal("fetch", fetch)
    const screen = await renderGate({})
    expect(await screen.findByRole("heading", { name: "Choose your password" })).toBeInTheDocument()
    expect(location.hash).toBe("") // not left in the address bar or history
    expect(screen.getByLabelText("New password")).toHaveAttribute("autocomplete", "new-password")
    const { default: userEvent } = await import("@testing-library/user-event")
    const user = userEvent.setup()
    await user.type(screen.getByRole("textbox", { name: "Email" }), "sam@insurer.com")
    await user.type(screen.getByLabelText("New password"), "password")
    await user.click(screen.getByRole("button", { name: "Set password and sign in" }))
    expect(screen.getByRole("alert")).toHaveTextContent("Use at least 3 of")
    expect(fetch.mock.calls.some(([r]) => r.url.endsWith("/password/set"))).toBe(false) // refused before sending
    await user.clear(screen.getByLabelText("New password"))
    await user.type(screen.getByLabelText("New password"), "Harbour-light7")
    await user.click(screen.getByRole("button", { name: "Set password and sign in" }))
    expect(await screen.findByText("signed in as sam@insurer.com")).toBeInTheDocument()
    const sent = fetch.mock.calls.map(([r]) => r).find((r) => r.url.endsWith("/password/set"))
    expect(await sent!.json()).toEqual({ token: "key.secret", email: "sam@insurer.com", password: "Harbour-light7" })
  })

  it("opens a link pasted into a tab that already has the app open", async () => {
    vi.stubGlobal("fetch", passwordApi({}))
    const screen = await renderGate({})
    await screen.findByRole("button", { name: "Sign in" })
    const { act } = await import("@testing-library/react")
    await act(async () => {
      history.replaceState(null, "", "/#set=key.secret")
      window.dispatchEvent(new HashChangeEvent("hashchange"))
    })
    expect(await screen.findByRole("heading", { name: "Choose your password" })).toBeInTheDocument()
    expect(location.hash).toBe("")
  })

  it("on an expired link, offers a new one", async () => {
    history.replaceState(null, "", "/#set=key.secret")
    const expired = 'This link has expired or was already used. Ask for a new one with "Forgot password?".'
    vi.stubGlobal("fetch", passwordApi({ "POST /api/v1/password/set": () => problem(400, "link_expired", expired) }))
    const screen = await renderGate({})
    const { default: userEvent } = await import("@testing-library/user-event")
    const user = userEvent.setup()
    await user.type(await screen.findByRole("textbox", { name: "Email" }), "sam@insurer.com")
    await user.type(screen.getByLabelText("New password"), "Harbour-light7")
    await user.click(screen.getByRole("button", { name: "Set password and sign in" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("This link has expired")
    await user.click(screen.getByRole("button", { name: "Ask for a new link" }))
    expect(await screen.findByRole("heading", { name: "Reset your password" })).toBeInTheDocument()
  })

  it("turns off Google's automatic sign-in, and signing out forgets the tab", async () => {
    let options: { auto_select?: boolean } = {}
    let signedIn: (r: { credential: string }) => void = () => {}
    window.google = {
      accounts: {
        id: {
          initialize: (o) => ((options = o), (signedIn = o.callback)),
          renderButton: () => {},
          prompt: () => {},
          disableAutoSelect: () => {},
        },
      },
    }
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: Request) => {
        if (input.url.endsWith("/api/v1/session") && input.method === "POST") return session()
        if (input.url.endsWith("/api/v1/session") && input.method === "DELETE") return new Response(null, { status: 204 })
        return noSession(input) ?? never()
      }),
    )
    const screen = await renderGate({ VITE_GOOGLE_CLIENT_ID: "test-client" })
    await screen.findByRole("button", { name: "Sign in" })
    const { act } = await import("@testing-library/react")
    await act(async () => document.head.querySelector("script")!.dispatchEvent(new Event("load")))
    expect(options.auto_select).toBe(false)
    await act(async () => signedIn({ credential: "h.e30.s" }))
    expect(await screen.findByText("the app")).toBeInTheDocument()
    expect(sessionStorage.getItem("pi_signed_in_here")).toBe("1")
    await act(async () => screen.getByRole("button", { name: "Sign out" }).click())
    expect(sessionStorage.getItem("pi_signed_in_here")).toBeNull()
  })
})
