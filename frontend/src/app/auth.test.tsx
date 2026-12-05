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

afterEach(() => {
  cleanup()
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
