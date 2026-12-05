// Sign-in with fixture mode off: auth.tsx reads the env when it loads, so each test loads a fresh copy of the app
// (and of Testing Library, whose automatic cleanup only knows its own copy).
let cleanup = () => {}
async function renderGate(env: Record<string, string>) {
  vi.stubEnv("VITE_FIXTURES", "false")
  for (const [k, v] of Object.entries(env)) vi.stubEnv(k, v)
  vi.resetModules()
  const [{ render, screen, cleanup: c }, { QueryClient, QueryClientProvider }, { AuthGate }] = await Promise.all([
    import("@testing-library/react"),
    import("@tanstack/react-query"),
    import("./auth"),
  ])
  cleanup = c
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <AuthGate>
        <p>the app</p>
      </AuthGate>
    </QueryClientProvider>,
  )
  return screen
}

afterEach(() => {
  cleanup()
  vi.unstubAllEnvs()
  vi.unstubAllGlobals()
  delete window.google
  document.head.querySelectorAll("script").forEach((s) => s.remove())
})

describe("sign-in", () => {
  it("shows a signed-out user the landing page, whose sign-in opens the sign-in screen and comes back", async () => {
    const screen = await renderGate({})
    const { act } = await import("@testing-library/react")
    await act(async () => (await screen.findByRole("button", { name: "Sign in" })).click())
    expect(screen.getByRole("heading", { level: 1, name: "Sign in to Precursor" })).toBeInTheDocument()
    expect(screen.getByText("Access is limited to approved insurer accounts.")).toBeInTheDocument()
    expect(screen.getByRole("alert")).toHaveTextContent("no client ID is configured")
    // no request form: nothing receives one yet
    expect(screen.getByText("Ask the Precursor team for access.")).toBeInTheDocument()
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument()
    expect(screen.queryByText("the app")).not.toBeInTheDocument()
    await act(async () => screen.getByRole("button", { name: "Back" }).click())
    expect(screen.queryByRole("heading", { name: "Sign in to Precursor" })).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Sign in" })).toBeInTheDocument()
  })

  it("shows its own screen when the API refuses the account (403)", async () => {
    const body = { error: { code: "forbidden", message: "This account isn't on the allowlist.", request_id: "r1", retry_after_s: null } }
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body), { status: 403, headers: { "Content-Type": "application/json" } })))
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
    const body = { error: { code: "sign_in_unavailable", message: "Sign-in can't be checked right now. Try again shortly.", request_id: "r2", retry_after_s: null } }
    const fetch = vi.fn(async () => new Response(JSON.stringify(body), { status: 503, headers: { "Content-Type": "application/json" } }))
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
    // the retry stays pending: the button says it's checking and can't be pressed twice
    fetch.mockImplementation(() => new Promise<Response>(() => {}))
    const calls = fetch.mock.calls.length
    await act(async () => screen.getByRole("button", { name: "Try again" }).click())
    expect(fetch.mock.calls.length).toBeGreaterThan(calls)
    expect(await screen.findByRole("button", { name: "Checking…" })).toBeDisabled()
  })
})
