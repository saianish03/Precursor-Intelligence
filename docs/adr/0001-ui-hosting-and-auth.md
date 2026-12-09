# ADR 0001: UI hosting, sign-in and the API path

**Status:** accepted, 2026-12-01: #128 built the API as decided here (the paths under `/api/v1/`, Google sign-in
with an allowlist, one origin, `/api/v1/health` the only open path). Proposed 2026-11-21 (Nishanth, frontend owner).
Part M1 of `docs/AGENTS_PLAN.md`. Amended 2026-12-03: a second open path, `/api/v1/public/summary`, for the
signed-out landing page (decision 2). Amended 2026-12-05: the open `/api/v1/access-requests` (decision 2), and a
server session cookie in place of the token in memory (decision 3). Amended 2026-12-08: email + password sign-in
beside Google's, and a session that ends when the browser closes (decision 3).

## Context
The React app (`frontend/`) and the API (`backend/`, FastAPI with the agents) both run on GCP. The agents plan
recommends one Cloud Run service and Google sign-in (§1 items 7 and 8, decision 4). Three things had to be settled
before the app could be built: where it is served, how users sign in, and where the API's paths live.

## Decision
1. **One Cloud Run service, `precursor-api`.** The image's Node stage runs `npm ci` and `npm run build`; FastAPI
   serves `frontend/dist/`. Same origin, so no CORS, one deploy and one rollback for the app and the API together.
   - FastAPI answers every path outside `/api/` with `index.html`, so the app's own routes (`/facilities/145584`)
     load on a refresh or a shared link.
   - Hashed files under `/assets/` are cached for a year (`immutable`); `index.html` is `no-cache`, so a deploy
     reaches users on their next load.
2. **The API lives under `/api/v1/`.** The plan's paths (`/facilities/{ccn}`, `/status`) would collide with the
   app's routes on one origin. `/api/v1/health` stays open; every other path needs a signed-in user.
   - **Amended 2026-12-03 (Nishanth):** `/api/v1/public/summary` is open too, so the signed-out landing page can show
     the live month: the month and model, the count scored, each decile's count and mean probability, and the
     held-out test's headline figures. Aggregates only: no facility, CCN, chain or state, and no model call, so an
     open request costs only an evidence read (cached for 5 minutes). Baking the numbers into the page was the
     alternative; it goes stale with every monthly release.
   - **Amended 2026-12-05 (Anish):** `/api/v1/access-requests` (POST) is open too, so a signed-out visitor can ask for
     access: a work email and a company, stored as one object under `access_requests/` in the agents bucket, never
     read back by the API, at most 3 an hour from one address and 30 in all per instance; each logs an
     `access_request_received` line (no email) that an alert fires on, and docs/runbooks/agents.md says how to read
     them. The signed-in `/api/v1/watchlist` (GET, PUT) keeps each user's watched CCNs in the same bucket,
     `watchlists/<sha256 of the email>.json`. That bucket deletes every object 45 days after it was written, so the app
     saves the same list again once a day when the user visits: a watchlist lasts 45 days after the last visit.
3. **Google sign-in, checked in FastAPI.** The app loads Google Identity Services, gets an ID token, keeps it in
   memory only (never in `localStorage`), and sends it as `Authorization: Bearer` on every call. FastAPI verifies it
   (`google.oauth2.id_token`) against the OAuth client ID and an email allowlist in Secret Manager; the allowlist
   matches only a token whose `email_verified` claim is true (the library checks the audience, issuer and expiry,
   not this). A 401 shows the sign-in screen again; a 403 shows "this account doesn't have access". The client ID
   is not a secret; it is a build variable, `VITE_GOOGLE_CLIENT_ID`.
   - The content security policy has to allow `https://accounts.google.com/gsi/client` (script and frame).
   - **Amended 2026-12-05 (Anish): a server session, not the token in memory.** A token held only in memory is lost
     on every reload, and Google's automatic sign-in waits about ten minutes after the last one, so a reload signed
     the user out. The app now trades the ID token once for a session: `POST /api/v1/session` (open; the token in the
     body, verified and matched against the allowlist as above). The browser then holds only a random 256-bit ID in
     the cookie `__Host-pi_session`: `HttpOnly` (no page script can read it), `Secure`, `SameSite=Lax`, `Path=/`, no
     `Domain`, 12 hours. The session is `sessions/<sha256 of the ID>.json` in the agents bucket, so the bucket never
     holds a usable ID; each instance keeps one it has read for 30 s.
     - `GET /api/v1/session` says who is signed in (the app asks on load); `DELETE` signs out by overwriting the
       session with a revoked marker, which reaches every instance within those 30 s.
     - The allowlist is still checked on every request, so an email taken off it loses access as soon as the new
       revision serves (docs/runbooks/agents.md, section 3), whatever sessions it holds.
     - A request that changes state with the cookie (anything but GET, HEAD and OPTIONS), and signing in or out,
       must come from the app's own origin: `Sec-Fetch-Site` is `same-origin`, or with no such header, `Origin`
       matches `Host`. That is on top of `SameSite=Lax`, which already keeps the cookie off other sites' requests
       except a top-level GET.
     - `Authorization: Bearer <ID token>` still works without a cookie, for scripts run from a terminal.
     - Not taken: the token in `localStorage` (any script on the page can read it, and it still lasts only an hour);
       a signed cookie with no store (it can't be ended before it expires, and its signing key is one more secret to
       keep and rotate).
   - **Amended 2026-12-08 (Nishanth): email + password sign-in, and sign-in again after closing.** The Google app is in
     testing while the run.app address (campus networks block precursor.site) is one of its domains, so Google refuses
     anyone not on its test-user list, which holds 100. A password works on every address the app is served on.
     - Who may sign in is unchanged: the allowlist and the team's approvals, checked on every request. A password only
       proves who is signing in. Approving a Gmail address emails "sign in with Google"; any other address gets a link
       to set its password (24 hours, once). "Forgot password?" emails a reset link (1 hour, once; a new one replaces
       it) to any email that may sign in, and the same answer to one that may not.
     - Our own build (`backend/app/passwords.py`): scrypt (N=2^15, r=8, p=3) from the standard library, one object per
       account under a hash of the email in the bucket `precursor-intel-mlops-accounts`, which never deletes on its
       own and which only `sa-api` may read (a whole-bucket IAM policy). Five wrong passwords lock the account for 15
       minutes; a new password ends the account's other password sessions. The password is 8 to 128 characters with
       3 of lower case, capitals, digits and symbols.
     - The cookie has no `Max-Age`, so the browser forgets it when it closes (the session still ends after 12 hours),
       and Google's automatic sign-in is off, so a closed browser means signing in again with either method. New tabs
       and windows share the session while the browser is open: a per-tab sign-in (a `sessionStorage` marker) was
       tried and dropped, because opening facilities in new tabs asked for a sign-in in each. The browser's own
       password manager saves and fills the login.
     - Switched on by `PI_API_PASSWORD_SIGNIN` (off by default) once the app has the password screens, so a deploy
       of the backend alone changes nothing. At most 4 hashes run at once per instance (32 MiB each), and a burst
       beyond that is a 503, not a queue that could exhaust memory.
     - Not taken: Google Identity Platform (a second sign-in SDK and service to run for a few dozen accounts); "keep
       me signed in" (the requirement is a sign-in after closing).
4. **The contract comes first.** `frontend/src/api/openapi.yaml` proposes the read endpoints the app needs and the
   error body every endpoint returns. The app's types are generated from it (`npm run gen:api`); once FastAPI exists,
   the same command reads FastAPI's `/openapi.json` instead, and a contract test keeps the two equal. The proposed
   endpoints beyond the plan's K6 are:
   - `GET /api/v1/overview`: counts for the month, from the evidence files (gap G2);
   - `GET /api/v1/facilities`: search and paging, with facility names (G1, G2);
   - `GET /api/v1/ops`: the ops evidence, with no LLM (G5).
   They need a `facilities` table in `build-evidence`: names and addresses from silver
   `provider_identity_by_vintage`, and beds from silver `provider_by_vintage.certified_beds`, both at vintage `v`
   (the chain roll-up gets the same beds through the gold feature `certified_beds`). Display only, never a feature
   or an agent's evidence.
5. **Fixtures are recorded, never written by hand.** `scripts/record_ui_fixtures.py` records the API responses
   from one real scored month; agent responses will come from the agents' fallback templates (B9). The fixture
   server loads only with `VITE_FIXTURES=true` (`npm run dev:fixtures` and the tests), so it never ships.

## Alternatives not taken
- **A separate `precursor-ui` service (nginx) with CORS:** two deploys that must move together, and a CORS policy
  to maintain, for no gain at this scale.
- **IAP in front of Cloud Run:** no auth code, but it needs an OAuth brand on the project, and we haven't confirmed
  it works on a project with no organization. Google sign-in in FastAPI works either way.

## Consequences
- The API owners (K1, K6) build to `/api/v1/` and to the contract's error body: `{error: {code, message,
  request_id, retry_after_s}}`, where `message` is safe to show and no stack trace ever leaves the API.
- Agent endpoints (K3–K5) join the contract once their output models (A5, F1, G3, H1, I2) exist.
- The image needs the Node stage (L7); CI runs the frontend job (lint, typecheck, tests, build) on every PR that
  touches `frontend/`.
