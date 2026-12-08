"""The browser's session (POST, GET and DELETE /api/v1/session, backend/app/sessions.py): a Google ID token traded
once for an HttpOnly cookie, kept in the store (a fake bucket here) so it outlives a reload and an instance restart,
refused from other sites, ended by sign-out, by its expiry or by the allowlist."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))
from backend.app.auth import InvalidToken
from backend.app.main import create_app
from backend.app.sessions import SESSION_COOKIE, SESSION_TTL
from backend.app.settings import ApiSettings
from test_api_data import contract_fields, error_of  # noqa: E402

from precursorintelligence.agents.testing import FakeBlobs

T0 = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)
FROM_APP = {"Origin": "https://testserver"}  # what a browser sends on the app's own fetches
FROM_ELSEWHERE = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}
TOKENS = {
    "ana-token": "ana@example.com",
    "bo-token": "bo@example.com",
    "eve-token": "eve@example.com",
}


def verifier(token: str) -> dict[str, object]:
    if token == "unverified-token":
        return {"email": "ana@example.com", "email_verified": False}
    if token not in TOKENS:
        raise InvalidToken("bad token")
    return {"email": TOKENS[token], "email_verified": True}


class Api:
    """One app over a shared fake bucket; ``restart`` builds a new app (a new instance, an empty cache)."""

    def __init__(self, tmp_path: Path, allowlist: str = "ana@example.com,bo@example.com") -> None:
        self.tmp_path = tmp_path
        self.blobs = FakeBlobs()
        self.now = T0
        self.restart(allowlist)

    def restart(self, allowlist: str = "ana@example.com,bo@example.com") -> None:
        app = create_app(
            ApiSettings(
                oauth_client_id="client",
                email_allowlist=allowlist,
                frontend_dist=self.tmp_path / "no-dist",
            ),
            verifier=verifier,
            account_blobs=lambda: self.blobs,
            now=lambda: self.now,
        )
        # https: the cookie is Secure, so the client sends it only over https
        cookies = getattr(self, "client", None) and self.client.cookies
        self.client = TestClient(app, base_url="https://testserver", raise_server_exceptions=False)
        if cookies:
            self.client.cookies = cookies

    def sign_in(self, token: str = "ana-token", headers: dict[str, str] | None = None):
        return self.client.post(
            "/api/v1/session",
            json={"credential": token},
            headers=FROM_APP if headers is None else headers,
        )


@pytest.fixture
def api(tmp_path) -> Api:
    return Api(tmp_path)


def test_signing_in_sets_an_httponly_secure_samesite_cookie_and_stores_only_a_hash(api):
    r = api.sign_in()
    assert r.status_code == 201
    assert set(r.json()) == contract_fields("SessionInfo")
    assert r.json()["email"] == "ana@example.com"
    assert datetime.fromisoformat(r.json()["expires_at"]) == T0 + SESSION_TTL
    cookie = r.headers["set-cookie"]
    assert cookie.startswith(f"{SESSION_COOKIE}=")
    for flag in (
        "HttpOnly",
        "Secure",
        "SameSite=lax",
        "Path=/",
    ):
        assert flag in cookie, flag
    # a cookie for the browser's session only: closing the browser forgets it (the store still ends it at 12 hours)
    assert "Max-Age" not in cookie and "expires" not in cookie.lower()
    assert "Domain" not in cookie  # __Host-: bound to this host
    session_id = api.client.cookies[SESSION_COOKIE]
    assert len(session_id) >= 43  # 256 random bits
    (name,) = api.blobs.objects
    assert name.startswith("sessions/") and session_id not in name and "ana" not in name


def test_the_cookie_signs_requests_in_and_outlives_a_reload_and_a_restart(api):
    api.sign_in()
    assert api.client.get("/api/v1/session").json()["email"] == "ana@example.com"
    assert api.client.get("/api/v1/watchlist").status_code == 200
    put = api.client.put("/api/v1/watchlist", json={"ccns": ["145584"]}, headers=FROM_APP)
    assert put.status_code == 200
    api.restart()  # a new instance: nothing cached, the store still has the session
    assert api.client.get("/api/v1/session").json()["email"] == "ana@example.com"
    assert api.client.get("/api/v1/watchlist").json()["ccns"] == ["145584"]


def test_a_request_that_changes_state_with_the_cookie_must_come_from_the_app(api):
    api.sign_in()
    body = {"ccns": ["145584"]}
    # another site, a sibling subdomain (same-site, not same-origin), or no sign of the app's origin at all
    for headers in (FROM_ELSEWHERE, {"Sec-Fetch-Site": "same-site"}, {}):
        r = api.client.put("/api/v1/watchlist", json=body, headers=headers)
        assert r.status_code == 403 and error_of(r)["code"] == "cross_site"
    same_site_fetch = {"Sec-Fetch-Site": "same-origin"}
    assert (
        api.client.put("/api/v1/watchlist", json=body, headers=same_site_fetch).status_code == 200
    )
    # reads don't change anything, so a top-level navigation's GET is fine
    assert api.client.get("/api/v1/watchlist", headers=FROM_ELSEWHERE).status_code == 200


def test_another_site_cant_sign_a_visitor_in_or_out(api):
    r = api.sign_in(headers=FROM_ELSEWHERE)
    assert r.status_code == 403 and error_of(r)["code"] == "cross_site" and not api.blobs.objects
    api.sign_in()
    r = api.client.delete("/api/v1/session", headers=FROM_ELSEWHERE)
    assert r.status_code == 403
    assert api.client.get("/api/v1/session").status_code == 200


def test_signing_out_ends_the_session_everywhere_and_clears_the_cookie(api):
    api.sign_in()
    session_id = api.client.cookies[SESSION_COOKIE]
    r = api.client.delete("/api/v1/session", headers=FROM_APP)
    assert r.status_code == 204
    assert (
        f'{SESSION_COOKIE}=""' in r.headers["set-cookie"] and "Max-Age=0" in r.headers["set-cookie"]
    )
    # the old cookie, replayed (and on another instance), no longer signs anything in
    api.restart()
    r = api.client.get("/api/v1/session", headers={"Cookie": f"{SESSION_COOKIE}={session_id}"})
    assert r.status_code == 401 and error_of(r)["code"] == "session_ended"


def test_a_session_ends_at_its_expiry(api):
    api.sign_in()
    api.now = T0 + SESSION_TTL - timedelta(seconds=1)
    assert api.client.get("/api/v1/session").status_code == 200
    api.now = T0 + SESSION_TTL
    r = api.client.get("/api/v1/watchlist")
    assert r.status_code == 401 and error_of(r)["code"] == "session_ended"


def test_removing_an_email_from_the_allowlist_ends_its_access_at_once(api):
    api.sign_in("bo-token")
    api.restart(
        allowlist="ana@example.com"
    )  # the allowlist without bo, as after a secret update and a new revision
    r = api.client.get("/api/v1/watchlist")
    assert r.status_code == 403 and error_of(r)["code"] == "forbidden"


@pytest.mark.parametrize(
    "token, status, code",
    [
        ("forged", 401, "invalid_token"),
        ("unverified-token", 403, "forbidden"),
        ("eve-token", 403, "forbidden"),
    ],
)
def test_only_a_valid_verified_allowlisted_token_starts_a_session(api, token, status, code):
    r = api.sign_in(token)
    assert r.status_code == status and error_of(r)["code"] == code
    assert not api.blobs.objects and SESSION_COOKIE not in api.client.cookies


def test_no_cookie_or_a_cookie_that_isnt_a_session_is_a_401(api):
    r = api.client.get("/api/v1/session")
    assert r.status_code == 401 and error_of(r)["code"] == "unauthenticated"
    r = api.client.get("/api/v1/watchlist", headers={"Cookie": f"{SESSION_COOKIE}=not-a-session"})
    assert r.status_code == 401 and error_of(r)["code"] == "session_ended"


def test_an_unreachable_store_is_a_503_not_a_sign_out(api):
    api.sign_in()
    api.restart()  # nothing cached
    api.blobs.down = True
    r = api.client.get("/api/v1/watchlist")
    assert r.status_code == 503 and error_of(r)["code"] == "sign_in_unavailable"
    r = api.sign_in()
    assert r.status_code == 503
    # signing out still clears the cookie when the store can't be written
    assert api.client.delete("/api/v1/session", headers=FROM_APP).status_code == 204


def test_a_bearer_id_token_still_signs_a_script_in_without_a_cookie(api):
    r = api.client.get("/api/v1/watchlist", headers={"Authorization": "Bearer ana-token"})
    assert r.status_code == 200
    r = api.client.put(
        "/api/v1/watchlist",
        json={"ccns": ["145584"]},
        headers={"Authorization": "Bearer ana-token"},
    )
    assert (
        r.status_code == 200
    )  # no cookie, so no cross-site check: a script has no browser to borrow
