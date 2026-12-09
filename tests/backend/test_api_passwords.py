"""Email + password sign-in (backend/app/passwords.py, routers/passwords.py): a link emailed on approval or from
"Forgot password?" sets the password (once, within 24 hours or 1 hour), the password signs in with the same session
cookie as Google, five wrong ones lock the account for 15 minutes, a reset ends the account's other sessions, and no
answer says which emails have an account."""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))
from backend.app import passwords
from backend.app.main import create_app
from backend.app.passwords import Accounts, hash_password, matches, rule_problem
from backend.app.routers import passwords as password_routes
from backend.app.settings import ApiSettings
from test_api_data import contract_fields  # noqa: E402
from test_api_welcome import INBOX, FakeSMTP  # noqa: E402

from precursorintelligence.agents.testing import FakeBlobs

T0 = datetime(2026, 12, 8, 9, 0, tzinfo=UTC)
FROM_APP = {"Origin": "https://testserver"}
SAM = "sam@insurer.com"  # approved
GOOD = "Harbour-light7"
NEW = "Second-tide42"
REAL_SCRYPT = dict(passwords.SCRYPT)  # read before the fixture below makes hashing cheap


@pytest.fixture(autouse=True)
def cheap_scrypt(monkeypatch):
    # the real cost (test_the_real_hash) is ~0.1 s a hash; the flows here hash dozens of times
    monkeypatch.setattr(passwords, "SCRYPT", {"n": 2**4, "r": 8, "p": 1})
    monkeypatch.setattr(passwords, "_DUMMY", {**passwords._DUMMY, "n": 2**4, "p": 1})
    monkeypatch.setattr(
        password_routes, "FORGOT_TAKES_S", 0.0
    )  # test_forgot_always_takes_as_long sets it


class Api:
    """One app over shared fake buckets; each ``browser()`` is a client with its own cookies."""

    def __init__(self, tmp_path: Path) -> None:
        self.blobs, self.accounts = FakeBlobs(), FakeBlobs()
        self.now = T0
        self.app = create_app(
            ApiSettings(
                oauth_client_id="client",
                email_allowlist="ana@example.com",
                frontend_dist=tmp_path / "no-dist",
                password_signin=True,
            ),
            verifier=lambda token: {"email": token, "email_verified": True},
            account_blobs=lambda: self.blobs,
            password_blobs=lambda: self.accounts,
            now=lambda: self.now,
        )
        self.app.state.mail_account, self.app.state.smtp = INBOX, FakeSMTP
        FakeSMTP.sent, FakeSMTP.fail = [], None
        self.app.state.approved.approve(SAM, by="ana@example.com", request="r1")
        self.client = self.browser()

    def browser(self, ip: str = "203.0.113.7") -> TestClient:
        return TestClient(
            self.app, base_url="https://testserver", raise_server_exceptions=False, client=(ip, 5)
        )

    def forgot(self, email: str = SAM, client: TestClient | None = None):
        return (client or self.client).post(
            "/api/v1/password/forgot", json={"email": email}, headers=FROM_APP
        )

    def last_token(self) -> str:
        body = FakeSMTP.sent[-1].messages[-1].get_content()
        (token,) = re.findall(r"#set=(\S+)", body)
        return token

    def set(
        self, token: str, password: str = GOOD, client: TestClient | None = None, email: str = SAM
    ):
        body = {"token": token, "password": password, "email": email}
        return (client or self.client).post("/api/v1/password/set", json=body, headers=FROM_APP)

    def sign_in(self, password: str = GOOD, email: str = SAM, client: TestClient | None = None):
        return (client or self.client).post(
            "/api/v1/session/password",
            json={"email": email, "password": password},
            headers=FROM_APP,
        )

    def who(self, client: TestClient | None = None):
        return (client or self.client).get("/api/v1/session")

    def with_password(self, password: str = GOOD) -> None:
        assert self.forgot().status_code == 202
        assert self.set(self.last_token(), password).status_code == 201
        self.client.cookies.clear()


@pytest.fixture
def api(tmp_path) -> Api:
    return Api(tmp_path)


def error(r) -> tuple[int, str]:
    return r.status_code, r.json()["error"]["code"]


def test_the_rule():
    assert rule_problem("Harbour-light7", SAM) is None
    assert rule_problem("harbour7!", SAM) is None  # lower, digit, symbol: 3 of 4
    for weak in ("Short1!", "alllowercase", "ALLUPPER123", "lowerUPPER", "x" * 129):
        assert rule_problem(weak, SAM), weak
    assert rule_problem("Sam@Insurer.com", SAM) == "Your password can't be or contain your email."
    assert rule_problem("Sam-2024!", SAM)  # the name before the @


def test_the_real_hash(monkeypatch):
    assert REAL_SCRYPT == {"n": 2**15, "r": 8, "p": 3}  # OWASP's scrypt setting, 32 MiB a hash
    monkeypatch.setattr(passwords, "SCRYPT", REAL_SCRYPT)
    record = hash_password(GOOD)
    assert (record["n"], record["r"], record["p"]) == (2**15, 8, 3)
    assert matches(GOOD, record) and not matches(GOOD + "x", record)
    assert GOOD not in json.dumps(record)


def test_forgot_password_sets_a_first_password_and_signs_in(api):
    r = api.forgot()
    assert r.status_code == 202 and r.json() == {"requested": True}
    assert set(r.json()) == contract_fields("PasswordLinkRequested")
    msg = FakeSMTP.sent[-1].messages[-1]
    assert msg["To"] == SAM and msg["Subject"] == "Reset your Precursor Intelligence password"
    assert "works once, for 1 hour" in msg.get_content()
    r = api.set(api.last_token())
    assert r.status_code == 201 and r.json()["email"] == SAM
    assert set(r.json()) == contract_fields("SessionInfo")
    assert api.who().status_code == 200  # signed in
    # the stored account holds a hash, never the password, under a hashed name
    (name,) = api.accounts.objects
    assert name == f"accounts/{Accounts.key(SAM)}.json" and "sam" not in name
    assert GOOD not in api.accounts.objects[name].data.decode()


def test_a_link_works_once(api):
    api.forgot()
    token = api.last_token()
    assert api.set(token).status_code == 201
    assert error(api.set(token, NEW)) == (400, "link_expired")
    api.client.cookies.clear()
    assert api.sign_in(GOOD).status_code == 201 and api.sign_in(NEW).status_code == 401


def test_a_reset_link_lasts_an_hour_and_a_set_link_a_day(api):
    api.forgot()
    token = api.last_token()
    api.now = T0 + timedelta(hours=1)
    assert error(api.set(token)) == (400, "link_expired")
    # the approval's link: 24 hours
    rid = "x"
    token = api.app.state.passwords.new_link("pat@insurer.com", "set")
    api.app.state.approved.approve("pat@insurer.com", by="ana@example.com", request=rid)
    api.now += timedelta(hours=23, minutes=59)
    assert api.set(token, email="pat@insurer.com").status_code == 201
    token = api.app.state.passwords.new_link("lee@insurer.com", "set")
    api.now += timedelta(hours=24)
    assert error(api.set(token, email="lee@insurer.com")) == (400, "link_expired")


def test_a_new_link_replaces_the_old_one(api):
    api.forgot()
    old = api.last_token()
    api.now += timedelta(minutes=15)
    api.forgot()
    assert error(api.set(old)) == (400, "link_expired")
    assert api.set(api.last_token()).status_code == 201


def test_at_most_one_link_per_15_minutes_and_5_a_day(api):
    api.forgot()
    api.now += timedelta(minutes=14)
    api.forgot()
    assert len(FakeSMTP.sent) == 1  # and the first link still works: a flood can't keep killing it
    for _ in range(6):
        api.now += timedelta(minutes=15)
        api.forgot(client=api.browser(ip=str(api.now)))
    assert len(FakeSMTP.sent) == 5  # 09:00 to 10:00 is one day; the sixth waits for tomorrow
    api.now = T0 + timedelta(days=1)
    api.forgot()
    assert len(FakeSMTP.sent) == 6


def test_the_email_must_be_the_one_the_link_was_sent_to(api):
    api.forgot()
    token = api.last_token()
    r = api.set(token, email="someone@else.com")
    assert error(r) == (400, "wrong_email")
    assert api.set(token, email=" SAM@insurer.com ").status_code == 201


def test_a_weak_password_is_refused_and_the_link_still_works(api):
    api.forgot()
    token = api.last_token()
    r = api.set(token, "password")
    assert error(r) == (400, "weak_password") and "3 of" in r.json()["error"]["message"]
    assert api.set(token).status_code == 201


def test_forgot_password_says_the_same_for_an_email_without_access(api):
    for email in ("nobody@insurer.com", SAM):
        r = api.forgot(email, api.browser(ip=email))
        assert (r.status_code, r.json()) == (202, {"requested": True})
    assert [m["To"] for s in FakeSMTP.sent for m in s.messages] == [SAM]
    assert all(
        not n.startswith("accounts/" + Accounts.key("nobody@insurer.com"))
        for n in api.accounts.objects
    )


def test_a_wrong_email_or_password_gets_one_answer(api):
    api.with_password()
    for email, password in ((SAM, "Wrong-pass1"), ("nobody@insurer.com", GOOD)):
        r = api.sign_in(password, email)
        assert error(r) == (401, "wrong_password")
        assert r.json()["error"]["message"].startswith("That email and password don't match.")
    r = api.sign_in(GOOD, "SAM@insurer.com")  # any case
    assert r.status_code == 201 and r.json()["email"] == SAM
    assert "Max-Age" not in r.headers["set-cookie"]


def test_five_wrong_passwords_lock_the_account_for_15_minutes(api):
    api.with_password()
    for _ in range(5):
        assert error(api.sign_in("Wrong-pass1")) == (401, "wrong_password")
    r = api.sign_in(GOOD)
    # even the right one, and with the answer a wrong password gets, so a lock doesn't show the account exists
    assert error(r) == (401, "wrong_password") and "15 minutes" in r.json()["error"]["message"]
    assert r.json() | {"error": {}} == api.sign_in("Wrong-pass1", "nobody@x.com").json() | {
        "error": {}
    }
    api.now += timedelta(minutes=15)
    assert api.sign_in(GOOD).status_code == 201


def test_parallel_guesses_still_get_only_five(api, monkeypatch):
    api.with_password()
    api.accounts.read_delay_s = 0.01  # every guess reads before any writes
    checked = []
    real = passwords.matches
    monkeypatch.setattr(
        passwords, "matches", lambda p, stored: checked.append(stored) or real(p, stored)
    )
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(lambda _: api.sign_in("Wrong-pass1", client=api.browser()), range(10)))
    assert len([c for c in checked if c is not passwords._DUMMY]) == 5
    assert api.sign_in(GOOD).status_code == 401  # locked


def test_a_reset_unlocks_and_ends_the_accounts_other_sessions(api):
    api.with_password()
    laptop, phone = api.browser(), api.browser()
    assert api.sign_in(client=laptop).status_code == 201
    assert api.sign_in(client=phone).status_code == 201
    for _ in range(5):
        api.sign_in("Wrong-pass1")
    api.now += timedelta(minutes=15)
    api.forgot(client=phone)
    assert api.set(api.last_token(), NEW, client=phone).status_code == 201
    assert api.who(laptop).status_code == 401  # someone with the old password is signed out
    assert api.who(phone).status_code == 200  # the reset signed this one in again
    assert api.sign_in(NEW).status_code == 201  # and the lock is gone


def test_sessions_beyond_the_accounts_list_end_at_once(api, monkeypatch):
    monkeypatch.setattr(passwords, "SESSIONS_MAX", 2)
    api.with_password()
    first, second, third = api.browser(), api.browser(), api.browser()
    for b in (first, second, third):
        assert api.sign_in(client=b).status_code == 201
    # the first fell off the list a reset ends, so it ended now
    assert [api.who(b).status_code for b in (first, second, third)] == [401, 200, 200]


def test_a_malformed_token_is_just_an_expired_link(api):
    for token in ("../../sessions/x.y", "G" * 64 + ".secret", "no-dot"):
        assert error(api.set(token)) == (400, "link_expired")


def test_forgot_always_takes_as_long(api, monkeypatch):
    monkeypatch.setattr(password_routes, "FORGOT_TAKES_S", 0.3)
    for email in ("nobody@insurer.com", SAM):
        started = time.monotonic()
        assert api.forgot(email, api.browser(ip=email)).status_code == 202
        assert (
            time.monotonic() - started >= 0.25
        )  # a coarse clock (Windows) can wake a little early


def test_the_limit_counts_the_address_google_appends_not_the_callers(api):
    for n in range(20):
        r = api.client.post(
            "/api/v1/session/password",
            json={"email": "nobody@insurer.com", "password": "Wrong-pass1"},
            headers={**FROM_APP, "X-Forwarded-For": f"10.0.0.{n}, 198.51.100.9"},
        )
        assert r.status_code == 401
    r = api.client.post(
        "/api/v1/session/password",
        json={"email": SAM, "password": GOOD},
        headers={**FROM_APP, "X-Forwarded-For": "10.9.9.9, 198.51.100.9"},
    )
    assert error(r) == (429, "too_many_requests")


def test_a_burst_beyond_the_hashing_slots_is_a_503_not_a_queue(api, monkeypatch):
    # each hash takes 32 MiB, so only HASHES_AT_ONCE run together; here every slot stays taken
    monkeypatch.setattr(passwords, "_hashing", threading.BoundedSemaphore(1))
    monkeypatch.setattr(passwords, "HASH_WAIT_S", 0.01)
    passwords._hashing.acquire()
    assert error(api.sign_in(GOOD)) == (503, "sign_in_busy")


def test_the_sign_in_screen_can_ask_whether_passwords_are_on(api, tmp_path):
    r = api.client.get("/api/v1/session/options")
    assert (r.status_code, r.json()) == (200, {"password": True})
    assert set(r.json()) == contract_fields("SessionOptions")


def test_a_busy_answer_is_never_counted_as_a_wrong_try(api, monkeypatch):
    # Anish's case: five 503s to the right password during a burst must not lock the account
    api.with_password()
    monkeypatch.setattr(passwords, "_hashing", threading.BoundedSemaphore(1))
    monkeypatch.setattr(passwords, "HASH_WAIT_S", 0.01)
    passwords._hashing.acquire()
    for _ in range(passwords.MAX_FAILURES):
        assert error(api.sign_in(GOOD)) == (503, "sign_in_busy")
    passwords._hashing.release()
    assert api.sign_in(GOOD).status_code == 201


def test_off_by_default_nothing_changes(tmp_path):
    # PI_API_PASSWORD_SIGNIN unset: no password paths, and a non-Gmail approval gets the Google email as before
    app = create_app(
        ApiSettings(
            oauth_client_id="c", email_allowlist="ana@example.com", frontend_dist=tmp_path / "x"
        ),
        verifier=lambda token: {"email": token, "email_verified": True},
        account_blobs=FakeBlobs,
        password_blobs=FakeBlobs,
    )
    client = TestClient(app, base_url="https://testserver")
    assert client.get("/api/v1/session/options").json() == {"password": False}
    for path in ("/api/v1/session/password", "/api/v1/password/forgot", "/api/v1/password/set"):
        assert client.post(path, json={}, headers=FROM_APP).status_code == 404, path
    app.state.mail_account, app.state.smtp = INBOX, FakeSMTP
    FakeSMTP.sent = []
    r = client.post("/api/v1/access-requests", json={"email": SAM, "company": "Acme"})
    assert r.status_code == 202
    blobs = app.state.account_blobs
    (name,) = [n for n in blobs.objects if n.startswith("access_requests/")]
    rid = name.removeprefix("access_requests/").removesuffix(".json")
    approve = f"/api/v1/admin/access-requests/{rid}/approve"
    assert (
        client.post(approve, headers={"Authorization": "Bearer ana@example.com"}).status_code == 200
    )
    body = FakeSMTP.sent[0].messages[0].get_content()
    assert f"with this Google account ({SAM})" in body and "#set=" not in body


def test_a_password_needs_the_email_to_still_have_access(api):
    api.with_password()
    api.blobs.objects.pop("access/approved.json")  # the approval is gone
    api.app.state.approved = type(api.app.state.approved)(lambda: api.blobs, lambda: api.now)
    assert error(api.sign_in(GOOD)) == (403, "forbidden")


def test_two_uses_of_one_link_at_once_set_one_password(api):
    api.forgot()
    token = api.last_token()
    other = api.browser()
    api.accounts.before_write = lambda: (
        (api.set(token, NEW, client=other).status_code == 201) or None
    )
    assert error(api.set(token)) == (400, "link_expired")
    api.client.cookies.clear()
    assert api.sign_in(NEW).status_code == 201 and api.sign_in(GOOD).status_code == 401


def test_a_use_whose_answer_was_lost_still_counts(api):
    api.forgot()
    token = api.last_token()
    api.accounts.lose_answers = 1  # the write landed; the library's retry then saw a mismatch
    assert api.set(token).status_code == 201


def test_only_from_the_app_and_limited_per_address(api):
    elsewhere = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}
    for path, body in (
        ("/api/v1/session/password", {"email": SAM, "password": GOOD}),
        ("/api/v1/password/forgot", {"email": SAM}),
        ("/api/v1/password/set", {"token": "x" * 64 + ".y", "password": GOOD, "email": SAM}),
    ):
        assert error(api.client.post(path, json=body, headers=elsewhere)) == (403, "cross_site")
    noisy = api.browser(ip="198.51.100.9")
    for _ in range(20):
        api.sign_in("Wrong-pass1", "nobody@insurer.com", client=noisy)
    assert error(api.sign_in(GOOD, client=noisy)) == (429, "too_many_requests")
    assert api.sign_in("Wrong-pass1", "nobody@insurer.com").status_code == 401  # another address
