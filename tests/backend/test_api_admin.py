"""The team's page for access requests (GET /api/v1/admin/access-requests, POST .../{id}/approve) and the approved
list (backend/app/approvals.py): only the team may open it, an approved email may sign in at once, other instances
see an approval within a minute, and the list is saved again before the bucket's 45 days run out."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))
from backend.app.approvals import APPROVED, CACHE_FOR, REFRESH_AFTER, ApprovedEmails
from backend.app.auth import InvalidToken
from backend.app.main import create_app
from backend.app.settings import ApiSettings
from test_api_data import contract_fields, error_of  # noqa: E402

from precursorintelligence.agents.gcs import BlobUnavailable
from precursorintelligence.agents.testing import FakeBlobs

TEAM = {"ana": "ana@example.com", "bo": "bo@example.com"}
OTHERS = {"sam": "Sam@Insurer.com", "kim": "kim@broker.com"}
T0 = datetime(2026, 12, 7, 1, 0, tzinfo=UTC)


def verifier(token: str) -> dict[str, object]:
    users = TEAM | OTHERS
    if token not in users:
        raise InvalidToken("bad token")
    return {"email": users[token], "email_verified": True}


class Api:
    def __init__(self, tmp_path: Path, blobs: FakeBlobs | None = None) -> None:
        self.blobs = blobs if blobs is not None else FakeBlobs()
        self.now = T0
        self.app = create_app(
            ApiSettings(
                oauth_client_id="client",
                email_allowlist=",".join(TEAM.values()),
                frontend_dist=tmp_path / "no-dist",
            ),
            verifier=verifier,
            account_blobs=lambda: self.blobs,
            now=lambda: self.now,
        )
        self.client = TestClient(
            self.app, base_url="https://testserver", raise_server_exceptions=False
        )

    def ask(self, email: str, company: str = "Acme Mutual", ip: str = "203.0.113.7") -> str:
        client = TestClient(self.app, raise_server_exceptions=False, client=(ip, 50000))
        r = client.post("/api/v1/access-requests", json={"email": email, "company": company})
        assert r.status_code == 202
        (name,) = [n for n in self.blobs.objects if n.startswith("access_requests/")][-1:]
        return name.removeprefix("access_requests/").removesuffix(".json")

    def requests(self, who: str = "ana"):
        return self.client.get(
            "/api/v1/admin/access-requests", headers={"Authorization": f"Bearer {who}"}
        )

    def approve(self, request_id: str, who: str = "ana"):
        return self.client.post(
            f"/api/v1/admin/access-requests/{request_id}/approve",
            headers={"Authorization": f"Bearer {who}"},
        )

    def watchlist(self, who: str):
        return self.client.get("/api/v1/watchlist", headers={"Authorization": f"Bearer {who}"})


@pytest.fixture
def api(tmp_path) -> Api:
    return Api(tmp_path)


def test_the_page_needs_sign_in_and_the_team(api):
    rid = api.ask("sam@insurer.com")
    assert api.client.get("/api/v1/admin/access-requests").status_code == 401
    assert api.client.post(f"/api/v1/admin/access-requests/{rid}/approve").status_code == 401
    # someone outside the team can't even sign in yet
    assert api.requests("sam").status_code == 403
    # an approved user may sign in, but not approve others
    assert api.approve(rid).status_code == 200
    r = api.requests("sam")
    assert r.status_code == 403 and error_of(r)["code"] == "team_only"
    other = api.ask("kim@broker.com", ip="203.0.113.8")
    assert api.approve(other, who="sam").status_code == 403
    assert api.watchlist("kim").status_code == 403


def test_the_team_sees_the_requests_newest_first(api):
    first = api.ask("Sam@Insurer.com", "Acme Mutual")
    api.now = T0 + timedelta(minutes=5)
    second = api.ask("kim@broker.com", "Broker LLC", ip="203.0.113.8")
    api.now = T0 + timedelta(minutes=6)
    api.ask("bo@example.com", "Team", ip="203.0.113.9")  # already on the allowlist
    r = api.requests()
    assert r.status_code == 200
    body = r.json()
    assert set(body) == contract_fields("AccessRequestList")
    items = body["requests"]
    assert [i["email"] for i in items] == ["bo@example.com", "kim@broker.com", "sam@insurer.com"]
    assert set(items[0]) == contract_fields("AccessRequestItem")
    assert [i["approved"] for i in items] == [True, False, False]
    assert items[1]["id"] == second and items[2]["id"] == first
    assert items[1]["company"] == "Broker LLC"
    assert datetime.fromisoformat(items[2]["received_at"]) == T0


def test_approving_lets_the_email_sign_in_at_once(api):
    rid = api.ask("Sam@Insurer.com")
    assert api.watchlist("sam").status_code == 403
    r = api.approve(rid)
    assert r.status_code == 200
    assert r.json()["approved"] is True and r.json()["email"] == "sam@insurer.com"
    assert set(r.json()) == contract_fields("ApprovedAccessRequest")
    assert api.watchlist("sam").status_code == 200  # the email's case doesn't matter
    stored = json.loads(api.blobs.objects[APPROVED].data)
    assert stored["emails"]["sam@insurer.com"]["approved_by"] == "ana@example.com"
    assert stored["emails"]["sam@insurer.com"]["request"] == rid
    assert [i["approved"] for i in api.requests().json()["requests"]] == [True]


def test_approving_twice_keeps_the_first_approval(api):
    rid = api.ask("sam@insurer.com")
    api.approve(rid)
    api.now = T0 + timedelta(hours=1)
    assert api.approve(rid, who="bo").status_code == 200
    stored = json.loads(api.blobs.objects[APPROVED].data)
    assert stored["emails"]["sam@insurer.com"]["approved_by"] == "ana@example.com"
    assert stored["emails"]["sam@insurer.com"]["approved_at"] == T0.isoformat()


@pytest.mark.parametrize("rid", ["20261207T010000Z-0000000z", "nope", "..%2Fsessions%2Fx"])
def test_an_unknown_or_malformed_id(api, rid):
    r = api.approve(rid)
    assert r.status_code in (400, 404)
    assert APPROVED not in api.blobs.objects


def test_an_unknown_request_is_a_404(api):
    r = api.approve("20261207T010000Z-00000000")
    assert r.status_code == 404 and error_of(r)["code"] == "not_found"


def test_the_session_says_whether_the_user_is_on_the_team(api):
    rid = api.ask("sam@insurer.com")
    api.approve(rid)
    for who, team in (("ana", True), ("sam", False)):
        r = api.client.post(
            "/api/v1/session",
            json={"credential": who},
            headers={"Origin": "https://testserver"},
        )
        assert r.status_code == 201, r.text
        assert r.json()["team"] is team
        assert api.client.get("/api/v1/session").json()["team"] is team
        api.client.cookies.clear()


def test_another_instance_sees_an_approval_within_a_minute(tmp_path):
    shared = FakeBlobs()
    one, two = Api(tmp_path, shared), Api(tmp_path, shared)
    rid = one.ask("sam@insurer.com")
    assert two.watchlist("sam").status_code == 403  # two now holds the list without sam
    assert one.approve(rid).status_code == 200
    assert one.watchlist("sam").status_code == 200  # at once where it was approved
    two.now = T0 + CACHE_FOR - timedelta(seconds=1)
    assert two.watchlist("sam").status_code == 403
    two.now = T0 + CACHE_FOR
    assert two.watchlist("sam").status_code == 200


def test_two_approvals_at_once_both_land():
    blobs = FakeBlobs()
    store = ApprovedEmails(lambda: blobs, lambda: T0)
    other = ApprovedEmails(lambda: blobs, lambda: T0)
    blobs.before_write = lambda: other.approve("kim@broker.com", by="bo@example.com", request="r2")
    store.approve("sam@insurer.com", by="ana@example.com", request="r1")
    assert blobs.mismatches == 1
    assert set(json.loads(blobs.objects[APPROVED].data)["emails"]) == {
        "sam@insurer.com",
        "kim@broker.com",
    }


def test_an_old_list_is_saved_again_before_the_bucket_deletes_it():
    blobs = FakeBlobs()
    clock = {"now": T0}
    store = ApprovedEmails(lambda: blobs, lambda: clock["now"])
    store.approve("sam@insurer.com", by="ana@example.com", request="r1")
    generation = blobs.objects[APPROVED].generation
    clock["now"] = T0 + timedelta(days=1)
    assert store.contains("sam@insurer.com")
    assert blobs.objects[APPROVED].generation == generation  # not yet
    clock["now"] = T0 + REFRESH_AFTER + timedelta(minutes=1)
    assert store.contains("SAM@insurer.com")
    assert blobs.objects[APPROVED].generation != generation
    saved_at = json.loads(blobs.objects[APPROVED].data)["saved_at"]
    assert datetime.fromisoformat(saved_at) == clock["now"]


def test_a_bucket_outage_is_a_503_for_others_but_not_for_the_team(api):
    rid = api.ask("sam@insurer.com")
    api.approve(rid)
    api.now = T0 + CACHE_FOR  # this instance's copy is too old to use
    api.blobs.down = True
    assert api.watchlist("sam").status_code == 503
    # the team's sign-in never reads the bucket (their watchlist does, so a 503 here is the watchlist's)
    r = api.requests()
    assert r.status_code == 503 and error_of(r)["code"] == "storage_unavailable"


def test_a_failed_re_save_keeps_the_user_signed_in():
    # the read worked, so an outage on the weekly re-save mustn't turn an approved user away; the next read tries again
    blobs = FakeBlobs()
    clock = {"now": T0}
    store = ApprovedEmails(lambda: blobs, lambda: clock["now"])
    store.approve("sam@insurer.com", by="ana@example.com", request="r1")
    generation = blobs.objects[APPROVED].generation

    def refuse(*_args: object, **_kwargs: object) -> int:
        raise BlobUnavailable("gs://fake: no write")

    clock["now"] = T0 + REFRESH_AFTER + timedelta(minutes=1)
    write, blobs.write = blobs.write, refuse  # type: ignore[method-assign]
    assert store.contains("sam@insurer.com")
    assert blobs.objects[APPROVED].generation == generation
    blobs.write = write  # type: ignore[method-assign]
    clock["now"] += CACHE_FOR
    assert store.contains("sam@insurer.com")
    assert blobs.objects[APPROVED].generation != generation
