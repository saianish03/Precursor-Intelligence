"""The watchlist (GET/PUT /api/v1/watchlist) and the open access request (POST /api/v1/access-requests): stored in
the agents bucket (a fake here), each user's own list, when it would expire, the hourly limits and the log line."""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))
from backend.app.auth import InvalidToken
from backend.app.main import create_app
from backend.app.routers.accounts import ACCESS_REQUESTS_PER_HOUR, ACCESS_REQUESTS_PER_IP
from backend.app.schemas.accounts import KEEP_DAYS
from backend.app.settings import ApiSettings
from test_api_data import ROOT, contract_fields, error_of  # noqa: E402

from precursorintelligence.agents.testing import FakeBlobs

USERS = {"ana": "ana@example.com", "bo": "bo@example.com"}
T0 = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


def verifier(token: str) -> dict[str, object]:
    if token not in USERS:
        raise InvalidToken("bad token")
    return {"email": USERS[token], "email_verified": True}


class Api:
    def __init__(self, tmp_path: Path) -> None:
        self.blobs = FakeBlobs()
        self.now = T0
        self.app = create_app(
            ApiSettings(
                oauth_client_id="client",
                email_allowlist=",".join(USERS.values()),
                frontend_dist=tmp_path / "no-dist",
            ),
            verifier=verifier,
            account_blobs=lambda: self.blobs,
            now=lambda: self.now,
        )
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def get(self, who: str = "ana"):
        return self.client.get("/api/v1/watchlist", headers={"Authorization": f"Bearer {who}"})

    def put(self, ccns: list[str], who: str = "ana"):
        return self.client.put(
            "/api/v1/watchlist", json={"ccns": ccns}, headers={"Authorization": f"Bearer {who}"}
        )

    def ask(
        self, ip: str = "203.0.113.7", email: str = "sam@insurer.com", company: str = "Acme Mutual"
    ):
        """An access request from the client address ``ip`` (what uvicorn reports as request.client)."""
        client = TestClient(self.app, raise_server_exceptions=False, client=(ip, 50000))
        return client.post("/api/v1/access-requests", json={"email": email, "company": company})


@pytest.fixture
def api(tmp_path) -> Api:
    return Api(tmp_path)


def test_the_watchlist_needs_sign_in(api):
    assert api.client.get("/api/v1/watchlist").status_code == 401
    assert api.client.put("/api/v1/watchlist", json={"ccns": []}).status_code == 401


def test_a_saved_watchlist_comes_back_with_when_it_would_expire(api):
    assert api.get().json() == {"ccns": [], "saved_at": None, "expires_at": None}
    saved = api.put(["145584", "14e169", "145584", "145427"]).json()
    # upper-cased, newest first, a repeat once
    assert saved["ccns"] == ["145584", "14E169", "145427"]
    assert set(saved) == contract_fields("Watchlist")
    assert datetime.fromisoformat(saved["saved_at"]) == T0
    assert datetime.fromisoformat(saved["expires_at"]) == T0 + timedelta(days=KEEP_DAYS)
    assert api.get().json() == saved
    # one object per user, named by a hash: no email in a name
    (name,) = api.blobs.objects
    assert re.fullmatch(r"watchlists/[0-9a-f]{64}\.json", name) and "ana" not in name


def test_each_user_has_their_own_list(api):
    api.put(["145584"], who="ana")
    api.put(["145427", "145337"], who="bo")
    assert api.get("ana").json()["ccns"] == ["145584"]
    assert api.get("bo").json()["ccns"] == ["145427", "145337"]


def test_saving_the_same_list_again_starts_its_days_again(api):
    # the app saves the list once a day when the user visits, so it lasts KEEP_DAYS after the last visit
    api.put(["145584"])
    api.now = T0 + timedelta(days=30)
    again = api.put(api.get().json()["ccns"]).json()
    assert again["ccns"] == ["145584"]
    assert datetime.fromisoformat(again["expires_at"]) == api.now + timedelta(days=KEEP_DAYS)


def test_a_list_the_bucket_deleted_reads_as_empty(api):
    api.put(["145584"])
    api.blobs.objects.clear()  # the lifecycle rule ran
    assert api.get().json() == {"ccns": [], "saved_at": None, "expires_at": None}


@pytest.mark.parametrize(
    "ccns", [["14558"], ["145584x"], ["14-584"], [f"{i:06d}" for i in range(101)]]
)
def test_a_malformed_ccn_or_too_many_is_a_400(api, ccns):
    r = api.put(ccns)
    assert r.status_code == 400 and error_of(r)["code"] == "invalid_request"
    assert not api.blobs.objects


def test_an_unreachable_bucket_is_a_503(api):
    api.blobs.down = True
    for r in (api.get(), api.put(["145584"])):
        assert r.status_code == 503 and error_of(r)["code"] == "storage_unavailable"


# ----------------------------------------------------------------------------- access requests


def test_an_access_request_needs_no_sign_in_is_stored_and_logged_without_the_email(api, capsys):
    capsys.readouterr()
    r = api.ask(email="  sam@insurer.com ", company=" Acme Mutual ")
    assert r.status_code == 202 and r.json() == {"received": True}
    assert set(r.json()) == contract_fields("AccessRequestReceived")
    (name,) = api.blobs.objects
    assert name.startswith("access_requests/20261205T120000Z-")
    assert json.loads(api.blobs.objects[name].data) == {
        "email": "sam@insurer.com",
        "company": "Acme Mutual",
        "received_at": T0.isoformat(),
        "site": "https://precursor.site",  # testserver isn't one of the app's hosts
    }
    # the line the alert counts: the object's name, never the email
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    (line,) = [x for x in lines if x.get("event") == "access_request_received"]
    assert line["object"] == name and line["severity"] == "NOTICE"
    assert "sam@insurer.com" not in json.dumps(line)


@pytest.mark.parametrize(
    "email, company",
    [("not-an-email", "Acme"), ("sam@insurer.com", "  "), ("a@b.c" + "x" * 260, "Acme")],
)
def test_a_malformed_access_request_is_a_400(api, email, company):
    r = api.ask(email=email, company=company)
    assert r.status_code == 400 and not api.blobs.objects


def test_one_address_is_stopped_at_its_hourly_limit_and_others_are_not(api):
    for _ in range(ACCESS_REQUESTS_PER_IP):
        assert api.ask(ip="198.51.100.1").status_code == 202
    r = api.ask(ip="198.51.100.1")
    assert r.status_code == 429 and error_of(r)["retry_after_s"] == 3601
    assert api.ask(ip="198.51.100.2").status_code == 202  # another address isn't
    api.now = T0 + timedelta(hours=1)
    assert api.ask(ip="198.51.100.1").status_code == 202


def test_all_access_requests_stop_at_the_instances_hourly_limit(api):
    for i in range(ACCESS_REQUESTS_PER_HOUR):
        assert api.ask(ip=f"192.0.2.{i}").status_code == 202
    r = api.ask(ip="192.0.2.250")  # a new address, but the instance's limit is reached
    assert r.status_code == 429 and error_of(r)["retry_after_s"] == 3601
    api.now = T0 + timedelta(hours=1)
    assert api.ask(ip="192.0.2.250").status_code == 202


def test_the_expiry_matches_the_buckets_lifecycle_and_the_alert_reads_the_logged_event():
    # the watchlist's expiry is the agents bucket's own deletion rule (L2)
    tf = (ROOT / "infra/terraform/envs/prod/main.tf").read_text()
    block = tf[tf.index('module "agents_cache_bucket"') :]
    days = re.search(r"delete_after_days\s*=\s*(\d+)", block[: block.index("\n}")])
    assert days is not None and int(days[1]) == KEEP_DAYS
    # the access-request alert counts the event the endpoint logs
    obs = (ROOT / "infra/terraform/envs/prod/observability.tf").read_text()
    assert 'jsonPayload.event=\\"access_request_received\\"' in obs
