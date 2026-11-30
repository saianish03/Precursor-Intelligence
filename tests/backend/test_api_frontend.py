"""Serving the built React app (docs/adr/0001-ui-hosting-and-auth.md decision 1), from a temporary dist/."""

from __future__ import annotations

import pytest
from backend.app.main import create_app
from backend.app.settings import ApiSettings
from fastapi.testclient import TestClient


def _app(dist) -> TestClient:
    settings = ApiSettings(
        oauth_client_id="client", email_allowlist="ana@example.com", frontend_dist=dist
    )
    return TestClient(create_app(settings, verifier=lambda token: {}))


@pytest.fixture
def client(tmp_path) -> TestClient:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
    (dist / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    (dist / "assets" / "index-abc123.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside dist", encoding="utf-8")
    return _app(dist)


def test_the_app_is_served_with_no_sign_in_and_index_html_is_never_cached(client):
    r = client.get("/")
    assert r.status_code == 200 and "id=root" in r.text
    assert r.headers["Cache-Control"] == "no-cache"


def test_the_apps_own_routes_load_index_html_on_a_refresh(client):
    r = client.get("/facilities/145584")
    assert r.status_code == 200 and "id=root" in r.text and r.headers["Cache-Control"] == "no-cache"


def test_hashed_assets_are_cached_for_a_year(client):
    r = client.get("/assets/index-abc123.js")
    assert (
        r.status_code == 200 and r.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    )
    assert client.get("/assets/missing.js").status_code == 404


def test_a_top_level_file_is_served(client):
    r = client.get("/favicon.svg")
    assert r.status_code == 200 and r.text == "<svg/>"


def test_nothing_outside_dist_is_served(client):
    r = client.get("/..%2Fsecret.txt")
    assert "outside dist" not in r.text


def test_an_unknown_api_path_stays_a_404_not_the_app(client):
    r = client.get("/api/v1/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert client.get("/api").status_code == 404


def test_without_dist_only_the_api_runs(tmp_path):
    c = _app(tmp_path / "missing")
    assert c.get("/api/v1/health").status_code == 200
    r = c.get("/facilities/145584")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
