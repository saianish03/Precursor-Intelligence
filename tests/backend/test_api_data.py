"""K6: GET /api/v1/status and GET /api/v1/facilities/{ccn}, on a local evidence build. No network."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from backend.app.main import create_app
from backend.app.settings import ApiSettings
from fastapi.testclient import TestClient

from precursorintelligence.agents.evidence_holder import EvidenceHolder
from precursorintelligence.common.io.object_store import LocalObjectStore

sys.path.insert(0, str(Path(__file__).parents[1] / "agents"))  # evidence_fakes

from evidence_fakes import GOLD, PREFIX, VERSION, V, toy_tables, write_evidence  # noqa: E402

ROOT = Path(__file__).parents[2]
MODEL_FIELDS = {
    "model_name": "precursor_y_g12",
    "candidate": "lgbm",
    "scored_at": "2026-10-16T05:00:00Z",
    "stale_refresh": False,
}
OPS = {
    "ops_status": {"v": V, "flags": ["skew:state"], "decision": "HOLD"},
    "ops_evaluation": {
        "selected": "lgbm",
        "candidates": {"lgbm": {"ranking": {"base_rate": 0.256}}},
    },
}


def fake_verifier(token: str) -> dict[str, Any]:
    if token != "good":
        from backend.app.auth import InvalidToken

        raise InvalidToken("bad token")
    return {"email": "ana@example.com", "email_verified": True}


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.store = LocalObjectStore(tmp_path / "bucket", immutable=None)
        self.built = 0

        def holder() -> EvidenceHolder:
            self.built += 1
            return EvidenceHolder(self.store, PREFIX, timeout_s=5, recheck_s=300)

        app = create_app(
            ApiSettings(
                oauth_client_id="client",
                email_allowlist="ana@example.com",
                frontend_dist=tmp_path / "no-dist",
            ),
            verifier=fake_verifier,
            evidence=holder,
        )
        self.client = TestClient(app, raise_server_exceptions=False)

    def write(self, tables=None, *, manifest=MODEL_FIELDS, ops=OPS) -> None:
        write_evidence(self.store, tables, manifest_overrides=manifest, ops=ops)

    def get(self, path: str, token: str = "good"):
        return self.client.get(f"/api/v1{path}", headers={"Authorization": f"Bearer {token}"})


@pytest.fixture
def h(tmp_path) -> Harness:
    return Harness(tmp_path)


def error_of(response) -> dict[str, Any]:
    body = response.json()
    assert set(body) == {"error"}
    return body["error"]


# ----------------------------------------------------------------------------- the frontend's contract


def contract_fields(name: str) -> set[str]:
    """Every property of a schema in frontend/src/api/openapi.yaml, following allOf and $ref."""
    schemas = yaml.safe_load((ROOT / "frontend/src/api/openapi.yaml").read_text())["components"][
        "schemas"
    ]

    def fields(schema: dict[str, Any]) -> set[str]:
        if "$ref" in schema:
            return fields(schemas[schema["$ref"].rsplit("/", 1)[1]])
        out = set(schema.get("properties", {}))
        for part in schema.get("allOf", []):
            out |= fields(part)
        return out

    return fields(schemas[name])


def test_status_answers_with_every_field_the_frontend_expects(h):
    h.write()
    r = h.get("/status")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == contract_fields("Status")
    assert body == {
        "v": V,
        "score_month": f"{V}-01",
        "model_version": VERSION,
        "gold_run_id": GOLD,
        **MODEL_FIELDS,
        "gold_verified": True,
        "n_facilities": 4,
        "flags": ["skew:state"],
        "decision": "HOLD",
        "base_rate": 0.256,
    }


def test_the_profile_answers_with_every_field_the_frontend_expects(h):
    h.write()
    body = h.get("/facilities/015009").json()
    assert set(body) == contract_fields("FacilityProfile")
    assert set(body["facility"]) == contract_fields("FacilityRow") | {"address", "zip"}
    assert set(body["chain"]) == contract_fields("Chain")
    for key, schema in (("reasons", "Reason"), ("citations", "Citation"), ("penalties", "Penalty")):
        assert all(set(item) == contract_fields(schema) for item in body[key]), key


# ----------------------------------------------------------------------------- GET /status


def test_status_without_a_monitor_status_has_no_flags_or_decision(h):
    h.write(ops={"ops_evaluation": OPS["ops_evaluation"]})
    body = h.get("/status").json()
    assert (body["flags"], body["decision"]) == ([], None)


@pytest.mark.parametrize(
    ("manifest", "ops"), [({}, OPS), (MODEL_FIELDS, {"ops_status": OPS["ops_status"]})]
)
def test_a_build_without_the_model_fields_or_the_evaluation_is_a_503_until_rebuilt(
    h, manifest, ops
):
    h.write(manifest=manifest, ops=ops)
    r = h.get("/status")
    assert r.status_code == 503
    assert error_of(r)["code"] == "evidence_outdated"


# ----------------------------------------------------------------------------- GET /facilities/{ccn}


def test_the_profile_carries_the_records_the_agents_cite(h):
    h.write()
    body = h.get("/facilities/015009").json()
    assert body["data_as_of"] == {
        "v": V,
        "score_month": f"{V}-01",
        "model_version": VERSION,
        "gold_run_id": GOLD,
    }
    assert body["facility"] == {
        "ccn": "015009",
        "name": "Oak Grove Care",
        "city": "MOBILE",
        "state": "AL",
        "chain_id": "C1",
        "chain_name": "Chain One",
        "beds": 120.0,
        "p": 0.42,
        "risk_percentile": 100.0,
        "risk_decile": 1,
        "address": "1 Oak St",
        "zip": "36601",
    }
    assert body["score"]["evidence_id"] == f"score:015009:{V}"
    assert [r["evidence_id"] for r in body["reasons"]] == [
        f"reason:015009:{V}:raises:1",
        f"reason:015009:{V}:raises:2",
        f"reason:015009:{V}:lowers:1",
    ]
    assert [c["survey_date"] for c in body["citations"]] == [
        "2026-01-20",
        "2025-03-04",
    ]  # newest first
    assert [p["evidence_id"] for p in body["penalties"]] == [
        "penalty:015009:2025-09-01:payment_denial:1",
        "penalty:015009:2025-05-01:fine:1",
        "penalty:015009:2025-05-01:fine:2",
    ]
    assert body["chain"]["evidence_id"] == f"chain:C1:{V}"
    assert body["chain"]["chain_name"] == "Chain One"


def test_an_independent_facility_has_no_chain_and_no_records_is_empty_lists(h):
    h.write()
    body = h.get("/facilities/01A193").json()
    assert body["chain"]["chain_id"] == "C1"
    body = h.get("/facilities/450123").json()
    assert body["chain"] is None
    assert body["reasons"] == [] and body["penalties"] == []


def test_a_facility_missing_from_the_vintages_identity_has_no_name(h):
    h.write()
    facility = h.get("/facilities/450124").json()["facility"]
    assert (facility["name"], facility["address"], facility["beds"]) == (None, None, None)


def test_a_build_from_before_the_facilities_table_serves_profiles_without_names(h):
    tables = toy_tables()
    del tables["facilities"]
    h.write(tables)
    r = h.get("/facilities/015009")
    assert r.status_code == 200
    assert r.json()["facility"]["name"] is None
    assert r.json()["chain"]["chain_name"] is None


def test_an_unscored_ccn_is_a_404(h):
    h.write()
    r = h.get("/facilities/999999")
    assert r.status_code == 404
    assert error_of(r)["code"] == "not_found"


@pytest.mark.parametrize("ccn", ["01500", "015009X", "01a193", "0150-9", " 015009"])
def test_a_malformed_ccn_is_a_400(h, ccn):
    h.write()
    r = h.get(f"/facilities/{ccn}")
    assert r.status_code == 400
    assert error_of(r)["code"] == "invalid_request"


# ----------------------------------------------------------------------------- sign-in and the evidence


@pytest.mark.parametrize("path", ["/status", "/facilities/015009"])
def test_the_data_endpoints_need_sign_in(h, path):
    h.write()
    assert h.get(path, token="bad").status_code == 401
    assert h.built == 0  # refused before the evidence is opened


def test_when_the_evidence_cant_be_opened_it_is_a_503_that_says_nothing_of_why(h, caplog):
    r = h.get("/status")  # nothing written: no _current.json
    assert r.status_code == 503
    err = error_of(r)
    assert err["code"] == "evidence_unavailable"
    assert "_current.json" not in err["message"] and PREFIX not in err["message"]
    assert "evidence couldn't be opened" in caplog.text


def test_the_evidence_is_opened_once_on_first_use(h):
    h.write()
    assert h.built == 0
    for path in ("/status", "/facilities/015009", "/status"):
        assert h.get(path).status_code == 200
    assert h.built == 1


def test_the_app_lists_both_endpoints_in_its_openapi_document(tmp_path):
    app = create_app(
        ApiSettings(
            oauth_client_id="c", email_allowlist="a@b.c", frontend_dist=tmp_path, docs=True
        ),
        verifier=fake_verifier,
    )
    paths = TestClient(app).get("/api/v1/openapi.json").json()["paths"]
    assert {"/api/v1/status", "/api/v1/facilities/{ccn}"} <= set(paths)
    assert paths["/api/v1/facilities/{ccn}"]["get"]["security"] == [
        {"GoogleIdToken": []},
        {"SessionCookie": []},
    ]


def test_the_evidence_comes_from_the_object_store_of_pi_api_env(monkeypatch):
    from backend.app.evidence import object_store

    from precursorintelligence.common.config import load_object_store_cfg
    from precursorintelligence.common.io.object_store import LocalObjectStore

    monkeypatch.delenv(
        "PI_DATABASE_URL", raising=False
    )  # prod's metadata store isn't needed to read the bucket
    monkeypatch.delenv("PI_BUCKET_URI", raising=False)
    assert isinstance(object_store("dev"), LocalObjectStore)
    prod = load_object_store_cfg(
        "prod"
    )  # building the gcsfs store would look for Google credentials
    assert (prod.kind, prod.root) == ("gcs", "gs://precursor-intel-mlops-data")
