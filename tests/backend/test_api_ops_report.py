"""K5: GET /api/v1/ops/report, Agent 3 through the app's LLM path: sign-in, the daily cap (429), a 503 only when the
build has none of the ops files, and every field the frontend's OpsReport expects. On a local evidence build and the
scripted chat model: no network, no paid call."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from backend.app.main import create_app
from backend.app.settings import ApiSettings
from fastapi.testclient import TestClient

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.evidence_holder import EvidenceHolder
from precursorintelligence.agents.logline import JsonLogHooks
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.model_ops import CHECK_SECTION, OPS_CAVEAT
from precursorintelligence.agents.runner import Runtime
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel, Step, answer
from precursorintelligence.common.io.object_store import LocalObjectStore

sys.path.insert(0, str(Path(__file__).parents[1] / "agents"))  # evidence_fakes, ops_fakes

from evidence_fakes import GOLD, PREFIX, VERSION, V, write_evidence  # noqa: E402
from ops_fakes import ops  # noqa: E402

ROOT = Path(__file__).parents[2]
NOW = datetime(2026, 11, 29, 23, 0, 0, tzinfo=UTC)  # an hour before the counter's UTC day ends
IDS = [f"ops:{k}:{V}" for k in ("status", "gates", "card", "drift")]
PATH = "/api/v1/ops/report"


def good() -> Step:
    return answer(
        summary=(
            "Version 3 is the champion, 3 months old. The monitor's last decision was SCORE; on its gates 2 passed "
            "and 1 was skipped, and the PR-AUC on its test months was 0.47. The monitor flagged no drift."
        ),
        sections=[
            {
                "title": CHECK_SECTION,
                "body": "Check that skipping gate G5 was expected for a first champion.",
                "evidence_ids": IDS,
            }
        ],
        evidence_ids=IDS,
    )


def advice() -> Step:
    return answer(
        summary="Version 3 is the champion, 3 months old. You should retrain the model.",
        sections=[{"title": CHECK_SECTION, "body": "Retrain the model now.", "evidence_ids": IDS}],
        evidence_ids=IDS,
    )


class Harness:
    def __init__(self, tmp_path: Path, *steps: Step, run_cap: int = 5) -> None:
        self.store = LocalObjectStore(tmp_path / "bucket", immutable=None)
        self.model = ScriptedChatModel(steps={"*": list(steps)})
        self.lines: list[dict[str, Any]] = []
        settings = load_agents_settings()
        settings.model.structured_output_method = "function_calling"

        def runtime() -> Runtime:
            return Runtime(
                settings=settings,
                model=ModelPair(primary=self.model, primary_id=settings.model.primary),
                cache=InMemoryAnswerCache(),
                counter=InMemoryDailyCounter(run_cap=run_cap, spend_stop_usd=2.0),
                hooks=JsonLogHooks(write=lambda text: self.lines.append(json.loads(text))),
                today=lambda: date(2026, 11, 29),
            )

        app = create_app(
            ApiSettings(
                oauth_client_id="client",
                email_allowlist="ana@example.com",
                frontend_dist=tmp_path / "no-dist",
                docs=True,
            ),
            verifier=fake_verifier,
            runtime_factory=runtime,
            evidence=lambda: EvidenceHolder(self.store, PREFIX, timeout_s=5, recheck_s=300),
            now=lambda: NOW,
        )
        self.client = TestClient(app, raise_server_exceptions=False)

    def write(self, **changes: Any) -> None:
        write_evidence(self.store, ops=ops(**changes))

    def get(self, token: str | None = "good"):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.client.get(PATH, headers=headers)


def fake_verifier(token: str) -> dict[str, Any]:
    from backend.app.auth import InvalidToken

    if token == "good":
        return {"email": "ana@example.com", "email_verified": True}
    if token == "stranger":
        return {"email": "eve@example.com", "email_verified": True}
    raise InvalidToken("bad token")


def error_of(response) -> dict[str, Any]:
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]
    return body["error"]


def contract_fields(name: str) -> set[str]:
    schemas = yaml.safe_load((ROOT / "frontend/src/api/openapi.yaml").read_text())["components"][
        "schemas"
    ]
    return set(schemas[name]["properties"])


# ----------------------------------------------------------------------------- the answer


def test_the_report_has_every_field_the_frontend_expects(tmp_path):
    h = Harness(tmp_path, good())
    h.write()
    r = h.get()
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == contract_fields("OpsReport")
    assert body["data_as_of"] == {
        "v": V,
        "score_month": f"{V}-01",
        "model_version": VERSION,
        "gold_run_id": GOLD,
    }
    assert body["champion"] == {
        "version": 3,
        "age_months": 3,
        "registered_v": "2026-07",
        "evidence_id": IDS[0],
    }
    assert body["last_decision"]["decision"] == "SCORE"
    assert [(g["gate"], g["status"]) for g in body["gates"]] == [
        ("G1", "pass"),
        ("G2", "pass"),
        ("G5", "skip"),
    ]
    assert body["drift"]["checked"] is True and body["missing"] == []
    assert (body["fallback"], body["caveat"]) == (False, OPS_CAVEAT)
    assert body["sections"][0]["title"] == CHECK_SECTION
    assert len(h.model.calls) == 1
    run = h.lines[-1]
    assert run["event"] == "agent_run" and run["agent"] == "model_ops"
    assert run["request_id"] == r.headers["X-Request-ID"]


def test_a_repeated_request_is_a_cache_hit_with_no_model_call(tmp_path):
    h = Harness(tmp_path, good())
    h.write()
    assert h.get().status_code == 200
    assert h.get().status_code == 200
    assert len(h.model.calls) == 1


def test_advice_twice_gives_the_fallback_report(tmp_path):
    h = Harness(tmp_path, advice(), advice())
    h.write()
    r = h.get()
    assert r.status_code == 200
    body = r.json()
    assert body["fallback"] is True
    assert "retrain" not in (body["summary"] + body["sections"][0]["body"]).lower()


def test_some_missing_ops_files_still_answer_and_say_which(tmp_path):
    h = Harness(tmp_path, advice(), advice())  # sent back twice: the fallback answers
    h.write(ops_status=None, ops_evaluation=None)
    r = h.get()
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["missing"] == ["status", "evaluation"]
    assert body["drift"]["checked"] is False
    assert "drift weren't checked" in body["summary"]


# ----------------------------------------------------------------------------- the errors


def test_no_ops_files_at_all_is_a_503_before_any_run(tmp_path):
    h = Harness(tmp_path, good(), run_cap=1)
    h.write(ops_status=None, ops_gates=None, ops_evaluation=None)
    r = h.get()
    assert r.status_code == 503
    assert error_of(r)["code"] == "evidence_outdated"
    assert h.model.calls == [] and h.lines == []  # no run, so nothing counted against the cap


def test_no_evidence_at_all_is_a_503(tmp_path):
    h = Harness(tmp_path, good())  # nothing written
    r = h.get()
    assert r.status_code == 503 and error_of(r)["code"] == "evidence_unavailable"


def test_over_the_daily_cap_is_a_429_with_retry_after(tmp_path):
    h = Harness(tmp_path, good(), run_cap=0)
    h.write()
    r = h.get()
    assert r.status_code == 429
    error = error_of(r)
    assert error["code"] == "daily_cap" and error["retry_after_s"] == 3600
    assert r.headers["Retry-After"] == "3600"
    assert h.model.calls == []


@pytest.mark.parametrize(("token", "status"), [(None, 401), ("bad", 401), ("stranger", 403)])
def test_sign_in_is_needed_and_a_refused_request_makes_no_model_call(tmp_path, token, status):
    h = Harness(tmp_path, good())
    h.write()
    r = h.get(token)
    assert r.status_code == status
    assert h.model.calls == []


def test_the_openapi_document_declares_the_cap_and_sign_in(tmp_path):
    h = Harness(tmp_path)
    doc = h.client.get("/api/v1/openapi.json").json()
    op = doc["paths"][PATH]["get"]
    assert {"401", "403", "429", "503"} <= set(op["responses"])
    assert op["security"] == [{"GoogleIdToken": []}, {"SessionCookie": []}]
    shown = doc["components"]["schemas"]["OpsReportBody"]["properties"]
    assert set(shown) == contract_fields("OpsReport")
