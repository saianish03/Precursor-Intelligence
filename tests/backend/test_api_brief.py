"""K3: POST /api/v1/facilities/{ccn}/brief, Agent 1 on the scripted chat model over a local evidence build. No network,
no paid model."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from backend.app.main import create_app
from backend.app.schemas.agents import BriefRequest
from backend.app.settings import ApiSettings
from fastapi.testclient import TestClient

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.evidence_holder import EvidenceHolder
from precursorintelligence.agents.logline import JsonLogHooks
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.runner import Runtime
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel, Step
from precursorintelligence.common.io.object_store import LocalObjectStore

sys.path.insert(0, str(Path(__file__).parents[1] / "agents"))
sys.path.insert(0, str(Path(__file__).parent))

from evidence_fakes import GOLD, PREFIX, VERSION, V, write_evidence  # noqa: E402
from test_api_data import MODEL_FIELDS, OPS, error_of, fake_verifier  # noqa: E402
from test_api_ops_report import contract_fields  # noqa: E402
from test_facility_investigation_agent import CCN, SCORE, brief, investigate  # noqa: E402

DAY = date(2026, 12, 1)


class Harness:
    def __init__(
        self,
        tmp_path: Path,
        steps: list[Step],
        *,
        run_cap: int = 5,
        cache: InMemoryAnswerCache | None = None,
    ) -> None:
        self.model = ScriptedChatModel(steps={"get_reasons": list(steps)})
        self.lines: list[dict[str, Any]] = []
        self.store = LocalObjectStore(tmp_path / "bucket", immutable=None)
        write_evidence(self.store, manifest_overrides=MODEL_FIELDS, ops=OPS)
        settings = load_agents_settings()
        settings.cost_control.daily_run_cap = run_cap
        self.settings = settings
        self.counter = InMemoryDailyCounter(run_cap=run_cap, spend_stop_usd=2.0)

        def runtime() -> Runtime:
            return Runtime(
                settings=settings,
                model=ModelPair(primary=self.model, primary_id=settings.model.primary),
                cache=InMemoryAnswerCache() if cache is None else cache,
                counter=self.counter,
                hooks=JsonLogHooks(write=lambda text: self.lines.append(json.loads(text))),
                today=lambda: DAY,
            )

        app = create_app(
            ApiSettings(
                oauth_client_id="client",
                email_allowlist="ana@example.com",
                frontend_dist=tmp_path / "no-dist",
            ),
            verifier=fake_verifier,
            runtime_factory=runtime,
            evidence=lambda: EvidenceHolder(self.store, PREFIX, timeout_s=5, recheck_s=300),
        )
        self.client = TestClient(app, raise_server_exceptions=False)

    def post(self, ccn: str = CCN, body: Any = None, token: str = "good"):
        return self.client.post(
            f"/api/v1/facilities/{ccn}/brief",
            json={"question_type": "overview"} if body is None else body,
            headers={"Authorization": f"Bearer {token}"},
        )

    @property
    def runs_today(self) -> int:
        import asyncio

        return asyncio.run(self.counter.usage(DAY)).runs


def good() -> list[Step]:
    return [*investigate(), brief()]


# ----------------------------------------------------------------------------- the brief


def test_the_brief_is_agent_1s_answer_with_the_full_data_version(tmp_path):
    h = Harness(tmp_path, good())
    r = h.post()
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {
        "ccn",
        "question_type",
        "risk",
        "summary",
        "drivers",
        "sections",
        "evidence_ids",
        "data_as_of",
        "caveat",
        "fallback",
    }
    # the frontend's contract (frontend/src/api/openapi.yaml) names the same fields, the request's too
    assert set(body) == contract_fields("FacilityBrief")
    assert set(BriefRequest.model_fields) == contract_fields("BriefRequest")
    assert body["data_as_of"] == {
        "v": V,
        "score_month": f"{V}-01",
        "model_version": VERSION,
        "gold_run_id": GOLD,
    }
    assert (body["ccn"], body["question_type"], body["fallback"]) == (CCN, "overview", False)
    assert body["risk"]["evidence_id"] == SCORE
    assert body["drivers"][0]["label"] == "Complaints"  # copied from the reason record
    assert "not a claims prediction" in body["caveat"].lower()
    assert [s["title"] for s in body["sections"]] == [
        "Recent citations",
        "Penalties",
        "What to look at",
    ]


def test_one_log_line_per_model_call_and_one_per_run_with_the_request_id(tmp_path):
    h = Harness(tmp_path, good())
    r = h.post()
    events = [line["event"] for line in h.lines]
    assert events.count("agent_run") == 1 and events.count("llm_call") >= 2
    assert {line["request_id"] for line in h.lines} == {r.headers["X-Request-ID"]}
    assert {line["agent"] for line in h.lines} == {"facility_investigation"}


def test_the_question_type_defaults_to_overview_and_is_echoed(tmp_path):
    h = Harness(tmp_path, [*good(), *good()])
    assert h.post(body={}).json()["question_type"] == "overview"
    assert h.post(body={"question_type": "penalties"}).json()["question_type"] == "penalties"


def test_a_post_with_no_body_is_an_overview(tmp_path):
    h = Harness(tmp_path, good())
    r = h.client.post(f"/api/v1/facilities/{CCN}/brief", headers={"Authorization": "Bearer good"})
    assert r.status_code == 200 and r.json()["question_type"] == "overview"


def test_a_repeated_request_is_a_cache_hit_with_no_model_call(tmp_path):
    h = Harness(tmp_path, good())
    first = h.post().json()
    calls = len(h.model.calls)
    assert h.post().json() == first
    assert len(h.model.calls) == calls
    assert h.runs_today == 1


def test_two_bad_answers_are_served_as_the_checked_fallback(tmp_path):
    h = Harness(tmp_path, [*investigate(), brief(risk=None), brief(risk=None)])
    body = h.post().json()
    assert body["fallback"] is True and body["risk"]["evidence_id"] == SCORE
    assert h.runs_today == 0  # a fallback gives its run back


# ----------------------------------------------------------------------------- refused before any model call


@pytest.mark.parametrize(
    "body",
    [
        {"question_type": "why is it risky?"},
        {"question_type": "drivers"},
        {"question": "free text"},
    ],
)
def test_an_unknown_question_type_or_free_text_is_a_400(tmp_path, body):
    h = Harness(tmp_path, good())
    r = h.post(body=body)
    assert r.status_code == 400
    assert error_of(r)["code"] == "invalid_request"
    assert h.model.calls == []


@pytest.mark.parametrize("ccn", ["01500", "01a193", "015009X"])
def test_a_malformed_ccn_is_a_400(tmp_path, ccn):
    h = Harness(tmp_path, good())
    assert h.post(ccn=ccn).status_code == 400
    assert h.model.calls == []


def test_a_ccn_with_no_score_is_a_404_that_costs_nothing(tmp_path):
    h = Harness(tmp_path, good())
    r = h.post(ccn="999999")
    assert r.status_code == 404
    assert error_of(r)["code"] == "not_found"
    assert h.model.calls == [] and h.runs_today == 0


def test_over_the_daily_cap_is_a_429(tmp_path):
    h = Harness(tmp_path, good(), run_cap=0)
    r = h.post()
    assert r.status_code == 429
    assert error_of(r)["code"] == "daily_cap" and r.headers["Retry-After"]
    assert h.model.calls == []


def test_the_brief_needs_sign_in(tmp_path):
    h = Harness(tmp_path, good())
    assert h.post(token="bad").status_code == 401
    assert h.model.calls == []


def test_when_the_evidence_cant_be_opened_it_is_a_503(tmp_path):
    h = Harness(tmp_path, good())
    h.store.local_path(f"{PREFIX}_current.json").unlink()
    r = h.post()
    assert r.status_code == 503
    assert error_of(r)["code"] == "evidence_unavailable"


def test_the_openapi_document_lists_the_brief_with_its_429(tmp_path):
    app = create_app(
        ApiSettings(
            oauth_client_id="c", email_allowlist="a@b.c", frontend_dist=tmp_path, docs=True
        ),
        verifier=fake_verifier,
    )
    doc = TestClient(app).get("/api/v1/openapi.json").json()
    op = doc["paths"]["/api/v1/facilities/{ccn}/brief"]["post"]
    assert op["tags"] == ["agents"]
    # two models with one name would show as module-prefixed names
    assert not [name for name in doc["components"]["schemas"] if "__" in name]
    assert {"200", "400", "401", "403", "429"} <= set(op["responses"])
    schema = op["responses"]["200"]["content"]["application/json"]["schema"]
    assert schema == {"$ref": "#/components/schemas/FacilityBrief"}


# ----------------------------------------------------------------------------- L11's pre-built briefs hit this cache


class RecordingCache(InMemoryAnswerCache):
    """The answer cache, keeping every key read and written."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[str] = []
        self.writes: list[str] = []

    async def get(self, key: str) -> dict[str, Any] | None:
        self.reads.append(key)
        return await super().get(key)

    async def put(self, key: str, answer: dict[str, Any]) -> None:
        self.writes.append(key)
        await super().put(key, answer)


def test_a_brief_l11_prebuilt_is_the_cache_entry_this_endpoint_reads(tmp_path):
    """L11's ``prebuild-briefs`` job (``prebuild.run_job``, as the CLI runs it) and this endpoint build the same
    CacheKey for a CCN's ``overview``: agent, prompt version, model, question_type, input, evidence manifest sha,
    corpus version, guardrails and query expansion shas, and Agent 2 attached or not. So the endpoint answers the
    pre-built brief as a cache hit: no model call, no run counted."""
    from precursorintelligence.agents.prebuild import PrebuildPlan, run_job

    cache = RecordingCache()
    h = Harness(tmp_path, [], cache=cache)  # the endpoint's model has no steps: any call fails
    job_model = ScriptedChatModel(steps={"get_reasons": good()})
    plan = PrebuildPlan(top=0, book=[CCN], book_top_n=1, concurrency=1, spend_stop_usd=3.0)
    summary = asyncio.run(
        run_job(
            h.store,
            PREFIX,
            h.settings,
            plan,
            model=ModelPair(primary=job_model, primary_id=h.settings.model.primary),
            cache=cache,
        )
    )
    assert (summary.built, summary.failed, summary.in_cache) == (1, 0, [CCN]), summary.failures
    [prebuilt_key] = cache.writes

    # with the question_type, with its default, and with no body (and a lower-case path CCN)
    for body in ({"question_type": "overview"}, {}, None):
        cache.reads.clear()
        if body is None:
            r = h.client.post(
                f"/api/v1/facilities/{CCN.lower()}/brief", headers={"Authorization": "Bearer good"}
            )
        else:
            r = h.post(body=body)
        assert r.status_code == 200, r.text
        assert cache.reads == [prebuilt_key]
        assert r.json()["ccn"] == CCN and r.json()["fallback"] is False
    assert h.model.calls == [] and h.runs_today == 0
    assert cache.writes == [prebuilt_key]  # the endpoint wrote nothing new
