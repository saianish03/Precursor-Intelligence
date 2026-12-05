"""K4 contract tests: ``POST /api/v1/evidence/search`` runs Agent 2 through ``run_llm`` on the scripted chat model and a
small in-memory corpus, so no network, no object store and no paid model."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime
from typing import Any

import pytest
from backend.app.main import create_app
from backend.app.schemas.evidence import EvidenceSearchResponse
from backend.app.settings import ApiSettings
from fastapi.testclient import TestClient

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.corpus import (
    Corpus,
    CorpusError,
    Passage,
    corpus_version,
    serialize_passages,
)
from precursorintelligence.agents.counter import CounterUnavailable, InMemoryDailyCounter
from precursorintelligence.agents.evidence_retriever import CAVEAT, FALLBACK_REASON
from precursorintelligence.agents.logline import JsonLogHooks
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.runner import Runtime
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel, answer

CLIENT_ID = "client-123.apps.googleusercontent.com"
NOW = datetime(2026, 11, 29, 23, 0, 0, tzinfo=UTC)  # an hour before the counter's UTC day ends
TODAY = date(2026, 11, 29)
URL = "/api/v1/evidence/search"

F689 = "passage:cms_tag:F0689:2021-01"
F689_TEXT = (
    "Ensure that a nursing home area is free from accident hazards and provides adequate supervision to "
    "prevent accidents."
)
F880 = "passage:cms_tag:F0880:2021-01"
F880_TEXT = "Provide and implement an infection prevention and control program."


def _passage(pid: str, tag: str, text: str, category: str) -> Passage:
    return Passage(
        passage_id=pid,
        source="cms_tag",
        tag=tag,
        category=category,
        text=text,
        valid_from_vintage="2021-01",
        valid_to_vintage="2026-10",
        is_current=True,
        legacy=False,
    )


PASSAGES = (
    _passage(F689, "F0689", F689_TEXT, "Quality of Life and Care Deficiencies"),
    _passage(F880, "F0880", F880_TEXT, "Infection Control Deficiencies"),
)
CORPUS = Corpus(version=corpus_version(serialize_passages(PASSAGES)), passages=PASSAGES)

GOOD = {
    "abstained": False,
    "quotes": [
        {
            "evidence_id": F689,
            "text": "free from accident hazards and provides adequate supervision",
        }
    ],
    "claims": [
        {
            "claim": "Homes must keep areas free of accident hazards and supervise residents.",
            "evidence_ids": [F689],
        }
    ],
}
ABSTAIN = {
    "abstained": True,
    "abstain_reason": "The requirements don't say what a facility was fined; that is facility data.",
}
BANNED = {  # exact quotes, but a claim the language check (B8) refuses: a citation forecast
    **GOOD,
    "claims": [
        {
            "claim": "This facility will be cited for its accident hazards.",
            "evidence_ids": [F689],
        }
    ],
}
EDITED = {  # not an exact piece of the passage: refused by the quote-fidelity check (B6)
    "abstained": False,
    "quotes": [{"evidence_id": F689, "text": "free from all accident hazards"}],
    "claims": [],
}


def fake_verifier(token: str) -> dict[str, Any]:
    from backend.app.auth import InvalidToken

    if token != "good":
        raise InvalidToken("Could not verify token signature.")
    return {"email": "ana@example.com", "email_verified": True, "aud": CLIENT_ID}


class UnreachableCounter(InMemoryDailyCounter):
    """A shared counter that can't be reached (D3)."""

    async def reserve_run(self, day: date) -> Any:
        raise CounterUnavailable("gs://fake: unreachable")


class Harness:
    def __init__(
        self,
        tmp_path,
        answers: list[dict[str, Any]],
        *,
        run_cap: int = 5,
        docs: bool = False,
        counter: InMemoryDailyCounter | None = None,
    ) -> None:
        # each answer is one model call: Agent 2 makes one structured call per attempt
        self.model = ScriptedChatModel(steps={"*": [answer(**a) for a in answers]})
        self.lines: list[dict[str, Any]] = []
        self.corpus_loads = 0
        self.corpus_error: Exception | None = None
        settings = load_agents_settings()
        self.counter = counter or InMemoryDailyCounter(run_cap=run_cap, spend_stop_usd=2.0)

        def runtime() -> Runtime:
            return Runtime(
                settings=settings,
                model=ModelPair(primary=self.model, primary_id=settings.model.primary),
                cache=InMemoryAnswerCache(),
                counter=self.counter,
                hooks=JsonLogHooks(write=lambda text: self.lines.append(json.loads(text))),
                today=lambda: TODAY,
            )

        def corpus() -> Corpus:
            self.corpus_loads += 1
            if self.corpus_error is not None:
                raise self.corpus_error
            return CORPUS

        self.client = TestClient(
            create_app(
                ApiSettings(
                    oauth_client_id=CLIENT_ID,
                    email_allowlist="ana@example.com",
                    frontend_dist=tmp_path / "no-dist",
                    docs=docs,
                ),
                verifier=fake_verifier,
                runtime_factory=runtime,
                now=lambda: NOW,
                corpus_factory=corpus,
            ),
            raise_server_exceptions=False,
        )

    @property
    def calls(self) -> int:
        return len(self.model.calls)

    def post(self, body: Any, token: str | None = "good"):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.client.post(URL, json=body, headers=headers)

    def runs(self) -> list[dict[str, Any]]:
        return [line for line in self.lines if line["event"] == "agent_run"]


def error_of(response) -> dict[str, Any]:
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "request_id", "retry_after_s"}
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]
    return body["error"]


# names its tag, so the search finds F0689 first even on this two-passage corpus
QUESTION = {"question": "What does F689 say about accident hazards and supervision?"}

# ----------------------------------------------------------------------------- sign-in


@pytest.mark.parametrize("token", [None, "forged"])
def test_no_token_or_a_bad_token_is_a_401_with_no_model_call(tmp_path, token):
    h = Harness(tmp_path, [GOOD])
    r = h.post(QUESTION, token=token)
    assert r.status_code == 401
    assert error_of(r)["code"] in {"unauthenticated", "invalid_token"}
    assert h.calls == 0 and h.corpus_loads == 0


# ----------------------------------------------------------------------------- input checks (B1)


SECRET = "<script>steal()</script>"


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({}, "body.question"),
        ({"question": "   "}, "body.question"),
        ({"question": SECRET + "x" * 500}, "body.question"),
        ({"question": f"rule{chr(0x200B)}{SECRET}"}, "body.question"),  # a zero-width space
        ({"question": 42}, "body.question"),
        ({"question": "falls?", "as_of": SECRET}, "body.as_of"),
        ({"question": "falls?", "planted": SECRET}, "body.planted"),
    ],
)
def test_bad_input_is_a_400_naming_the_field_without_echoing_it(tmp_path, body, field):
    h = Harness(tmp_path, [GOOD])
    r = h.post(body)
    assert r.status_code == 400
    error = error_of(r)
    assert error["code"] == "invalid_request" and field in error["message"]
    assert SECRET not in r.text and "steal" not in r.text
    assert h.calls == 0


def test_an_as_of_with_no_wording_in_force_is_a_400_before_any_model_call(tmp_path):
    h = Harness(tmp_path, [GOOD])
    r = h.post({**QUESTION, "as_of": "2015-01"})
    assert r.status_code == 400
    error = error_of(r)
    assert error["code"] == "invalid_input" and "as_of" in error["message"]
    assert "2015-01" not in r.text
    assert h.calls == 0 and h.lines == []
    assert asyncio.run(h.counter.usage(TODAY)).runs == 0


# ----------------------------------------------------------------------------- answers


def test_the_happy_path_is_a_200_with_the_evidence_set_and_its_log_lines(tmp_path):
    h = Harness(tmp_path, [GOOD])
    r = h.post(QUESTION)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == set(EvidenceSearchResponse.model_fields)
    es = EvidenceSearchResponse.model_validate(body)
    assert es.question == QUESTION["question"]
    assert not es.abstained and es.abstain_reason is None and not es.fallback
    assert [q.model_dump() for q in es.quotes] == GOOD["quotes"]
    assert es.claims[0].evidence_ids == [F689] and es.evidence_ids == [F689]
    assert es.corpus_version == CORPUS.version and es.data_as_of == "2026-10" and es.as_of is None
    assert es.caveat == CAVEAT and es.prompt_version >= 1

    # one llm_call line per model call and one agent_run line, each with the request id (C2)
    rid = r.headers["X-Request-ID"]
    assert [line["event"] for line in h.lines] == ["llm_call", "agent_run"]
    assert all(
        line["request_id"] == rid and line["agent"] == "evidence_retriever" for line in h.lines
    )
    [run] = h.runs()
    assert run["outcome"] == "answered" and run["requests"] == h.calls == 1 and run["cost_usd"] > 0


def test_the_run_counts_against_the_day_and_its_cost_is_added(tmp_path):
    h = Harness(tmp_path, [GOOD])
    assert h.post(QUESTION).status_code == 200
    day = asyncio.run(h.counter.usage(TODAY))
    assert day.runs == 1 and day.cost_usd == pytest.approx(h.runs()[-1]["cost_usd"])


def test_an_as_of_searches_that_months_wordings(tmp_path):
    h = Harness(tmp_path, [GOOD])
    r = h.post({**QUESTION, "as_of": "2024-06"})
    assert r.status_code == 200 and r.json()["as_of"] == "2024-06"


def test_an_abstention_is_a_normal_200(tmp_path):
    h = Harness(tmp_path, [ABSTAIN])
    r = h.post({"question": "What was the fine for F689 at facility 015009?"})
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is True and body["abstain_reason"] == ABSTAIN["abstain_reason"]
    assert body["quotes"] == [] and body["claims"] == [] and body["evidence_ids"] == []
    assert body["fallback"] is False


def test_two_rejected_answers_give_the_fallback_and_its_run_back(tmp_path):
    h = Harness(tmp_path, [EDITED, EDITED, EDITED, EDITED])
    r = h.post(QUESTION)
    assert r.status_code == 200
    body = r.json()
    # the search alone answers: F0689's passage, quoted whole
    assert body["fallback"] is True
    assert body["quotes"][0] == {"evidence_id": F689, "text": F689_TEXT}
    run = h.runs()[-1]
    assert run["outcome"] == "fallback" and run["fallback"] is True
    # why the answers were refused is in the run's log line, found by the request id, never in the response
    assert len(run["validation_failures"]) == 2 and run["request_id"] == r.headers["X-Request-ID"]
    assert "validation_failures" not in body
    day = asyncio.run(h.counter.usage(TODAY))
    assert day.runs == 0 and day.cost_usd > 0  # the run is given back; its cost stays
    # a fallback is never cached: asking again runs the model again
    calls = h.calls
    assert h.post(QUESTION).json()["fallback"] is True
    assert h.calls > calls


def test_an_answer_failing_the_language_check_is_never_served_or_cached(tmp_path):
    h = Harness(tmp_path, [BANNED, BANNED, BANNED, BANNED])
    r = h.post(QUESTION)
    assert r.status_code == 200
    body = r.json()
    assert body["fallback"] is True and body["claims"] == []
    assert "will be cited" not in r.text
    run = h.runs()[-1]
    assert run["outcome"] == "fallback"
    assert [f[:3] for f in run["validation_failures"]] == ["B8:", "B8:"]
    # the check's message quotes the refused wording: it stays in the log line
    assert "will be cited" in run["validation_failures"][0]
    # one llm_call line per model call (the answer and its retry), then the run's line (C2, C4's metrics)
    rid = r.headers["X-Request-ID"]
    assert [line["event"] for line in h.lines] == ["llm_call", "llm_call", "agent_run"]
    calls = [line for line in h.lines if line["event"] == "llm_call"]
    assert [c["call"] for c in calls] == [1, 2]
    assert all(
        c["request_id"] == rid and c["phase"] == "answer" and c["cost_usd"] > 0 for c in calls
    )
    assert sum(c["cost_usd"] for c in calls) == pytest.approx(run["cost_usd"])
    # not cached: asking again runs the model again
    before = h.calls
    assert h.post(QUESTION).json()["fallback"] is True
    assert h.calls > before


def test_a_language_failure_gets_the_retry_and_the_clean_answer_is_served(tmp_path):
    h = Harness(tmp_path, [BANNED, GOOD])
    r = h.post(QUESTION)
    body = r.json()
    assert body["fallback"] is False and body["claims"] == GOOD["claims"]
    assert "will be cited" not in r.text
    calls = h.calls
    # the clean answer is the one cached
    assert h.post(QUESTION).json() == body and h.calls == calls


def test_the_fallback_abstains_when_the_search_does(tmp_path):
    h = Harness(tmp_path, [GOOD, GOOD])  # quotes a passage the search didn't return: B3, twice
    r = h.post({"question": "weather in Boston tomorrow"})
    assert r.status_code == 200
    body = r.json()
    assert body["fallback"] is True and body["abstained"] is True
    assert body["abstain_reason"] == FALLBACK_REASON and body["quotes"] == []


@pytest.mark.parametrize(
    "error",
    [
        CorpusError("agents/corpus/_current.json is missing"),  # none published yet
        FileNotFoundError("gs://bucket/agents/corpus/_current.json"),  # the object store failing
    ],
)
def test_a_corpus_that_cant_be_read_is_a_503_and_the_next_search_tries_again(tmp_path, error):
    h = Harness(tmp_path, [GOOD])
    h.corpus_error = error
    r = h.post(QUESTION)
    assert r.status_code == 503
    body = error_of(r)
    assert body["code"] == "evidence_unavailable" and "corpus" in body["message"]
    assert "_current.json" not in r.text  # the reason goes to the log, not the user
    assert h.calls == 0 and h.runs() == []
    assert asyncio.run(h.counter.usage(TODAY)).runs == 0
    h.corpus_error = None
    assert h.post(QUESTION).status_code == 200
    assert h.corpus_loads == 2


# ----------------------------------------------------------------------------- the cache and the daily cap


def test_a_repeated_search_is_a_cache_hit_with_no_model_call(tmp_path):
    h = Harness(tmp_path, [GOOD])
    first = h.post(QUESTION)
    calls = h.calls
    again = h.post({"question": "  " + QUESTION["question"] + "  "})  # the same once trimmed
    assert again.status_code == 200 and again.json() == first.json()
    assert h.calls == calls and h.runs()[-1]["outcome"] == "cache_hit"
    assert h.corpus_loads == 1


def test_over_the_daily_cap_is_a_429_with_retry_after_and_no_model_call(tmp_path):
    h = Harness(tmp_path, [GOOD], run_cap=1)
    assert h.post(QUESTION).status_code == 200
    calls = h.calls
    r = h.post({"question": "What does F880 require for infection control?"})
    assert r.status_code == 429
    error = error_of(r)
    assert error["code"] == "daily_cap" and "daily limit" in error["message"]
    assert error["retry_after_s"] == 3600 and r.headers["Retry-After"] == "3600"
    assert h.calls == calls
    assert h.runs()[-1]["outcome"] == "capped"
    # a cache hit is free, so it is still served over the cap
    assert h.post(QUESTION).status_code == 200


def test_when_the_shared_counter_cant_be_reached_it_is_a_503_and_no_model_call(tmp_path):
    h = Harness(tmp_path, [GOOD], counter=UnreachableCounter(run_cap=5, spend_stop_usd=2.0))
    r = h.post(QUESTION)
    assert r.status_code == 503
    assert error_of(r)["code"] == "daily_cap_unavailable"
    assert h.calls == 0
    [run] = h.runs()
    assert run["outcome"] == "error" and "CounterUnavailable" in run["error"]


# ----------------------------------------------------------------------------- the OpenAPI document


def test_the_openapi_document_has_the_endpoint_with_sign_in_and_the_429(tmp_path):
    doc = Harness(tmp_path, [GOOD], docs=True).client.get("/api/v1/openapi.json").json()
    op = doc["paths"][URL]["post"]
    assert op["security"] == [{"GoogleIdToken": []}, {"SessionCookie": []}]
    error_ref = {"$ref": "#/components/schemas/ErrorBody"}
    for code in ("400", "401", "403", "429", "500", "503"):
        assert op["responses"][code]["content"]["application/json"]["schema"] == error_ref, code
    assert "422" not in op["responses"]
    ok = op["responses"]["200"]["content"]["application/json"]["schema"]
    assert ok == {"$ref": "#/components/schemas/EvidenceSearchResponse"}
    response = doc["components"]["schemas"]["EvidenceSearchResponse"]
    # the stamped fields the model never sees are part of the API's contract
    assert set(response["properties"]) == set(EvidenceSearchResponse.model_fields)
    assert {"fallback", "corpus_version", "prompt_version"} <= set(response["properties"])
    assert "validation_failures" not in response["properties"]  # it stays in the agent_run log line
    request = doc["components"]["schemas"]["EvidenceSearchRequest"]
    assert set(request["properties"]) == {"question", "as_of"}


def test_the_frontends_contract_matches_the_endpoint(tmp_path):
    # ADR 0001: frontend/src/api/openapi.yaml is the contract the React app's types come from (npm run gen:api)
    import yaml

    from precursorintelligence.common.config import project_root

    contract = yaml.safe_load(
        (project_root() / "frontend" / "src" / "api" / "openapi.yaml").read_text(encoding="utf-8")
    )
    live = Harness(tmp_path, [GOOD], docs=True).client.get("/api/v1/openapi.json").json()
    op = contract["paths"][URL]["post"]
    request_ref = op["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    response_ref = op["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert request_ref.endswith("/EvidenceSearchRequest")
    assert response_ref.endswith("/EvidenceSearchResponse")
    for name in ("EvidenceSearchRequest", "EvidenceSearchResponse", "Quote", "Claim"):
        ours, theirs = contract["components"]["schemas"][name], live["components"]["schemas"][name]
        assert set(ours["properties"]) == set(theirs["properties"]), name
        assert set(ours.get("required", [])) == set(theirs.get("required", [])), name


# --- the corpus on Cloud Run: only the env's object_store block is read --------------------------------------------

PROD_LIKE_YAML = """\
env: prod
object_store:
  kind: memory
  root: ${PI_TEST_CORPUS_ROOT:-memory://k4-corpus}
metadata_store:
  url: ${PI_DATABASE_URL}
table_sink:
  kind: parquet
  prefix: bronze
"""


def _publish_test_corpus(root: str) -> str:
    """Publish ``PASSAGES`` under ``agents/corpus/`` in ``root``; returns the corpus version."""
    from precursorintelligence.agents.corpus import SourceEntry, build_corpus
    from precursorintelligence.common.io.object_store import FsspecObjectStore

    def source(_store):
        return list(PASSAGES), SourceEntry(
            name="cms_tag", input_key="test", input_sha256="0" * 64, passages=len(PASSAGES)
        )

    return build_corpus(FsspecObjectStore(root), sources=(source,)).version


def test_the_corpus_loads_with_no_database_url(tmp_path, monkeypatch):
    # prod.yaml's metadata_store is ${PI_DATABASE_URL}, which Cloud Run doesn't set: the corpus still loads
    from backend.app.services.evidence import load_current_corpus

    from precursorintelligence.common.config import ConfigError, load_settings

    monkeypatch.delenv("PI_DATABASE_URL", raising=False)
    monkeypatch.delenv("PI_TEST_CORPUS_ROOT", raising=False)
    env_file = tmp_path / "prod.yaml"
    env_file.write_text(PROD_LIKE_YAML, encoding="utf-8")
    with pytest.raises(ConfigError, match="PI_DATABASE_URL"):
        load_settings("prod", env_path=env_file)  # what the full settings would do

    version = _publish_test_corpus("memory://k4-corpus")
    corpus = load_current_corpus("prod", env_path=env_file)
    assert corpus.version == version == CORPUS.version
    assert corpus.get(F689) is not None


def test_an_unset_object_store_variable_is_still_refused(tmp_path, monkeypatch):
    from precursorintelligence.common.config import ConfigError, load_object_store_cfg

    monkeypatch.delenv("PI_TEST_CORPUS_ROOT", raising=False)
    env_file = tmp_path / "prod.yaml"
    env_file.write_text(
        PROD_LIKE_YAML.replace(
            "${PI_TEST_CORPUS_ROOT:-memory://k4-corpus}", "${PI_TEST_CORPUS_ROOT}"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="PI_TEST_CORPUS_ROOT"):
        load_object_store_cfg("prod", env_path=env_file)
