"""K4 contract tests: ``POST /api/v1/evidence/search`` runs Agent 2 on a scripted Pydantic AI model and a small
in-memory corpus, so no network, no object store and no paid model."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime
from typing import Any

import pytest
from backend.app.main import create_app
from backend.app.services.evidence import vertex_retriever_model
from backend.app.settings import ApiSettings
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.corpus import (
    Corpus,
    CorpusError,
    Passage,
    corpus_version,
    serialize_passages,
)
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.evidence_retriever import CAVEAT, EvidenceSet
from precursorintelligence.agents.logline import JsonLogHooks
from precursorintelligence.agents.model import ModelPair, build_chat_model
from precursorintelligence.agents.runner import Runtime
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel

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
        {"passage_id": F689, "text": "free from accident hazards and provides adequate supervision"}
    ],
    "claims": [
        {
            "claim": "Homes must keep areas free of accident hazards and supervise residents.",
            "passage_ids": [F689],
        }
    ],
}
ABSTAIN = {
    "abstained": True,
    "abstain_reason": "The requirements don't say what a facility was fined; that is facility data.",
}
EDITED = {  # not an exact substring: refused by the quote-fidelity check (B6)
    "abstained": False,
    "quotes": [{"passage_id": F689, "text": "free from all accident hazards"}],
    "claims": [],
}


def fake_verifier(token: str) -> dict[str, Any]:
    from backend.app.auth import InvalidToken

    if token != "good":
        raise InvalidToken("Could not verify token signature.")
    return {"email": "ana@example.com", "email_verified": True, "aud": CLIENT_ID}


class Script:
    """A Pydantic AI model that searches once per run, then gives ``answers`` in turn (one per attempt)."""

    def __init__(self, answers: list[dict[str, Any]]) -> None:
        self.answers = answers
        self.calls = 0

    def model(self) -> FunctionModel:
        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.calls += 1
            searched = any(
                isinstance(p, ToolReturnPart) and p.tool_name == "search_passages"
                for m in messages
                for p in getattr(m, "parts", [])
            )
            if not searched:
                return ModelResponse(
                    parts=[ToolCallPart("search_passages", {"query": "accident hazards F689"})]
                )
            retries = sum(
                1
                for m in messages
                for p in getattr(m, "parts", [])
                if getattr(p, "part_kind", "") == "retry-prompt"
            )
            answer = self.answers[min(retries, len(self.answers) - 1)]
            return ModelResponse(parts=[TextPart(json.dumps(answer))])

        return FunctionModel(fn)


class Harness:
    def __init__(
        self, tmp_path, answers: list[dict[str, Any]], *, run_cap: int = 5, docs: bool = False
    ) -> None:
        self.script = Script(answers)
        self.lines: list[dict[str, Any]] = []
        self.corpus_loads = 0
        self.corpus_missing = False
        settings = load_agents_settings()
        self.counter = InMemoryDailyCounter(run_cap=run_cap, spend_stop_usd=2.0)

        def runtime() -> Runtime:
            return Runtime(
                settings=settings,
                # unused by Agent 2 (the scripted Pydantic AI model below answers); nothing may call it
                model=ModelPair(
                    primary=ScriptedChatModel(steps={"*": []}), primary_id=settings.model.primary
                ),
                cache=InMemoryAnswerCache(),
                counter=self.counter,
                hooks=JsonLogHooks(write=lambda text: self.lines.append(json.loads(text))),
                today=lambda: TODAY,
            )

        def corpus() -> Corpus:
            self.corpus_loads += 1
            if self.corpus_missing:
                raise CorpusError("agents/corpus/_current.json is missing")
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
                retriever_model=lambda rt: self.script.model(),
            ),
            raise_server_exceptions=False,
        )

    def post(self, body: Any, token: str | None = "good"):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.client.post(URL, json=body, headers=headers)


def error_of(response) -> dict[str, Any]:
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "request_id", "retry_after_s"}
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]
    return body["error"]


QUESTION = {"question": "Is there a rule about residents falling?"}

# ----------------------------------------------------------------------------- sign-in


@pytest.mark.parametrize("token", [None, "forged"])
def test_no_token_or_a_bad_token_is_a_401_with_no_model_call(tmp_path, token):
    h = Harness(tmp_path, [GOOD])
    r = h.post(QUESTION, token=token)
    assert r.status_code == 401
    assert error_of(r)["code"] in {"unauthenticated", "invalid_token"}
    assert h.script.calls == 0 and h.corpus_loads == 0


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
    assert h.script.calls == 0


def test_an_as_of_with_no_wording_in_force_is_a_400_before_any_model_call(tmp_path):
    h = Harness(tmp_path, [GOOD])
    r = h.post({"question": "falls?", "as_of": "2015-01"})
    assert r.status_code == 400
    error = error_of(r)
    assert error["code"] == "invalid_input" and "as_of" in error["message"]
    assert "2015-01" not in r.text
    assert h.script.calls == 0 and h.lines == []


# ----------------------------------------------------------------------------- answers


def test_the_happy_path_is_a_200_with_the_evidence_set_and_one_log_line(tmp_path):
    h = Harness(tmp_path, [GOOD])
    r = h.post(QUESTION)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == set(EvidenceSet.model_fields)
    es = EvidenceSet.model_validate(body)
    assert es.question == QUESTION["question"]
    assert not es.abstained and es.abstain_reason is None and not es.fallback
    assert [q.model_dump() for q in es.quotes] == GOOD["quotes"]
    assert es.claims[0].passage_ids == [F689] and es.evidence == [F689]
    assert es.corpus_version == CORPUS.version and es.data_as_of == "2026-10" and es.as_of is None
    assert es.caveat == CAVEAT and es.prompt_version >= 1 and es.validator_failures == []

    call, line = h.lines
    assert line["event"] == "agent_run" and line["agent"] == "evidence_retriever"
    assert line["outcome"] == "answered" and line["request_id"] == r.headers["X-Request-ID"]
    assert line["requests"] == h.script.calls == 2 and line["cost_usd"] > 0
    # one llm_call line with the run's totals, so C4's call and spend metrics see Agent 2
    assert call["event"] == "llm_call" and call["agent"] == "evidence_retriever"
    assert call["call"] == 1 and call["phase"] == "answer" and call["error"] is None
    assert call["request_id"] == line["request_id"]
    assert call["cost_usd"] == line["cost_usd"]
    assert (call["input_tokens"], call["output_tokens"]) == (
        line["input_tokens"],
        line["output_tokens"],
    )
    assert call["tool_calls"] == 1  # the one search


def test_the_run_counts_against_the_day_and_its_cost_is_added(tmp_path):
    h = Harness(tmp_path, [GOOD])
    assert h.post(QUESTION).status_code == 200
    day = asyncio.run(h.counter.usage(TODAY))
    assert day.runs == 1 and day.cost_usd == pytest.approx(h.lines[-1]["cost_usd"])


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
    assert body["quotes"] == [] and body["claims"] == [] and body["evidence"] == []
    assert body["fallback"] is False


def test_two_rejected_answers_give_the_fallback_and_its_run_back(tmp_path):
    h = Harness(tmp_path, [EDITED, EDITED])
    r = h.post({"question": "accident hazards supervision"})
    assert r.status_code == 200
    body = r.json()
    # the search alone answers (on this two-passage corpus BM25 abstains, which is still a 200)
    assert body["fallback"] is True and body["validator_failures"]
    assert h.lines[-1]["outcome"] == "fallback" and h.lines[-1]["fallback"] is True
    day = asyncio.run(h.counter.usage(TODAY))
    assert day.runs == 0 and day.cost_usd > 0  # the run is given back; its cost stays
    # a fallback is never cached: asking again runs the model again
    calls = h.script.calls
    assert h.post({"question": "accident hazards supervision"}).json()["fallback"] is True
    assert h.script.calls > calls


def test_a_banned_phrase_is_never_served_or_cached(tmp_path):
    # B8: the claim quotes exactly and cites its passage, but its own wording is banned
    banned = {
        **GOOD,
        "claims": [
            {
                "claim": "We recommend declining coverage for this facility, which will be cited.",
                "passage_ids": [F689],
            }
        ],
    }
    h = Harness(tmp_path, [banned, banned])
    question = {"question": "accident hazards supervision"}
    body = h.post(question).json()
    assert body["fallback"] is True and body["claims"] == []
    assert any("will be cited" in f for f in body["validator_failures"])
    calls = h.script.calls
    assert h.post(question).json()["fallback"] is True
    assert h.script.calls > calls  # not cached


def test_no_published_corpus_is_a_503_and_the_next_search_tries_again(tmp_path):
    h = Harness(tmp_path, [GOOD])
    h.corpus_missing = True
    r = h.post(QUESTION)
    assert r.status_code == 503
    error = error_of(r)
    assert error["code"] == "evidence_unavailable" and "corpus" in error["message"]
    assert "_current.json" not in r.text  # the reason goes to the log, not the user
    assert h.script.calls == 0
    h.corpus_missing = False
    assert h.post(QUESTION).status_code == 200
    assert h.corpus_loads == 2


# ----------------------------------------------------------------------------- the cache and the daily cap


def test_a_repeated_search_is_a_cache_hit_with_no_model_call(tmp_path):
    h = Harness(tmp_path, [GOOD])
    first = h.post(QUESTION)
    calls = h.script.calls
    again = h.post({"question": "  " + QUESTION["question"] + "  "})  # the same once trimmed
    assert again.status_code == 200 and again.json() == first.json()
    assert h.script.calls == calls and h.lines[-1]["outcome"] == "cache_hit"
    # a hit calls no model, so it writes no llm_call line
    assert [x["event"] for x in h.lines] == ["llm_call", "agent_run", "agent_run"]
    assert h.corpus_loads == 1


def test_over_the_daily_cap_is_a_429_with_retry_after_and_no_model_call(tmp_path):
    h = Harness(tmp_path, [GOOD], run_cap=1)
    assert h.post(QUESTION).status_code == 200
    calls = h.script.calls
    r = h.post({"question": "What does F880 require for infection control?"})
    assert r.status_code == 429
    error = error_of(r)
    assert error["code"] == "daily_cap" and "daily limit" in error["message"]
    assert error["retry_after_s"] == 3600 and r.headers["Retry-After"] == "3600"
    assert h.script.calls == calls
    assert h.lines[-1]["outcome"] == "capped"
    # a cache hit is free, so it is still served over the cap
    assert h.post(QUESTION).status_code == 200


# ----------------------------------------------------------------------------- the OpenAPI document and the model


def test_the_openapi_document_has_the_endpoint_with_sign_in_and_the_429(tmp_path):
    doc = Harness(tmp_path, [GOOD], docs=True).client.get("/api/v1/openapi.json").json()
    op = doc["paths"][URL]["post"]
    assert op["security"] == [{"GoogleIdToken": []}]
    error_ref = {"$ref": "#/components/schemas/ErrorBody"}
    for code in ("400", "401", "403", "429", "500"):
        assert op["responses"][code]["content"]["application/json"]["schema"] == error_ref, code
    assert "422" not in op["responses"]
    ok = op["responses"]["200"]["content"]["application/json"]["schema"]
    assert ok == {"$ref": "#/components/schemas/EvidenceSet"}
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
    assert request_ref.endswith("/EvidenceSearchRequest") and response_ref.endswith("/EvidenceSet")
    for name in ("EvidenceSearchRequest", "EvidenceSet", "Quote", "Claim"):
        ours, theirs = contract["components"]["schemas"][name], live["components"]["schemas"][name]
        assert set(ours["properties"]) == set(theirs["properties"]), name
        assert set(ours.get("required", [])) == set(theirs.get("required", [])), name


def test_agent_2_uses_the_runtimes_primary_model_on_its_own_openai_client():
    settings = load_agents_settings()
    client = AsyncOpenAI(base_url="https://vertex.invalid/v1", api_key="unused")  # never called
    runtime = Runtime(
        settings=settings,
        model=ModelPair(
            primary=build_chat_model(settings.model.primary, client),
            primary_id=settings.model.primary,
        ),
        cache=InMemoryAnswerCache(),
        counter=InMemoryDailyCounter(run_cap=1, spend_stop_usd=1.0),
    )
    model = vertex_retriever_model(runtime)
    assert isinstance(model, OpenAIChatModel) and model.model_name == settings.model.primary
    assert model.client is client


def test_agent_2_asks_for_its_answer_as_json_text_not_a_forced_tool_call():
    # L4: under a forced answer tool gpt-oss-120b often replies with JSON text, spending the run's one retry
    import httpx

    from precursorintelligence.agents.evidence_retriever import arun_evidence_retriever

    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(503, json={"error": {"message": "offline test"}})

    settings = load_agents_settings()
    client = AsyncOpenAI(
        base_url="https://vertex.invalid/v1",
        api_key="unused",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    runtime = Runtime(
        settings=settings,
        model=ModelPair(
            primary=build_chat_model(settings.model.primary, client),
            primary_id=settings.model.primary,
        ),
        cache=InMemoryAnswerCache(),
        counter=InMemoryDailyCounter(run_cap=1, spend_stop_usd=1.0),
    )
    run = asyncio.run(
        arun_evidence_retriever("accident hazards", CORPUS, vertex_retriever_model(runtime))
    )
    assert run.evidence.fallback  # the 503 ends in the fallback, never an error
    [request] = sent
    assert request.get("tool_choice") in (None, "auto")
    assert "response_format" not in request
    assert {t["function"]["name"] for t in request["tools"]} == {"search_passages", "get_passage"}
    # the schema is in the prompt
    assert any("JSON" in str(m.get("content")) for m in request["messages"])


def test_a_runtime_without_an_openai_client_is_refused():
    settings = load_agents_settings()
    runtime = Runtime(
        settings=settings,
        model=ModelPair(primary=ScriptedChatModel(steps={}), primary_id=settings.model.primary),
        cache=InMemoryAnswerCache(),
        counter=InMemoryDailyCounter(run_cap=1, spend_stop_usd=1.0),
    )
    with pytest.raises(RuntimeError, match="OpenAI client"):
        vertex_retriever_model(runtime)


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


def test_prods_object_store_block_needs_no_database_url(monkeypatch):
    # the real configs/prod.yaml: only object_store is expanded, so no ConfigError (nothing is read from GCS)
    from precursorintelligence.common.config import load_object_store_cfg

    monkeypatch.delenv("PI_DATABASE_URL", raising=False)
    monkeypatch.delenv("PI_BUCKET_URI", raising=False)
    cfg = load_object_store_cfg("prod")
    assert (cfg.kind, cfg.root) == ("gcs", "gs://precursor-intel-mlops-data")
    assert cfg.storage_options == {"token": "google_default"}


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
