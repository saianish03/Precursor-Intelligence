"""I3: Agent 3 on run_agent: the ops records gathered in code, one structured call, the facts filled in code, its
checks and its fallback. On toy ops evidence and the scripted chat model, under both structured-output methods: no
network, no cost."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import date
from typing import Any

import pytest
from evidence_fakes import GOLD, PREFIX, V, write_evidence
from ops_fakes import ops

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.guardrails import FROM_EVIDENCE
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.model_ops import (
    AGENT,
    CHECK_SECTION,
    OPS_CAVEAT,
    OpsInput,
    OpsReport,
    fallback_report,
    model_ops,
)
from precursorintelligence.agents.runner import (
    AgentDefinition,
    DataVersion,
    FallbackInvalid,
    Runtime,
    run_agent,
)
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel, Step, answer, check_fallback
from precursorintelligence.agents.tools.ops import OpsStatus, OpsTools
from precursorintelligence.agents.tools.source import ParquetEvidenceSource

DAY = date(2026, 12, 1)
STATUS, GATES, CARD, DRIFT = (f"ops:{k}:{V}" for k in ("status", "gates", "card", "drift"))
ALL = [STATUS, GATES, CARD, DRIFT]
METHODS = pytest.mark.parametrize("method", ["json_schema", "function_calling"])


def evidence(store, manifest=None, **changes) -> tuple[OpsTools, DataVersion]:
    """The toy ops evidence with ``changes`` (ops_fakes.ops), and the DataVersion its pointer names."""
    write_evidence(store, ops=ops(**changes), manifest_overrides=manifest)
    source = ParquetEvidenceSource.open(store, PREFIX)
    data = DataVersion(
        v=source.pointer.v, evidence_manifest_sha=source.pointer.evidence_manifest_sha256
    )
    return OpsTools(source, timeout_s=5), data


def runtime(model: ScriptedChatModel, method: str = "json_schema") -> Runtime:
    s = load_agents_settings()
    s.model.structured_output_method = method  # type: ignore[assignment]
    return Runtime(
        settings=s,
        model=ModelPair(primary=model, primary_id=s.model.primary),
        cache=InMemoryAnswerCache(),
        counter=InMemoryDailyCounter(run_cap=10, spend_stop_usd=2.0),
        today=lambda: DAY,
    )


def scripted(*steps: Step) -> ScriptedChatModel:
    return ScriptedChatModel(steps={"*": list(steps)})


def run(rt: Runtime, tools: Any, data: DataVersion, definition=None):
    return asyncio.run(
        run_agent(rt, definition or model_ops(), {}, data=data, tools=tools, request_id="r")
    )


GOOD_SUMMARY = (
    "Version 3 is the champion, 3 months old. The monitor's last decision was SCORE and the gates passed, with "
    "a PR-AUC of 0.47 (0.45 to 0.49) on its test months. The monitor flagged no drift."
)


def report(summary: str = GOOD_SUMMARY, check: str | None = None, ids=ALL, **extra: Any) -> Step:
    return answer(
        summary=summary,
        sections=[
            {
                "title": CHECK_SECTION,
                "body": check or "Check next month's monitor status for new flags.",
                "evidence_ids": [STATUS, DRIFT],
            }
        ],
        evidence_ids=list(ids),
        **extra,
    )


# ----------------------------------------------------------------------------- the run


@METHODS
def test_a_good_answer_gets_its_facts_filled_in_code(store, method):
    tools, data = evidence(store)
    model = scripted(report())
    out = run(runtime(model, method), tools, data)
    r = out.output
    assert not out.fallback and out.validation_failures == ()
    assert (r.champion.version, r.champion.age_months, r.last_decision.decision) == (3, 3, "SCORE")
    assert [(g.gate, g.status) for g in r.gates] == [("G1", "pass"), ("G2", "pass"), ("G5", "skip")]
    assert r.drift.checked and r.missing == []
    assert (r.caveat, r.data_as_of) == (OPS_CAVEAT, V)
    assert len(model.calls) == 1  # one structured call: the evidence is gathered in code
    sent = model.calls[0][0][-1].content
    assert '<data source="evidence">' in sent and STATUS in sent


@METHODS
def test_facts_the_model_writes_are_replaced_by_the_records(store, method):
    tools, data = evidence(store)
    made_up = {"version": 9, "age_months": 0, "registered_v": None, "evidence_id": STATUS}
    out = run(runtime(scripted(report(champion=made_up)), method), tools, data)
    assert out.output.champion.version == 3


def test_advice_goes_back_once_then_the_fallback_answers(store):
    tools, data = evidence(store)
    advice = report(check="You should retrain the model before next month.")
    out = run(runtime(scripted(advice, advice)), tools, data)
    assert out.fallback and out.output.fallback
    assert sum(f.startswith("B8:") for f in out.validation_failures) == 2
    assert "retrain" not in out.output.sections[0].body.lower()


def test_a_changed_pr_auc_goes_back_with_a_b4_line_and_the_fix_passes(store):
    tools, data = evidence(store)
    wrong = report(summary=GOOD_SUMMARY.replace("0.47 (", "0.52 ("))
    out = run(runtime(scripted(wrong, report())), tools, data)
    assert not out.fallback
    assert [f[:3] for f in out.validation_failures] == ["B4:"]
    assert '"0.52"' in out.validation_failures[0]


def test_a_status_file_of_another_month_is_stated_and_its_records_keep_the_month(store):
    tools, data = evidence(store, ops_status={"v": "2026-09"})
    silent = report()
    stated = report(
        summary=GOOD_SUMMARY + " The monitor's status file is from 2026-09, not this month."
    )
    out = run(runtime(scripted(silent, stated)), tools, data)
    assert not out.fallback
    assert len(out.validation_failures) == 1 and "2026-09" in out.validation_failures[0]
    d = out.output.last_decision
    assert (d.status_v, d.status_from_other_month) == ("2026-09", True)
    assert not any(f.startswith("B3:") for f in out.validation_failures)  # v is the run's month


class OtherMonthTools:
    """Ops tools whose status record carries another month in ``v``: B3 must refuse to let an answer cite it."""

    def __init__(self, tools: OpsTools) -> None:
        self._tools = tools

    async def get_status(self) -> OpsStatus:
        s = await self._tools.get_status()
        return s.model_copy(update={"v": "2026-09"})

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tools, name)


def test_b3_refuses_an_ops_record_of_another_month(store):
    """The model's answers cite it and go back (B3), and the fallback cites it too: an ops record of another month
    can't be served at all, so the run ends in FallbackInvalid (the API's 500), never in an answer."""
    tools, data = evidence(store)
    with pytest.raises(
        FallbackInvalid, match=r"another month than 2026-10: \['ops:status:2026-10'\]"
    ):
        run(runtime(scripted(report(), report())), OtherMonthTools(tools), data)


def test_a_made_up_ops_id_fails_b3(store):
    tools, data = evidence(store)
    out = run(runtime(scripted(report(ids=[*ALL, "ops:card:2026-09"]), report())), tools, data)
    assert not out.fallback
    assert out.validation_failures[0].startswith("B3:")


# ----------------------------------------------------------------------------- the cache (D1)


def test_a_changed_ops_file_changes_the_cache_key_and_builds_a_fresh_report(store):
    tools, data = evidence(store)
    model = scripted(report(), report())
    rt = runtime(model)
    first = run(rt, tools, data)
    again = run(rt, tools, data)
    assert again.cache_hit and again.cache_key == first.cache_key and len(model.calls) == 1

    # the build is rewritten with one ops file changed: its sha256 is in the manifest, so the manifest's sha256 in
    # _current.json changes, and with it the run's DataVersion and the cache key
    changed, data2 = evidence(store, ops_status={"n_facilities": 14524})
    assert data2.evidence_manifest_sha != data.evidence_manifest_sha
    fresh = run(rt, changed, data2)
    assert not fresh.cache_hit and fresh.cache_key != first.cache_key and len(model.calls) == 2


def test_the_manifest_sha_covers_the_ops_files(store):
    manifest = write_evidence(store, ops=ops())
    raw = store.open_read(f"{PREFIX}v={V}/build=0123456789ab/ops_status.json").read()
    assert manifest["sha256"]["ops_status"] == hashlib.sha256(raw).hexdigest()
    pointer = json.loads(store.open_read(f"{PREFIX}_current.json").read())
    built = store.open_read(f"{PREFIX}v={V}/build=0123456789ab/evidence_manifest.json").read()
    assert pointer["evidence_manifest_sha256"] == hashlib.sha256(built).hexdigest()


# ----------------------------------------------------------------------------- the fallback (B9)

SCENARIOS = {
    "healthy": {},
    "hold": {
        "ops_gates": {
            "action": "hold",
            "gate_outcome": "hold",
            "gate_results": {
                "results": [
                    {"gate": "G1", "status": "pass", "reason": "ok"},
                    {
                        "gate": "G2",
                        "status": "fail",
                        "reason": "pr_auc_lift 1.2 under the 1.5 floor",
                    },
                ]
            },
        },
        "ops_status": {"gate_outcome": "hold", "failed_gates": ["G2"], "decision": "RETRAIN"},
    },
    "drift": {
        "ops_status": {
            "flags": [
                "drift:cit_g_36m",
                "skew:state",
                "score_drift:psi",
                "score_drift:mean",
                "performance:lift_drop:2025-02",
            ],
            "retune_requested": True,
            "score_drift": {"psi": 0.31, "mean_shift": -0.021},
            "performance_trend": {
                "2025-02": {"lift": 1.4, "median_earlier": 1.86, "flagged": True}
            },
        }
    },
    "stale": {"ops_status": {"flags": ["stale_champion:14_months"]}},
    "no champion": {
        "ops_gates": None,
        "ops_status": {"model_version": None, "note": "no champion yet: awaiting Checkpoint ML-A"},
    },
    "skip": {"ops_status": {"decision": "SKIP"}},
    "other month": {"ops_status": {"v": "2026-09"}},
    "no evaluation": {"ops_evaluation": None},
    "no status": {"ops_status": None},
    "nothing": {"ops_status": None, "ops_gates": None, "ops_evaluation": None},
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_the_fallback_passes_every_check(store, name):
    tools, data = evidence(store, **SCENARIOS[name])
    model = scripted()
    out = asyncio.run(check_fallback(runtime(model), model_ops(), {}, data=data, tools=tools))
    assert out.fallback and isinstance(out, OpsReport)
    assert out.summary and out.sections[0].title == CHECK_SECTION
    assert not model.calls


def test_the_fallback_states_what_is_missing(store):
    tools, data = evidence(store, ops_status=None, ops_evaluation=None)
    out = asyncio.run(check_fallback(runtime(scripted()), model_ops(), {}, data=data, tools=tools))
    assert "drift weren't checked" in out.summary and "no evaluation" in out.summary
    assert out.missing == ["status", "evaluation"]


def test_the_fallback_explains_and_never_advises(store):
    tools, data = evidence(store, **SCENARIOS["drift"])
    out = asyncio.run(check_fallback(runtime(scripted()), model_ops(), {}, data=data, tools=tools))
    text = out.summary + " " + out.sections[0].body
    assert "A retune was requested." in text
    assert "PSI of 0.31" in text and "mean shift of -0.021" in text
    assert all(s.startswith("Check ") for s in out.sections[0].body.split(". ") if s)


# ----------------------------------------------------------------------------- the definition


def test_a_from_evidence_field_needs_complete():
    with pytest.raises(ValueError, match="FROM_EVIDENCE"):
        AgentDefinition(
            name=AGENT, input_type=OpsInput, output_type=OpsReport, fallback=fallback_report
        )
    assert FROM_EVIDENCE.name == "from_evidence"


def test_the_records_carry_the_gold_run(store):
    tools, _ = evidence(store)
    assert asyncio.run(tools.get_status()).gold_run_id == GOLD


def test_the_fallback_says_the_gold_isnt_verified(store):
    tools, data = evidence(store, manifest={"gold_verified": False})
    out = asyncio.run(check_fallback(runtime(scripted()), model_ops(), {}, data=data, tools=tools))
    assert out.gold_verified is False
    assert "gold that isn't verified" in out.summary
    assert "Check why the gold isn't verified" in out.sections[0].body
    assert out.summary.startswith(
        "This month's scores come from gold that isn't verified"
    )  # first, as the prompt says
    assert "built before the data checks existed" in out.sections[0].body


def test_the_fallback_doesnt_call_skew_a_fault_of_the_model(store):
    tools, data = evidence(store, ops_status={"flags": ["skew:staffing_rating_fn"]})
    out = asyncio.run(check_fallback(runtime(scripted()), model_ops(), {}, data=data, tools=tools))
    assert "doesn't say which of these the model uses" in out.summary
