"""CI never calls a paid model except the llm-eval workflow (J3): only .github/workflows/llm-eval.yml may set
PI_LLM_EVAL_PAID or pass --live to the harness, and there only on a manual run."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from precursorintelligence.agents.eval.harness import PAID_ENV
from precursorintelligence.common.config import project_root

WORKFLOWS = project_root() / ".github" / "workflows"
LLM_EVAL = WORKFLOWS / "llm-eval.yml"
LIVE = re.compile(r"(?<![\w-])--live\b")


def _load(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    # YAML 1.1 reads the key `on` as True
    raw["on"] = raw.pop(True, raw.get("on"))
    return raw


def test_no_other_workflow_can_make_a_paid_call():
    for path in WORKFLOWS.glob("*.y*ml"):
        if path == LLM_EVAL:
            continue
        text = path.read_text(encoding="utf-8")
        assert PAID_ENV not in text, f"{path.name} sets {PAID_ENV}: only llm-eval.yml may"
        assert not LIVE.search(text), f"{path.name} passes --live: only llm-eval.yml may"


def test_llm_eval_runs_only_by_hand_or_as_an_offline_dry_run():
    wf = _load(LLM_EVAL)
    assert set(wf["on"]) == {"workflow_dispatch", "pull_request"}
    for job in wf["jobs"].values():
        for step in job["steps"]:
            text = yaml.safe_dump(step)
            paid = PAID_ENV in text or LIVE.search(text) or "google-github-actions/auth" in text
            if paid:
                assert step.get("if", "").startswith("github.event_name == 'workflow_dispatch'"), (
                    step
                )
        assert PAID_ENV not in yaml.safe_dump(job.get("env", {}))
    assert PAID_ENV not in yaml.safe_dump(wf.get("env", {}))


def test_llm_eval_logs_in_as_sa_llm_eval():
    text = LLM_EVAL.read_text(encoding="utf-8")
    assert "sa-llm-eval@precursor-intel-mlops.iam.gserviceaccount.com" in text
