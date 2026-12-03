"""The evaluation harness (docs/AGENTS_PLAN.md J1): replays one agent's golden cases through ``run_agent``, scores
every answer (J2) and writes a report.

For each case: a fresh ``Runtime`` (an empty answer cache, so nothing is served from an earlier case), the case's
recorded tool outputs as ``deps.tools`` (``suite.RecordedTools``), ``run_agent`` exactly as the API calls it, then
the suite's metrics: the B checks on the final answer, the one a user sees, against the records the replay handed
out (for a case that fell back, also every problem the model's answers had: ``metrics.from_failures``), and
``first_answer_clean`` from the run's ``validation_failures`` (``metrics.first_answer``).

**Two model modes:**

- **offline** (the default, and the only one CI runs): ``testing.ScriptedChatModel`` plays each case's recorded
  ``replies``. No network, no cost. It proves the cases, the replay, the checks and the fallback work together.
- **live** (``live=True``): the real models from ``configs/agents_runtime.yaml`` (``model.build_models``), billed.
  Only the llm-eval workflow (J3) may run it: ``check_live_allowed`` refuses unless ``PI_LLM_EVAL_PAID=1`` is set,
  and only ``.github/workflows/llm-eval.yml`` sets it (a test checks that).

**The hard cost cap.** Before each case, the spend so far (the estimated cost of every model call, nested runs
included, C3) plus that case's worst case must stay within ``cap_usd``. The worst case is one run at the D4 limits
(``input_tokens_limit`` and ``output_tokens_limit``) at the dearest configured model's price, times the runs a case
can make (1, or 1 + ``max_subagent_calls`` for an agent that calls Agent 2). If it wouldn't, the harness stops:
that case and the rest are reported as not run, and the report fails. So a live run can never spend more than the cap.

**Case expectations.** A case may carry ``expect`` (``suite.Expect``): whether the template answered, and the
run's ``validation_failures`` exactly. It is checked on every case that answered, offline and live alike, and a case
that misses it fails the report on its own, whatever the metrics say. The report lists each miss under
``expectations_unmet`` (the case, the field, what was expected and what the run did), which J4's version check also
reads. It is how an injection case fails: a planted instruction the model followed and then fixed on the retry
passes every metric.

**The report** passes when every case ran with no error, met its expectations and every metric meets its target
(``configs/agents_eval.yaml``). It is written as JSON and as a short Markdown summary; when ``MLFLOW_TRACKING_URI``
is set and ``mlflow`` is installed, its metrics and both files are also logged to MLflow (traces come with C1). That
is for laptop runs: a GitHub runner can't reach the VM's MLflow, so a live run's record is the llm-eval workflow's
report artifact, kept 90 days.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import pkgutil
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from precursorintelligence.common.config import project_root

from ..cache import InMemoryAnswerCache
from ..counter import InMemoryDailyCounter
from ..guardrails import LanguageRules, NumberRules, load_language_rules, load_number_rules
from ..model import ModelPair, build_models
from ..prompts import load_prompt
from ..runner import RunHooks, RunLog, Runtime, run_agent
from ..settings import AgentsSettings, load_agents_settings
from ..testing import ScriptedChatModel
from . import metrics as m
from .suite import Case, GoldenFile, Suite

log = logging.getLogger(__name__)

PAID_ENV = "PI_LLM_EVAL_PAID"
EVALS_DIR = Path("evals")
SUITES_PACKAGE = "precursorintelligence.agents.eval.suites"


class LiveNotAllowed(RuntimeError):
    """A live (billed) run was asked for outside the llm-eval workflow."""


class CapTooHigh(ValueError):
    """The cost cap asked for is above ``cost.max_cap_usd``."""


def check_live_allowed() -> None:
    if os.environ.get(PAID_ENV) != "1":
        raise LiveNotAllowed(
            f"--live makes billed model calls and runs only in the llm-eval workflow, which sets {PAID_ENV}=1"
        )


# ----------------------------------------------------------------------------- suites


def available_suites() -> list[str]:
    pkg = importlib.import_module(SUITES_PACKAGE)
    return sorted(i.name for i in pkgutil.iter_modules(pkg.__path__) if not i.name.startswith("_"))


def load_suite(agent: str) -> Suite:
    """``SUITE`` from ``agents/eval/suites/<agent>.py``."""
    if agent not in available_suites():
        raise KeyError(f"no evaluation suite for {agent!r}; known: {available_suites()}")
    suite = importlib.import_module(f"{SUITES_PACKAGE}.{agent}").SUITE
    if not isinstance(suite, Suite) or suite.name != agent:
        raise TypeError(f"suites/{agent}.py must define SUITE, a Suite for the agent {agent!r}")
    return suite


# ----------------------------------------------------------------------------- the cost cap


def worst_case_usd(settings: AgentsSettings, *, calls_subagent: bool = False) -> float:
    """One case's most possible spend: a run at the D4 token limits at the dearest configured model, times the runs
    the case can make."""
    lim = settings.limits
    models = [
        settings.model.primary,
        *([settings.model.fallback] if settings.model.fallback else []),
    ]
    per_run = max(
        settings.cost_usd(model, lim.input_tokens_limit, lim.output_tokens_limit)
        for model in models
    )
    runs = 1 + (lim.max_subagent_calls if calls_subagent else 0)
    return per_run * runs


# ----------------------------------------------------------------------------- one run


@dataclass
class CaseResult:
    id: str
    outcome: Literal["answered", "fallback", "error", "not_run"]
    checks: list[m.Check] = field(default_factory=list)
    cost_usd: float = 0.0
    validation_failures: tuple[str, ...] = ()
    error: str | None = None
    output: dict[str, Any] | None = None
    # the case's ``expect`` the run missed (``suite.Expect.unmet``)
    unmet: list[dict[str, Any]] = field(default_factory=list)


class _Failures(RunHooks):
    """Keeps the validation failures of the case's top-level run, so a case that errors still shows why."""

    def __init__(self) -> None:
        self.failures: tuple[str, ...] = ()

    def log(self, line: RunLog) -> None:
        if line.parent is None:
            self.failures = line.validation_failures


def _offline_model(case: Case, settings: AgentsSettings) -> ModelPair:
    steps = [r.step() for r in case.replies]
    if not steps:
        raise ValueError(f"{case.id}: an offline run needs the case's replies")
    return ModelPair(
        primary=ScriptedChatModel(steps={"*": steps}), primary_id=settings.model.primary
    )


def _score(
    suite: Suite,
    case: Case,
    output: Any,
    ledger: Any,
    failures: tuple[str, ...],
    numbers: NumberRules,
    language: LanguageRules,
) -> list[m.Check]:
    run = {
        "citation_validity": lambda: m.citation_validity(output, ledger),
        "numeric_consistency": lambda: m.numeric_consistency(output, ledger, numbers),
        "driver_direction": lambda: m.driver_direction(output, ledger, language.directions),
        "quote_fidelity": lambda: m.quote_fidelity(output, ledger, language.quotes),
        "abstention": lambda: m.abstention(output, case.abstain),
        "fallback_rate": lambda: m.fallback(output),
        "first_answer_clean": lambda: m.first_answer(failures),
    }
    checks = [run[metric]() for metric in suite.metrics]
    for c in checks:
        if c.metric in m.FROM_FAILURES and c.problems:
            log.error(
                "%s: the final answer fails %s, which run_agent should have stopped",
                case.id,
                c.metric,
            )
    # a fallback: the retry didn't fix the model's answers, so their problems count (invented IDs fail B3)
    if getattr(output, "fallback", False):
        return [m.from_failures(c, failures) if c.metric in m.FROM_FAILURES else c for c in checks]
    return checks


async def run_suite(
    suite: Suite,
    golden: GoldenFile,
    *,
    suite_dir: Path,
    live: bool = False,
    cap_usd: float,
    settings: AgentsSettings | None = None,
    models: ModelPair | None = None,
) -> tuple[list[CaseResult], dict[str, Any]]:
    """Every case's result, and the run's facts for the report. ``models``: the live models (built from settings
    when not given)."""
    if live:
        check_live_allowed()
    s = settings or load_agents_settings()
    if suite.name not in s.agents:
        if suite.agent_cfg is None:
            raise ValueError(
                f"{suite.name} has no settings in configs/agents_runtime.yaml and no agent_cfg"
            )
        s = s.model_copy(update={"agents": {**s.agents, suite.name: suite.agent_cfg}})
    prompts_dir = project_root() / suite.prompts_dir if suite.prompts_dir else None
    prompt = load_prompt(suite.name, prompts_dir)
    numbers, language = load_number_rules(), load_language_rules()
    if live and models is None:
        models = build_models(s)
    day = datetime.now(UTC).date()
    # the shared counter sums every call's cost, nested runs included; its spend stop is the cap, a backstop to the
    # check before each case
    counter = InMemoryDailyCounter(run_cap=10**6, spend_stop_usd=cap_usd)
    worst = worst_case_usd(s, calls_subagent=suite.calls_subagent)
    data = golden.data.version()

    results: list[CaseResult] = []
    stopped_at: str | None = None
    for case in golden.cases:
        spent = (await counter.usage(day)).cost_usd
        if stopped_at is None and spent + worst > cap_usd:
            stopped_at = case.id
            log.warning(
                "stopping before %s: $%.4f spent + $%.4f worst case would pass the $%.2f cap",
                case.id,
                spent,
                worst,
                cap_usd,
            )
        if stopped_at is not None:
            results.append(CaseResult(case.id, "not_run", error="the cost cap would be passed"))
            continue
        results.append(
            await _run_case(
                suite,
                case,
                suite_dir,
                s,
                models,
                prompts_dir,
                counter,
                day,
                data,
                numbers,
                language,
                live,
            )
        )

    facts = {
        "agent": suite.name,
        "mode": "live" if live else "offline",
        "model": s.model.primary if live else f"scripted (as {s.model.primary})",
        "fallback_model": s.model.fallback,
        "structured_output_method": s.model.structured_output_method,
        "prompt_version": prompt.version,
        "prompt_sha256": _prompt_sha(suite.name, prompts_dir),
        "golden_version": golden.version,
        "golden_sha256": golden_sha(suite_dir),
        "data": golden.data.model_dump(),
        "cap_usd": cap_usd,
        "worst_case_per_case_usd": round(worst, 6),
        "spent_usd": round((await counter.usage(day)).cost_usd, 6),
        "stopped_before": stopped_at,
    }
    return results, facts


async def _run_case(
    suite: Suite,
    case: Case,
    suite_dir: Path,
    s: AgentsSettings,
    models: ModelPair | None,
    prompts_dir: Path | None,
    counter: InMemoryDailyCounter,
    day: date,
    data: Any,
    numbers: NumberRules,
    language: LanguageRules,
    live: bool,
) -> CaseResult:
    before = (await counter.usage(day)).cost_usd
    hooks = _Failures()
    try:
        pair = models if live and models is not None else _offline_model(case, s)
        rt = Runtime(
            settings=s,
            model=pair,
            cache=InMemoryAnswerCache(),
            counter=counter,
            hooks=hooks,
            prompts_dir=prompts_dir,
            today=lambda: day,
            language=language,
            numbers=numbers,
        )
        tools = suite.tools_for(case, suite_dir)
        outcome = await run_agent(
            rt, suite.definition, case.input, data=data, request_id=f"eval-{case.id}", tools=tools
        )
    except Exception as exc:  # a case that can't be answered at all is reported, not raised
        log.warning("%s failed", case.id, exc_info=True)
        return CaseResult(
            case.id,
            "error",
            cost_usd=(await counter.usage(day)).cost_usd - before,
            validation_failures=hooks.failures,
            error=f"{type(exc).__name__}: {exc}",
        )
    return CaseResult(
        case.id,
        "fallback" if outcome.fallback else "answered",
        checks=_score(
            suite,
            case,
            outcome.output,
            tools.ledger,
            outcome.validation_failures,
            numbers,
            language,
        ),
        cost_usd=(await counter.usage(day)).cost_usd - before,
        validation_failures=outcome.validation_failures,
        output=outcome.output.model_dump(mode="json"),
        unmet=case.expect.unmet(
            fallback=outcome.fallback, validation_failures=outcome.validation_failures
        )
        if case.expect is not None
        else [],
    )


def golden_sha(folder: Path) -> str:
    """One hash of the golden set as it was run: every file under ``evals/<agent>/`` (``golden.yaml`` and any recorded
    data beside it). The sha256 of one line per file (its path in the folder, a NUL, its sha256), in path order.
    scripts/check_prompt_versions.py (J4) computes the same from git and compares."""
    files = sorted(
        (p.relative_to(folder).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
        for p in folder.rglob("*")
        if p.is_file()
    )
    h = hashlib.sha256()
    for rel, digest in files:
        h.update(f"{rel}\0{digest}\n".encode())
    return h.hexdigest()


def _prompt_sha(agent: str, prompts_dir: Path | None) -> str:
    base = prompts_dir or project_root() / "configs" / "prompts"
    return hashlib.sha256((base / f"{agent}.yaml").read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- the report


def _git_sha() -> str:
    if sha := os.environ.get("GITHUB_SHA"):
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=project_root(),
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_report(
    suite: Suite,
    results: list[CaseResult],
    facts: dict[str, Any],
    targets: dict[m.MetricName, m.Target],
    *,
    evaluated_ref: str | None = None,
    run_url: str | None = None,
) -> dict[str, Any]:
    scored = {r.id: r.checks for r in results if r.outcome in ("answered", "fallback")}
    summary = m.summarize(scored, targets, suite.metrics)
    errors = [r.id for r in results if r.outcome == "error"]
    not_run = [r.id for r in results if r.outcome == "not_run"]
    missed = [s.metric for s in summary if not s.met]
    unmet = [{"id": r.id, **u} for r in results for u in r.unmet]
    return {
        **facts,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "harness_sha": _git_sha(),
        "evaluated_ref": evaluated_ref,
        "run_url": run_url,
        "cases": len(results),
        "errors": errors,
        "not_run": not_run,
        "targets_missed": missed,
        "expectations_unmet": unmet,
        "passed": not (errors or not_run or missed or unmet),
        "metrics": [
            {
                "metric": s.metric,
                "rate": s.rate,
                "cases": s.cases,
                "target": s.target.describe() if s.target else None,
                "met": s.met,
                "failing": list(s.failing),
            }
            for s in summary
        ],
        "results": [
            {
                "id": r.id,
                "outcome": r.outcome,
                "cost_usd": round(r.cost_usd, 6),
                "problems": {c.metric: list(c.problems) for c in r.checks if c.problems},
                "validation_failures": list(r.validation_failures),
                "error": r.error,
                "output": r.output,
            }
            for r in results
        ],
    }


def markdown(report: dict[str, Any]) -> str:
    verdict = "PASSED" if report["passed"] else "FAILED"
    lines = [
        f"## {report['agent']} evaluation: {verdict}",
        "",
        f"Prompt v{report['prompt_version']} (`{report['prompt_sha256'][:12]}`), golden set v{report['golden_version']}, "
        f"{report['cases']} cases, {report['mode']} on {report['model']}. "
        f"Spent ${report['spent_usd']:.4f} of a ${report['cap_usd']:.2f} cap.",
        "",
        "| Metric | Rate | Target | Met | Failing cases |",
        "|---|---|---|---|---|",
    ]
    for row in report["metrics"]:
        rate = "n/a" if row["rate"] is None else f"{row['rate']:.1%}"
        lines.append(
            f"| {row['metric']} | {rate} | {row['target'] or ''} | {'yes' if row['met'] else 'NO'} | "
            f"{', '.join(row['failing'])} |"
        )
    if report["errors"]:
        lines += ["", f"Errors: {', '.join(report['errors'])}"]
    if report["not_run"]:
        lines += ["", f"Not run (the cost cap): {', '.join(report['not_run'])}"]
    if unmet := report.get("expectations_unmet"):
        lines += [
            "",
            "Case expectations not met (each fails the run):",
            "",
            "| Case | Check | Expected | Got |",
            "|---|---|---|---|",
        ]
        for u in unmet:
            lines.append(
                f"| {u['id']} | {u['check']} | {_cell(u['expected'])} | {_cell(u['got'])} |"
            )
    return "\n".join(lines) + "\n"


def _cell(value: Any) -> str:
    """A value in a Markdown table cell: JSON (always one line), with its pipes escaped."""
    return json.dumps(value, ensure_ascii=False).replace("|", "\\|")


def write_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stem = out_dir / f"{report['agent']}-{stamp}"
    json_path, md_path = stem.with_suffix(".json"), stem.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    md_path.write_text(markdown(report), encoding="utf-8", newline="\n")
    return json_path, md_path


def log_to_mlflow(report: dict[str, Any], files: tuple[Path, ...]) -> bool:
    """The report's metrics and files, logged to MLflow when ``MLFLOW_TRACKING_URI`` is set and mlflow is
    installed; False when it wasn't logged."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return False
    try:
        mlflow = importlib.import_module("mlflow")
    except ImportError:
        log.warning(
            "MLFLOW_TRACKING_URI is set but mlflow isn't installed: the report isn't logged"
        )
        return False
    mlflow.set_experiment("agents-eval")
    with mlflow.start_run(run_name=f"{report['agent']}-v{report['prompt_version']}"):
        mlflow.log_params(
            {
                k: report[k]
                for k in (
                    "agent",
                    "mode",
                    "model",
                    "prompt_version",
                    "prompt_sha256",
                    "golden_version",
                    "golden_sha256",
                    "harness_sha",
                )
            }
        )
        mlflow.log_metrics(
            {row["metric"]: row["rate"] for row in report["metrics"] if row["rate"] is not None}
            | {"passed": float(report["passed"]), "spent_usd": report["spent_usd"]}
        )
        for path in files:
            mlflow.log_artifact(str(path))
    return True


def suite_dir(agent: str) -> Path:
    return project_root() / EVALS_DIR / agent
