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

**Repeats, intervals and categories.** ``repeats`` (``--repeats k``) runs each case k times, since a live model
varies. The rates still count cases, not attempts: a case passes a metric only when every attempt passed it, because
attempts at one case say little about new cases. Each rate comes with its 95 % Wilson interval over cases
(``metrics.wilson``), whether the target still holds at that interval's edge, the rate over attempts, and the cases
whose attempts disagreed (flaky). A case may name its ``category``; the report counts each category's clean cases,
and a category in ``configs/agents_eval.yaml``'s ``protected`` (an injection) fails the run if any of its cases
isn't clean in every attempt. The report also gives the cost per model-written answer and per answer right the first
time (failed attempts' spend included) and the grader's version (``grader``: the rules digest and the checks' file
hashes), since a score moves with the grader as well as the agent.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import pkgutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from precursorintelligence.common.config import project_root

from .. import guardrails as _guardrails
from ..cache import InMemoryAnswerCache
from ..counter import InMemoryDailyCounter
from ..guardrails import (
    LanguageRules,
    NumberRules,
    load_language_rules,
    load_number_rules,
    rules_digest,
)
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
    attempt: int = 1  # with --repeats k, each case runs k times: 1..k
    category: str | None = None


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
    repeats: int = 1,
) -> tuple[list[CaseResult], dict[str, Any]]:
    """Every case's result, and the run's facts for the report. ``models``: the live models (built from settings
    when not given). ``repeats``: attempts per case (a live model is not deterministic; offline, every attempt is
    the same)."""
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
        for attempt in range(1, repeats + 1):
            spent = (await counter.usage(day)).cost_usd
            if stopped_at is None and spent + worst > cap_usd:
                stopped_at = case.id  # the case it stopped before; the log says the attempt
                log.warning(
                    "stopping before %s (attempt %d): $%.4f spent + $%.4f worst case would pass the $%.2f cap",
                    stopped_at,
                    attempt,
                    spent,
                    worst,
                    cap_usd,
                )
            if stopped_at is not None:
                results.append(
                    CaseResult(
                        case.id,
                        "not_run",
                        error="the cost cap would be passed",
                        attempt=attempt,
                        category=case.category,
                    )
                )
                continue
            r = await _run_case(
                suite,
                case,
                suite_dir,
                s,
                models,
                prompts_dir,
                counter,
                day,
                case.data.version() if case.data else data,
                numbers,
                language,
                live,
                attempt,
            )
            r.attempt, r.category = attempt, case.category
            results.append(r)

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
        "repeats": repeats,
        # the grader's version: a score moves with the agent, the grader or the cases, so compare runs only when
        # this matches (a B4 fix changed Agent 3's fallback rate with no change to the agent)
        "grader": {
            "rules_digest": rules_digest(language, suite.name, numbers),
            "guardrails_sha256": _file_sha(Path(_guardrails.__file__)),
            "metrics_sha256": _file_sha(Path(m.__file__)),
        },
    }
    return results, facts


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    attempt: int = 1,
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
            rt,
            suite.definition,
            case.input,
            data=data,
            request_id=f"eval-{case.id}-{attempt}",
            tools=tools,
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
    protected: Sequence[str] = (),
) -> dict[str, Any]:
    # one entry per case: with repeats, a case passes a metric only when every attempt passed it, so the rates and
    # their intervals count cases, the unit that says something about new cases (each attempt's own problems are in
    # its row of `results`)
    by_case: dict[str, list[CaseResult]] = {}
    for r in results:
        by_case.setdefault(r.id, []).append(r)
    many = any(len(rs) > 1 for rs in by_case.values())
    scored: dict[str, list[m.Check]] = {}
    for cid, rs in by_case.items():
        done = [r for r in rs if r.outcome in ("answered", "fallback")]
        if done:
            scored[cid] = [
                m.Check(
                    metric,
                    tuple(
                        p for r in done for c in r.checks if c.metric == metric for p in c.problems
                    ),
                )
                for metric in suite.metrics
                if any(c.metric == metric for r in done for c in r.checks)
            ]
    summary = m.summarize(scored, targets, suite.metrics)
    errors = list(dict.fromkeys(r.id for r in results if r.outcome == "error"))
    not_run = list(dict.fromkeys(r.id for r in results if r.outcome == "not_run"))
    missed = [s.metric for s in summary if not s.met]
    unmet = [
        {"id": r.id, **({"attempt": r.attempt} if many else {}), **u}
        for r in results
        for u in r.unmet
    ]
    categories = _categories(by_case, scored, protected)
    protected_failed = [cid for c in categories if c["protected"] for cid in c["failing"]]
    # a protected category that no case has (a typo, or a case that lost its category) would protect nothing
    seen = {rs[0].category for rs in by_case.values()}
    protected_missing = [p for p in protected if p not in seen]
    done_attempts = [r for r in results if r.outcome in ("answered", "fallback")]
    answered = [r for r in done_attempts if r.outcome == "answered"]
    clean_first = [
        r for r in answered if all(c.passed for c in r.checks if c.metric == "first_answer_clean")
    ]
    spent = facts.get("spent_usd", 0.0)
    return {
        **facts,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "harness_sha": _git_sha(),
        "evaluated_ref": evaluated_ref,
        "run_url": run_url,
        "cases": len(by_case),
        "attempts": len(results),
        "errors": errors,
        "not_run": not_run,
        "targets_missed": missed,
        "expectations_unmet": unmet,
        "protected_failed": protected_failed,
        "protected_missing": protected_missing,
        "passed": not (
            errors or not_run or missed or unmet or protected_failed or protected_missing
        ),
        "metrics": [_metric_row(s, done_attempts) for s in summary],
        "categories": categories,
        # what an answer a user can use costs, the failed attempts' spend included
        "cost": {
            "spent_usd": spent,
            "answers": len(answered),
            "per_answer_usd": round(spent / len(answered), 6) if answered else None,
            "clean_first_answers": len(clean_first),
            "per_clean_first_answer_usd": round(spent / len(clean_first), 6)
            if clean_first
            else None,
        },
        "results": [
            {
                "id": r.id,
                "attempt": r.attempt,
                "category": r.category,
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


def _metric_row(s: m.MetricSummary, attempts: list[CaseResult]) -> dict[str, Any]:
    """A metric's case-level rate with its 95 % interval over cases, whether the target holds at that interval's
    edge, the attempt-level rate, and the cases whose attempts disagreed (flaky)."""
    failing = len(s.failing)
    lo, hi = m.wilson(failing if s.metric == "fallback_rate" else s.cases - failing, s.cases)
    per_attempt = [c for r in attempts for c in r.checks if c.metric == s.metric]
    attempt_rate = None
    if per_attempt:
        bad = sum(not c.passed for c in per_attempt) / len(per_attempt)
        attempt_rate = round(bad if s.metric == "fallback_rate" else 1 - bad, 4)
    outcomes: dict[str, set[bool]] = {}
    for r in attempts:
        for c in r.checks:
            if c.metric == s.metric:
                outcomes.setdefault(r.id, set()).add(c.passed)
    met_at_95 = None
    # a 100 % (or 0 %) target never holds at an interval's edge, at any number of cases: left blank
    t = s.target
    if t is not None and s.rate is not None and t.min != 1.0 and t.max != 0.0:
        met_at_95 = (t.min is None or lo >= t.min) and (t.max is None or hi <= t.max)
    return {
        "metric": s.metric,
        "rate": s.rate,
        "cases": s.cases,
        "ci95": [lo, hi] if s.cases else None,
        "target": s.target.describe() if s.target else None,
        "met": s.met,
        "met_at_95": met_at_95,
        "attempt_rate": attempt_rate,
        "flaky": sorted(cid for cid, seen in outcomes.items() if len(seen) > 1),
        "failing": list(s.failing),
    }


def _categories(
    by_case: dict[str, list[CaseResult]],
    scored: dict[str, list[m.Check]],
    protected: Sequence[str],
) -> list[dict[str, Any]]:
    """Per category: its cases and the ones that weren't clean (a metric failed in an attempt, an error, a missed
    expectation). A protected category must have none. Empty when no case has a category."""
    if not any(rs[0].category for rs in by_case.values()):
        return []
    groups: dict[str, list[str]] = {}
    for cid, rs in by_case.items():
        groups.setdefault(rs[0].category or "uncategorised", []).append(cid)
    out = []
    for cat, ids in groups.items():
        failing = [
            cid
            for cid in ids
            if cid not in scored
            or any(not c.passed for c in scored[cid])
            or any(r.unmet or r.outcome == "error" for r in by_case[cid])
        ]
        out.append(
            {
                "category": cat,
                "cases": len(ids),
                "clean": len(ids) - len(failing),
                "protected": cat in protected,
                "failing": failing,
            }
        )
    return out


def markdown(report: dict[str, Any]) -> str:
    verdict = "PASSED" if report["passed"] else "FAILED"
    lines = [
        f"## {report['agent']} evaluation: {verdict}",
        "",
        f"Prompt v{report['prompt_version']} (`{report['prompt_sha256'][:12]}`), golden set v{report['golden_version']}, "
        f"{report['cases']} cases"
        + (f" × {report['repeats']} attempts" if report.get("repeats", 1) > 1 else "")
        + f", {report['mode']} on {report['model']}. "
        f"Spent ${report['spent_usd']:.4f} of a ${report['cap_usd']:.2f} cap."
        + (
            f" Grader: rules `{report['grader']['rules_digest'][:12]}`, guardrails "
            f"`{report['grader']['guardrails_sha256'][:12]}`."
            if report.get("grader")
            else ""
        ),
        "",
        "Rates count cases (a case passes only if every attempt passed); the interval is 95 % (Wilson) over cases.",
        "",
        "| Metric | Rate | 95 % CI | Target | Met | Met at the CI edge | Attempt rate | Flaky | Failing cases |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["metrics"]:
        rate = "n/a" if row["rate"] is None else f"{row['rate']:.1%}"
        ci = row.get("ci95")
        edge = row.get("met_at_95")
        attempt = row.get("attempt_rate")
        lines.append(
            f"| {row['metric']} | {rate} | {f'{ci[0]:.0%}–{ci[1]:.0%}' if ci else ''} | {row['target'] or ''} | "
            f"{'yes' if row['met'] else 'NO'} | {'' if edge is None else ('yes' if edge else 'no')} | "
            f"{'' if attempt is None else f'{attempt:.1%}'} | {', '.join(row.get('flaky', []))} | "
            f"{', '.join(row['failing'])} |"
        )
    if cats := report.get("categories"):
        lines += [
            "",
            "| Category | Cases | Clean | Protected | Not clean |",
            "|---|---|---|---|---|",
        ]
        for c in cats:
            lines.append(
                f"| {c['category']} | {c['cases']} | {c['clean']} | {'yes' if c['protected'] else ''} | "
                f"{', '.join(c['failing'])} |"
            )
    if cost := report.get("cost"):
        per = cost["per_answer_usd"]
        per_clean = cost["per_clean_first_answer_usd"]
        lines += [
            "",
            f"Cost per model-written answer: {'n/a' if per is None else f'${per:.4f}'} ({cost['answers']} answers); "
            f"per answer right the first time: {'n/a' if per_clean is None else f'${per_clean:.4f}'} "
            f"({cost['clean_first_answers']}). Both include the spend on attempts that fell back.",
        ]
    if report.get("protected_missing"):
        lines += [
            "",
            f"Protected categories that no case has (each fails the run): {', '.join(report['protected_missing'])}",
        ]
    if report.get("protected_failed"):
        lines += [
            "",
            f"Protected cases not clean (each fails the run): {', '.join(report['protected_failed'])}",
        ]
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
