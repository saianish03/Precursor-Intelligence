"""``python -m precursorintelligence.agents.eval <agent>``: run one agent's golden set and write its report (J1).

    uv run --frozen --extra agents python -m precursorintelligence.agents.eval demo      # offline, free
    PI_LLM_EVAL_PAID=1 ... python -m precursorintelligence.agents.eval demo --live --cap-usd 0.5   # llm-eval only

Exit codes: 0 the report passed; 1 it failed (a target missed, a case expectation unmet, a case errored or wasn't run); 2 the run was refused
(``--live`` outside the llm-eval workflow, a cap above ``cost.max_cap_usd``, an unknown agent).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .harness import (
    PAID_ENV,
    LiveNotAllowed,
    build_report,
    check_live_allowed,
    load_suite,
    log_to_mlflow,
    markdown,
    run_suite,
    suite_dir,
    write_report,
)
from .metrics import load_eval_config
from .suite import load_golden


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m precursorintelligence.agents.eval",
        description="Run AGENT's golden set (evals/AGENT/golden.yaml), score it and write the report.",
    )
    p.add_argument("agent", help="the agent: a file in agents/eval/suites/")
    p.add_argument(
        "--live",
        action="store_true",
        help=f"call the real, billed model (the llm-eval workflow only; needs {PAID_ENV}=1)",
    )
    p.add_argument(
        "--cap-usd", type=float, help="hard cap on the run's spend (default: cost.default_cap_usd)"
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        choices=range(1, 6),
        help="attempts per case (a live model varies; the rates still count cases)",
    )
    p.add_argument("--out", type=Path, default=Path("eval-reports"), help="where the reports go")
    p.add_argument(
        "--evaluated-ref", help="the branch whose prompts and golden sets were evaluated (llm-eval)"
    )
    return p


def _run_url() -> str | None:
    if not os.environ.get("GITHUB_RUN_ID"):
        return None
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    return f"{server}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ['GITHUB_RUN_ID']}"


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cfg = load_eval_config()
    cap = cfg.cost.default_cap_usd if args.cap_usd is None else args.cap_usd
    try:
        if args.live:
            check_live_allowed()  # before anything else, so a refused run builds nothing
        if not 0 < cap <= cfg.cost.max_cap_usd:
            raise ValueError(f"--cap-usd must be above 0 and at most {cfg.cost.max_cap_usd}")
        suite = load_suite(args.agent)
    except (LiveNotAllowed, KeyError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2

    directory = suite_dir(args.agent)
    golden = load_golden(directory / "golden.yaml")
    results, facts = asyncio.run(
        run_suite(
            suite, golden, suite_dir=directory, live=args.live, cap_usd=cap, repeats=args.repeats
        )
    )
    report = build_report(
        suite,
        results,
        facts,
        cfg.targets_for(args.agent),
        evaluated_ref=args.evaluated_ref,
        run_url=_run_url(),
        protected=cfg.protected.get(args.agent, []),
    )
    files = write_report(report, args.out)
    log_to_mlflow(report, files)
    print(markdown(report))
    print(f"report: {files[0]}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
