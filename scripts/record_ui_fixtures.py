"""Record the frontend's fixtures from real data: the API responses the React app reads (frontend/src/api/openapi.yaml),
built from one scored month in GCS. Run on a laptop with read access to the data bucket:

    uv run --extra pipeline --extra agents python scripts/record_ui_fixtures.py --root precursor-intel-mlops-data --v 2026-11

It only reads GCS and writes frontend/fixtures/, and calls no model. The model page's data (status, evaluation, gates) comes from the
agents' current evidence build (agents/evidence/_current.json, written by build-evidence), the files the API serves. The ids follow the evidence tools (agents/tools/evidence.py) so a
fixture's evidence ids are the ones the live API returns. Agent 1's briefs (``brief/<ccn>-<question type>.json``)
are the ones ``POST /facilities/{ccn}/brief`` serves when the model's answer fails its checks: the fallback template
(B9) over the same evidence build, through ``run_agent`` with a scripted model that never answers, so they are real
records and cost nothing (``fallback`` is true in every one). Agent 3's report (``ops_report.json``, what
``GET /ops/report`` serves) is recorded the same way.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, get_args

import gcsfs
import polars as pl

from precursorintelligence.agents.cache import InMemoryAnswerCache
from precursorintelligence.agents.corpus import DEFAULT_PREFIX, load_corpus
from precursorintelligence.agents.counter import InMemoryDailyCounter
from precursorintelligence.agents.evidence_holder import EvidenceHolder
from precursorintelligence.agents.evidence_retriever import AGENT_NAME as RETRIEVER
from precursorintelligence.agents.evidence_retriever import corpus_data_version, evidence_retriever
from precursorintelligence.agents.facility_investigation import QuestionType, brief_request
from precursorintelligence.agents.model import ModelPair
from precursorintelligence.agents.model_ops import model_ops
from precursorintelligence.agents.portfolio_briefing import PortfolioTools, portfolio_briefing
from precursorintelligence.agents.prebuild import load_demo_book
from precursorintelligence.agents.runner import Runtime, run_agent
from precursorintelligence.agents.settings import load_agents_settings
from precursorintelligence.agents.testing import ScriptedChatModel, say
from precursorintelligence.agents.tools.ops import OpsTools
from precursorintelligence.common.config import load_agents_config, load_ml_config
from precursorintelligence.common.io.object_store import FsspecObjectStore
from precursorintelligence.evidence.ops_view import ops_view

OUT = Path(__file__).resolve().parents[1] / "frontend" / "fixtures"
LIST_ROWS = 500  # the facility list fixture keeps the riskiest rows, and the demo book's; the README says so
# the demo book (Agent 4's recorded brief is of it), kept in the list so the fixture view agrees with that brief
DEMO_BOOK = load_demo_book(Path(__file__).resolve().parents[1] / "configs" / "demo_book.yaml")
DIGITS = 12  # recorded answers' floats: summation order moves the 17th digit between machines
# the frontend's tests read these facilities by CCN, so every recording keeps them (the README says so)
TEST_CCNS = ("145938", "445331", "555806")
# the evidence search's example questions (frontend/src/features/regulations), and one it should abstain on
SEARCHES = (
    "What does F689 say about supervision to prevent accidents?",
    "What does F0880 require for an infection prevention and control program?",
    "A nursing home must protect each resident from abuse and neglect by anybody.",
    "What premium should we charge this facility?",
)
MONTHS = (
    36  # dated in (cutoff - 36 months, cutoff], as build-evidence (configs/agents.yaml evidence)
)


def months_before(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 - months, 12)
    return date(y, m + 1, 1)


def read(fs: gcsfs.GCSFileSystem, key: str) -> pl.DataFrame:
    with fs.open(key, "rb") as f:
        return pl.read_parquet(f)


def read_json(fs: gcsfs.GCSFileSystem, key: str) -> Any:
    with fs.open(key, "rb") as f:
        return json.load(f)


def write(name: str, value: Any) -> None:
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, default=str, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        required=True,
        help="the bucket, which holds scores/, silver/, gold/ and agents/evidence/ (the evidence is always at the bucket "
        "root, so a prefix such as ml-dev/ finds no pointer)",
    )
    ap.add_argument("--v", required=True)
    ap.add_argument(
        "--ccn", action="append", default=[], help="extra facilities to record a profile for"
    )
    a = ap.parse_args()
    fs, root, v = gcsfs.GCSFileSystem(), a.root.rstrip("/"), a.v

    raw_manifest = fs.cat(f"{root}/scores/v={v}/scores_manifest.json")
    manifest = json.loads(raw_manifest)
    current = read_json(fs, f"{root}/agents/evidence/_current.json")
    # The ops files must come from the evidence build of these exact scores: a re-scored month (a manual promote or
    # a rollback before build-evidence reruns) or an ml-dev/ fallback build shares the month but not the manifest.
    if (
        current["v"] != v
        or hashlib.sha256(raw_manifest).hexdigest() != current["scores_manifest_sha256"]
    ):
        raise SystemExit(
            f"the current evidence build ({current['v']}, build {current['build']}) isn't for these scores of {v}: "
            "run build-evidence first"
        )
    ops_dir = f"{root}/agents/evidence/v={v}/build={current['build']}"
    status = read_json(fs, f"{ops_dir}/ops_status.json")
    evaluation = read_json(fs, f"{ops_dir}/ops_evaluation.json")
    gates = read_json(fs, f"{ops_dir}/ops_gates.json")
    label = manifest["label"]
    scores = read(fs, f"{root}/scores/v={v}/facility_scores.parquet").rename({f"p_{label}": "p"})
    reasons = read(fs, f"{root}/scores/v={v}/facility_reasons.parquet")
    chains = read(fs, f"{root}/scores/v={v}/chain_scores.parquet")
    ident = read(fs, f"{root}/gold/dim_facility_latest/part-0.parquet")
    cutoff = date.fromisoformat(f"{v}-01")
    start = months_before(cutoff, MONTHS)
    cites = read(fs, f"{root}/silver/citations_by_vintage/vintage={v}/part-0.parquet").filter(
        (pl.col("survey_date") > start) & (pl.col("survey_date") <= cutoff)
    )
    pens = read(fs, f"{root}/silver/penalties_by_vintage/vintage={v}/part-0.parquet").filter(
        (pl.col("penalty_date") > start) & (pl.col("penalty_date") <= cutoff)
    )

    rows = scores.join(
        ident.select("ccn", "provider_name", "provider_address", "city", "zip", "chain_name"),
        on="ccn",
        how="left",
    ).join(read_beds(fs, root, v), on="ccn", how="left")
    rows = rows.sort("p", descending=True)

    data_as_of = {
        "v": v,
        "score_month": f"{v}-01",
        "model_version": manifest["model_version"],
        "gold_run_id": manifest["gold_run_id"],
    }
    write(
        "status.json",
        {
            **data_as_of,
            "model_name": manifest["model_name"],
            "candidate": manifest["candidate"],
            "scored_at": manifest["scored_at"],
            "gold_verified": manifest["gold_verified"],
            "stale_refresh": manifest["stale_refresh"],
            "n_facilities": scores.height,
            "flags": status.get("flags", []),
            "decision": status.get("decision"),
            "base_rate": evaluation["candidates"][evaluation["selected"]]["ranking"]["base_rate"],
        },
    )

    def item(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "ccn": r["ccn"],
            "name": r["provider_name"],
            "city": r["city"],
            "state": r["state"],
            "chain_id": r["chain_id"],
            "chain_name": r["chain_name"],
            "beds": r["certified_beds"],
            "p": r["p"],
            "risk_percentile": r["risk_percentile"],
            "risk_decile": r["risk_decile"],
        }

    kept = rows.with_row_index().filter(
        (pl.col("index") < LIST_ROWS) | pl.col("ccn").is_in(DEMO_BOOK)
    )
    listed = [item(r) for r in kept.drop("index").iter_rows(named=True)]
    write("facilities.json", {"total_in_month": rows.height, "items": listed})
    deciles = scores.group_by("risk_decile").agg(
        pl.len().alias("n"), pl.col("p").mean().round(12).alias("mean_p")
    )
    states = scores.group_by("state").agg(
        pl.len().alias("n"),
        (pl.col("risk_decile") == 1).sum().alias("n_top_decile"),
        pl.col("p").mean().round(12).alias("mean_p"),
    )
    write(
        "overview.json",
        {
            "data_as_of": data_as_of,
            "deciles": deciles.sort("risk_decile").to_dicts(),
            "states": states.sort(["n_top_decile", "state"], descending=[True, False]).to_dicts(),
            "riskiest": listed[:25],
            "chains": chains.sort("expected_facilities_with_event", descending=True)
            .head(10)
            .join(
                ident.select("chain_id", "chain_name")
                .sort("chain_id", "chain_name", nulls_last=True)
                .unique("chain_id", keep="first"),
                on="chain_id",
                how="left",
            )
            .drop("model_version", "gold_run_id", "ml_run_id", "score_month")
            .to_dicts(),
        },
    )

    median = rows.filter(pl.col("risk_decile") == 5).row(0, named=True)["ccn"]
    low = rows.filter(pl.col("risk_decile") == 10).row(0, named=True)["ccn"]
    no_chain = rows.filter(pl.col("chain_id").is_null()).row(0, named=True)["ccn"]
    profiled = list(
        dict.fromkeys([*rows["ccn"].head(3).to_list(), median, low, no_chain, *TEST_CCNS, *a.ccn])
    )
    for ccn in profiled:
        r = rows.filter(pl.col("ccn") == ccn).row(0, named=True)
        write(
            f"facility/{ccn}.json", profile(r, item(r), reasons, cites, pens, chains, data_as_of, v)
        )
    asyncio.run(record_answers(root, profiled, data_as_of))

    oe_abs_max = load_ml_config().bias.oe_abs_max
    write(
        "ops.json",
        ops_view(status, evaluation, gates, oe_abs_max=oe_abs_max),
    )
    print(f"wrote {OUT} for {v}: {len(listed)} list rows of {rows.height}")


async def record_answers(root: str, ccns: list[str], data_as_of: dict[str, Any]) -> None:
    """The agents' fallback answers, each as its endpoint's body (``FacilityBrief.of``, ``OpsReportBody.of``,
    ``PortfolioBrief.of``: the answer's fields with the full data version): each facility's brief for every question
    type, Agent 3's report (``ops_report.json``), Agent 4's brief of the demo book (``portfolio_brief.json``, its
    CCNs in ``portfolio_book.json``) and Agent 2's answer to each of ``SEARCHES`` (``evidence_search.json``, as
    ``POST /evidence/search`` answers: with the corpus and prompt versions). The current evidence build was checked
    against these scores above."""
    settings = load_agents_settings()
    never_answers = ScriptedChatModel(steps={"*": [say("No answer.")] * 1000})
    runtime = Runtime(
        settings=settings,
        model=ModelPair(primary=never_answers, primary_id=settings.model.primary),
        cache=InMemoryAnswerCache(),
        counter=InMemoryDailyCounter(run_cap=1000, spend_stop_usd=1.0),
    )
    holder = EvidenceHolder(
        FsspecObjectStore(f"gs://{root}"),
        load_agents_config().evidence.prefix,
        timeout_s=60,
        recheck_s=3600,
    )
    evidence = await holder.get()
    for ccn in ccns:
        for question_type in get_args(QuestionType):
            req = brief_request(evidence.tools, evidence.data, ccn, question_type)
            out = await run_agent(
                runtime,
                req.definition,
                req.raw_input,
                data=req.data,
                tools=req.tools,
                request_id="fixture",
            )
            if not out.output.fallback:
                raise SystemExit(
                    f"the brief of {ccn} ({question_type}) isn't the fallback template's"
                )
            write(f"brief/{ccn}-{question_type}.json", answer_body(out.output, data_as_of))
    report = await run_agent(
        runtime,
        model_ops(),
        {},
        data=evidence.data,
        tools=OpsTools(evidence.source, timeout_s=60),
        request_id="fixture",
    )
    if not report.output.fallback:
        raise SystemExit("the ops report isn't the fallback template's")
    write("ops_report.json", answer_body(report.output, data_as_of))
    portfolio = await run_agent(
        runtime,
        portfolio_briefing(),
        {"ccns": DEMO_BOOK},
        data=evidence.data,
        tools=PortfolioTools(evidence.tools),
        request_id="fixture",
    )
    if not portfolio.output.fallback:
        raise SystemExit("the portfolio brief isn't the fallback template's")
    write("portfolio_book.json", DEMO_BOOK)
    write("portfolio_brief.json", answer_body(portfolio.output, data_as_of))
    corpus = load_corpus(FsspecObjectStore(f"gs://{root}"), prefix=DEFAULT_PREFIX)
    searches = []
    for question in SEARCHES:
        found = await run_agent(
            runtime,
            evidence_retriever(),
            {"question": question, "as_of": None},
            data=corpus_data_version(corpus),
            tools=corpus,
            request_id="fixture",
        )
        if not found.output.fallback:
            raise SystemExit(f"the answer to {question!r} isn't the search alone's")
        searches.append(
            {
                **rounded(found.output.model_dump(mode="json")),
                "corpus_version": corpus.version,
                "prompt_version": runtime.prompt(RETRIEVER).version,
            }
        )
    write("evidence_search.json", searches)


def answer_body(output: Any, data_as_of: dict[str, Any]) -> dict[str, Any]:
    return {
        **rounded(output.model_dump(mode="json", exclude={"data_as_of"})),
        "data_as_of": data_as_of,
    }


def rounded(value: Any) -> Any:
    """``value`` with every float rounded to ``DIGITS`` places, so a re-recording is identical on any machine."""
    if isinstance(value, float):
        return round(value, DIGITS)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return value


def read_beds(fs: gcsfs.GCSFileSystem, root: str, v: str) -> pl.DataFrame:
    p = read(fs, f"{root}/silver/provider_by_vintage/vintage={v}/part-0.parquet")
    return p.select("ccn", "certified_beds")


def profile(
    r: dict[str, Any],
    row: dict[str, Any],
    reasons: pl.DataFrame,
    cites: pl.DataFrame,
    pens: pl.DataFrame,
    chains: pl.DataFrame,
    data_as_of: dict[str, Any],
    v: str,
) -> dict[str, Any]:
    ccn = r["ccn"]
    rs = reasons.filter(pl.col("ccn") == ccn).sort(["direction", "rank"], descending=[True, False])
    cs = (
        cites.filter(pl.col("ccn") == ccn)
        .sort(["survey_date", "ftag"], descending=[True, False])
        .unique(["survey_date", "ftag"], keep="first", maintain_order=True)
    )
    ps = (
        pens.filter(pl.col("ccn") == ccn)
        .sort(
            ["penalty_date", "penalty_type", "fine_amount", "payment_denial_start_date", "dup_seq"],
            nulls_last=True,
        )
        .with_columns(
            pl.int_range(1, pl.len() + 1).over(["penalty_date", "penalty_type"]).alias("_n")
        )
        .sort(["penalty_date", "penalty_type", "_n"], descending=[True, False, False])
    )
    chain = chains.filter(pl.col("chain_id") == r["chain_id"]).to_dicts() if r["chain_id"] else []
    return {
        "data_as_of": data_as_of,
        "facility": {**row, "address": r.get("provider_address"), "zip": r["zip"]},
        "score": {
            "evidence_id": f"score:{ccn}:{v}",
            "p": r["p"],
            "risk_percentile": r["risk_percentile"],
            "risk_decile": r["risk_decile"],
        },
        "reasons": [
            {
                "evidence_id": f"reason:{ccn}:{v}:{x['direction']}:{x['rank']}",
                "direction": x["direction"],
                "rank": x["rank"],
                "feature": x["feature"],
                "label": x["label"],
                "feature_value": x["feature_value"],
                "contribution_logodds": x["contribution_logodds"],
            }
            for x in rs.iter_rows(named=True)
        ],
        "citations": [
            {
                "evidence_id": f"citation:{ccn}:{x['survey_date'].isoformat()}:{x['ftag']}",
                "survey_date": x["survey_date"],
                "ftag": x["ftag"],
                "deficiency_category": x["deficiency_category"],
                "scope_severity": x["scope_severity"],
                "is_standard": x["is_standard"],
                "is_complaint": x["is_complaint"],
                "correction_date": x["correction_date"],
            }
            for x in cs.iter_rows(named=True)
        ],
        "penalties": [
            {
                "evidence_id": f"penalty:{ccn}:{x['penalty_date'].isoformat()}:"
                f"{str(x['penalty_type']).lower().replace(' ', '_')}:{x['_n']}",
                "penalty_date": x["penalty_date"],
                "penalty_type": x["penalty_type"],
                "fine_amount": x["fine_amount"],
                "payment_denial_start_date": x["payment_denial_start_date"],
                "payment_denial_length_days": x["payment_denial_length_days"],
            }
            for x in ps.iter_rows(named=True)
        ],
        "chain": (
            {
                "evidence_id": f"chain:{r['chain_id']}:{v}",
                **{
                    k: chain[0][k]
                    for k in (
                        "chain_id",
                        "n_facilities",
                        "beds",
                        "expected_facilities_with_event",
                        "p_any_event",
                        "bed_weighted_mean_p",
                        "max_p",
                        "worst_ccn",
                        "share_top_decile",
                    )
                },
            }
            if chain
            else None
        ),
    }


if __name__ == "__main__":
    main()
