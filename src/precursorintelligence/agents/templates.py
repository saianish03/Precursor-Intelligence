"""B9's building blocks for the fallback templates (docs/AGENTS_PLAN.md B9).

A template answers from the tool data alone when the model fails twice. It reads its evidence through ``deps.use``
(so the ledger has it), never calls the model, and ``run_agent`` puts its answer through the same checks as a model
answer (B3 to B8): one that fails is never served (``runner.FallbackInvalid``). These helpers write the plain,
fixed sentences every template shares, worded to pass those checks: numbers copied from the records (rounded as
``configs/agents_numbers.yaml`` allows), directions from the SHAP sign, risk by decile and percentile only.

Each agent's own template comes with the agent (F3, the Agent 2 port, H3, I3); ``testing.check_fallback`` is the
test every template must pass.
"""

from __future__ import annotations

from collections.abc import Sequence

from .outputs import Driver
from .tools.evidence import Citation, FacilityScore, Reason


def ordinal(n: int) -> str:
    """1st, 2nd, 3rd, 4th, 11th, 12th, 13th, 21st."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def risk_sentence(score: FacilityScore) -> str:
    """The facility's risk by decile and percentile, and its probability as a whole percent."""
    return (
        f"In decile {score.risk_decile} of 10 this month, at the {ordinal(round(score.risk_percentile))} percentile "
        f"of facilities, with a {round(100 * score.p)}% chance of a serious health citation within 12 months."
    )


def drivers_from(reasons: Sequence[Reason]) -> list[Driver]:
    """The drivers the reasons state: those that raise the risk first, then those that lower it, each by rank."""
    ordered = sorted(reasons, key=lambda r: (r.direction != "raises", r.rank))
    return [Driver.from_reason(r) for r in ordered]


def _listed(reasons: Sequence[Reason]) -> str:
    return ", ".join(
        f"{r.label} ({r.feature_value})" if r.feature_value else r.label for r in reasons
    )


def drivers_sentence(reasons: Sequence[Reason]) -> str:
    """ "Raises the risk: A (7), B (3); lowers it: C (4.1)." Each part names its drivers with their values."""
    ordered = drivers_from(reasons)
    by_id = {r.evidence_id: r for r in reasons}
    up = [by_id[d.evidence_id] for d in ordered if d.direction == "raises"]
    down = [by_id[d.evidence_id] for d in ordered if d.direction == "lowers"]
    parts = []
    if up:
        parts.append(f"Raises the risk: {_listed(up)}")
    if down:
        parts.append(f"{'lowers' if up else 'Lowers'} it: {_listed(down)}")
    return (
        ("; ".join(parts) + ".")
        if parts
        else "No drivers are recorded for this facility this month."
    )


def citations_sentence(citations: Sequence[Citation]) -> str:
    """The health citations in the evidence, newest first: tag, scope and severity, survey date."""
    if not citations:
        return "No health citations are in the evidence."
    newest = sorted(citations, key=lambda c: c.survey_date, reverse=True)
    listed = "; ".join(
        f"{c.ftag} at scope and severity {c.scope_severity}, surveyed {c.survey_date.isoformat()}"
        for c in newest
    )
    noun = "citation" if len(citations) == 1 else "citations"
    return f"{len(citations)} health {noun} in the evidence: {listed}."
