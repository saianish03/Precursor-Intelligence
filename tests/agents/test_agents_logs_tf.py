"""L5 (docs/AGENTS_PLAN.md): the BigQuery sink and the `llm_calls` view read the fields C2's call lines really have.

The view in infra/terraform/envs/prod/agents_logs.tf reads each field by name from the exported JSON payload; a field
renamed in logline.py would read as NULL forever, with no error anywhere. These tests read the .tf file as text.
"""

from __future__ import annotations

import re
import typing
from pathlib import Path

from precursorintelligence.agents.logline import CallLine

ROOT = Path(__file__).resolve().parents[2]
TF = (ROOT / "infra/terraform/envs/prod/agents_logs.tf").read_text(encoding="utf-8")

# Cloud Logging reads these two itself (severity becomes the entry's severity, the view's `severity` column); event is
# the sink's filter.
NOT_IN_VIEW = {"severity", "message", "event"}


def test_view_has_every_call_line_field() -> None:
    used = set(re.findall(r"\(p\.`?(\w+)`?\)", TF))
    assert used == set(CallLine.model_fields) - NOT_IN_VIEW


def test_sink_exports_only_call_lines() -> None:
    event = typing.get_args(CallLine.model_fields["event"].annotation)[0]
    assert re.findall(r'jsonPayload\.event=\\"(\w+)\\"', TF) == [event]
    assert "local.agents_log_filter" in TF  # the C4 metrics' service filter, so both read the same lines
