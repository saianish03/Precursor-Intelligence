"""C4 (docs/AGENTS_PLAN.md): the Terraform metrics read the fields C2's log lines really have.

The log-based metrics in infra/terraform/envs/prod/observability.tf match jsonPayload fields by name; a renamed field
in logline.py (or in the API's access-request line, ``AccessRequestLine``) would leave a metric counting nothing, with
no error anywhere. These tests read the .tf file as text.
"""

from __future__ import annotations

import re
import typing
from pathlib import Path

import yaml
from backend.app.routers.accounts import AccessRequestLine

from precursorintelligence.agents.logline import CallLine, RunLine, call_line
from precursorintelligence.agents.runner import CallLog

ROOT = Path(__file__).resolve().parents[2]
TF = (ROOT / "infra/terraform/envs/prod/observability.tf").read_text(encoding="utf-8")

OUTCOMES = set(typing.get_args(RunLine.model_fields["outcome"].annotation))
EVENTS = {
    typing.get_args(CallLine.model_fields["event"].annotation)[0],
    typing.get_args(RunLine.model_fields["event"].annotation)[0],
    typing.get_args(AccessRequestLine.model_fields["event"].annotation)[0],
}


def _default(variable: str) -> str:
    block = re.search(rf'variable "{variable}" {{(.*?)\n}}', TF, re.S)
    assert block, variable
    value = re.search(r"^\s*default\s*=\s*(\S+)", block.group(1), re.M)
    assert value, variable
    return value.group(1)


def test_every_jsonpayload_field_is_a_log_line_field() -> None:
    fields = (
        set(CallLine.model_fields) | set(RunLine.model_fields) | set(AccessRequestLine.model_fields)
    )
    used = set(re.findall(r"jsonPayload\.(\w+)", TF))
    assert used, "no jsonPayload fields found"
    assert used <= fields, used - fields


def test_event_names_match_the_log_lines() -> None:
    used = set(re.findall(r'jsonPayload\.event=\\"(\w+)\\"', TF))
    assert used == EVENTS


def test_outcomes_in_queries_are_run_outcomes() -> None:
    used: set[str] = set()
    for value in re.findall(r'outcome=~?\\?"([\w|]+)\\?"', TF):
        used |= set(value.split("|"))
    assert {"fallback", "error", "capped"} <= used
    assert used <= OUTCOMES, used - OUTCOMES


def test_error_filter_matches_call_line_severity() -> None:
    # The errors metric matches severity WARNING on llm_call lines; that must stay "has an error".
    assert typing.get_args(CallLine.model_fields["severity"].annotation) == ("INFO", "WARNING")
    assert 'severity=\\"WARNING\\"' in TF


def test_budget_matches_the_runtime_config() -> None:
    cfg = yaml.safe_load((ROOT / "configs/agents_runtime.yaml").read_text(encoding="utf-8"))
    assert float(_default("agents_daily_budget_usd")) == cfg["cost_control"]["daily_spend_stop_usd"]


def test_alert_defaults() -> None:
    # The C4 alert levels: fallbacks over 5% of at least 20 runs an hour; spend at 75% of the daily budget.
    assert float(_default("fallback_alert_rate")) == 0.05
    assert int(_default("fallback_alert_min_runs")) == 20
    assert float(_default("spend_alert_fraction")) == 0.75


def test_alerts_reach_the_teams_email_channels() -> None:
    # The five team members' email channels, made by hand in the console (addresses stay out of this repository). An
    # empty list opens incidents in the console and notifies no one.
    block = re.search(r'variable "alert_notification_channels" {(.*?)\n}', TF, re.S)
    assert block
    channels = re.findall(
        r'"(projects/precursor-intel-mlops/notificationChannels/\d+)"', block.group(1)
    )
    assert len(channels) == len(set(channels)) == 5


def test_access_requests_also_reach_the_project_email() -> None:
    # Access requests are read from the project's shared inbox, so that alert also emails the "Precursor team" channel,
    # which the other alerts don't.
    block = re.search(r'variable "access_request_notification_channels" {(.*?)\n}', TF, re.S)
    assert block
    extra = re.findall(
        r'"(projects/precursor-intel-mlops/notificationChannels/\d+)"', block.group(1)
    )
    assert extra == ["projects/precursor-intel-mlops/notificationChannels/3643481276660988373"]
    alert = re.search(
        r'resource "google_monitoring_alert_policy" "api_access_request" {(.*?)\n}', TF, re.S
    )
    assert alert
    assert (
        "notification_channels = concat(var.alert_notification_channels, "
        "var.access_request_notification_channels)" in alert.group(1)
    )


def test_a_call_line_is_warning_exactly_when_it_has_an_error() -> None:
    # The errors metric counts WARNING llm_call lines, so call_line itself must set WARNING iff there is an error.
    base = dict(
        agent="demo", prompt_version=1, model="m", request_id="r", parent=None, call=1, phase="answer",
        input_tokens=10, output_tokens=5, cost_usd=0.001, latency_ms=12.0, estimated=False, tool_calls=0,
    )  # fmt: skip
    assert call_line(CallLog(**base, error=None)).severity == "INFO"
    assert call_line(CallLog(**base, error="ModelCallFailed: timeout")).severity == "WARNING"


def test_every_alert_email_has_its_own_subject_line() -> None:
    """Cloud Monitoring's default subject ends "on <resource>", which these aggregated PromQL queries can't fill: the
    emails read "... on __missing__" without a subject of their own."""
    policies = re.findall(
        r'resource "google_monitoring_alert_policy" "(\w+)" \{(.*?)\n\}', TF, re.S
    )
    assert len(policies) == 6
    for name, body in policies:
        subject = re.search(r'subject\s*=\s*"([^"]+)"', body)
        assert subject, name
        assert subject.group(1).startswith(("[Precursor Agents] ", "[Precursor API] ")), name
        assert len(subject.group(1).encode()) <= 255, name


def test_the_mail_alert_matches_the_line_a_failed_send_prints(caplog) -> None:
    # welcome.send's warning is a plain stderr line (no handler), so the metric matches its text, not a JSON field
    import smtplib

    from backend.app import welcome

    class Refusing:
        def __init__(self, *a: object, **k: object) -> None:
            raise smtplib.SMTPAuthenticationError(535, b"no")

    class App:
        class state:
            mail_account = ("resend", "key")
            mail_server = ("smtp.resend.com", 587)
            mail_from = "no-reply@precursor.site"
            mail_reply_to = None
            smtp = Refusing

    with caplog.at_level("WARNING"):
        assert (
            welcome.send(
                App,
                lambda s: welcome.reset_message("a@b.c", s, "x", "y"),
                "password reset",
                "an account",
            )
            is False
        )
    (line,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    match = re.search(
        r'resource "google_logging_metric" "api_mail_failures" \{.*?filter\s*=\s*"(.*?)"\n',
        TF,
        re.S,
    )
    assert match, "api_mail_failures filter"
    (needle,) = re.findall(r'textPayload:\\"(.*?)\\"', match.group(1))
    assert needle in line and "a@b.c" not in line  # the address never reaches the logs
    alert = re.search(
        r'resource "google_monitoring_alert_policy" "api_mail_failed" \{(.*?)\n\}', TF, re.S
    )
    assert alert and "var.alert_notification_channels" in alert.group(1)
