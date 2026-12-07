"""Pipeline alerts by email (docs/runbooks/airflow-local.md §3.1): a failed DAG run, a failed release_lock (which leaves
the run green), new error anomalies on a run, and new CMS columns that silver dropped. The Airflow callbacks
that call this live in dags/utils/alerts.py.

SMTP settings come from the environment (docker/airflow-local/.env, never committed): PI_ALERT_EMAIL_TO
(comma-separated), PI_ALERT_SMTP_HOST, PI_ALERT_SMTP_PORT (587 = STARTTLS, 465 = TLS), PI_ALERT_SMTP_USER,
PI_ALERT_SMTP_PASSWORD (for Gmail an app password), PI_ALERT_EMAIL_FROM (default: the user). No recipient
means nothing is sent, so tests and laptop runs stay quiet. The standard library only (smtplib, TLS always),
so the Airflow image needs no extra dependency: it carries this package and imports only this module. Sending
never raises: a lost alert is logged, and never fails a task or hides the run's own state.
"""

from __future__ import annotations

import logging
import os
import smtplib
import ssl
from email.message import EmailMessage
from typing import Any

TO_ENV = "PI_ALERT_EMAIL_TO"
# A pipeline container's exit codes (ingestion/pipeline.py, plus 137 from Docker), as alerts name them.
EXIT_KINDS = {
    1: "error",
    2: "data or validation failure",
    3: "config or usage error",
    137: "killed, usually out of memory",
}
log = logging.getLogger(__name__)


def _deliver(msg: EmailMessage, host: str, port: int, user: str, password: str) -> None:
    tls = ssl.create_default_context()
    if port == 465:
        smtp: smtplib.SMTP = smtplib.SMTP_SSL(host, port, timeout=20, context=tls)
    else:
        smtp = smtplib.SMTP(host, port, timeout=20)
        smtp.starttls(context=tls)  # never send credentials or alerts in clear text
    with smtp:
        if user:
            smtp.login(user, password)
        smtp.send_message(msg)


def send(subject: str, body: str) -> bool:
    """Email the alert; False when no recipient is set or sending failed. Credentials are never logged."""
    env = os.environ
    to = [a.strip() for a in env.get(TO_ENV, "").split(",") if a.strip()]
    if not to:
        log.info("alert not sent (%s unset): %s", TO_ENV, subject)
        return False
    host, user = (
        env.get("PI_ALERT_SMTP_HOST", "").strip(),
        env.get("PI_ALERT_SMTP_USER", "").strip(),
    )
    if not host:
        log.warning("alert not sent: PI_ALERT_SMTP_HOST unset: %s", subject)
        return False
    try:
        msg = EmailMessage()
        msg["Subject"], msg["To"] = subject, ", ".join(to)
        msg["From"] = env.get("PI_ALERT_EMAIL_FROM", "").strip() or user
        msg.set_content(body)
        port = int(env.get("PI_ALERT_SMTP_PORT") or 587)
        _deliver(msg, host, port, user, env.get("PI_ALERT_SMTP_PASSWORD", ""))
    except Exception as exc:  # noqa: BLE001 (an alert must never fail the caller)
        log.warning("alert not sent (%s): %s", exc.__class__.__name__, subject)
        return False
    log.info("alert sent to %d recipient(s): %s", len(to), subject)
    return True


def exit_text(code: int | None) -> str:
    if code is None:
        return "no exit code (timed out, or failed outside the container)"
    return f"exit {code} ({EXIT_KINDS.get(code, 'unknown')})"


def dag_failure_alert(
    dag_id: str,
    run_id: str,
    failed: list[tuple[str, int | None, int | None, str]],
    reason: str | None,
) -> tuple[str, str]:
    """(subject, body). `failed`: (task_id, map_index, exit code, log link) of each failed task."""
    labels = [t if i is None else f"{t}[{i}]" for t, i, _, _ in failed]
    subject = f"[{dag_id}] run failed: {', '.join(labels) or 'see the run'}"
    lines = [f"DAG {dag_id}: run {run_id} failed."]
    if reason:
        lines.append(f"Reason: {reason}")
    lines.append("")
    for label, (_, _, code, link) in zip(labels, failed, strict=True):
        lines += [f"- {label}: {exit_text(code)}", f"  log: {link}"]
    if not failed:
        lines.append("No failed task found: see the run in the Airflow UI.")
    return subject, "\n".join(lines)


def anomalies_alert(
    dag_id: str, run_id: str, lines: list[str], limit: int = 20
) -> tuple[str, str] | None:
    """(subject, body) for a run's new error anomalies (`precursor-ingest anomalies --new-only`); None if none."""
    if not lines:
        return None
    what = f"{len(lines)} new error {'anomaly' if len(lines) == 1 else 'anomalies'}"
    body = [
        f"DAG {dag_id}: run {run_id} recorded {what}. They do not fail the run; it continues.",
        "",
        *(f"- {line[:300]}" for line in lines[:limit]),
    ]
    if len(lines) > limit:
        body.append(f"... and {len(lines) - limit} more (the anomalies table)")
    return f"[{dag_id}] {what}", "\n".join(body)


def new_headers_alert(
    dag_id: str, run_id: str, lines: list[str], limit: int = 20
) -> tuple[str, str] | None:
    """(subject, body) for the silver partitions built without new CMS headers (`precursor-pipeline silver`,
    spec §3.2: additive schema drift); None if none."""
    if not lines:
        return None
    what = (
        f"new CMS columns in {len(lines)} silver {'partition' if len(lines) == 1 else 'partitions'}"
    )
    body = [
        f"DAG {dag_id}: run {run_id} built silver without columns the column map doesn't know. "
        "It does not fail the run; it continues.",
        "Bronze keeps them. To use one, map it in configs/column_map.yaml; otherwise add it to the table's "
        "`ignored:` list. Either stops this alert.",
        "",
        *(f"- {line[:300]}" for line in lines[:limit]),
    ]
    if len(lines) > limit:
        body.append(f"... and {len(lines) - limit} more (02_unmapped_headers.csv)")
    return f"[{dag_id}] {what}", "\n".join(body)


def ml_run_alert(dag_id: str, run_id: str, summary: dict[str, Any]) -> tuple[str, str]:
    """(subject, body) for every cms_nh_ml run (ML spec §12.3): `monitor`'s summary JSON, or `decide`'s on SKIP.
    A hold, a flag or a re-tune request says so in the subject."""
    decision = summary.get("decision", "?")
    v = summary.get("v") or "?"
    state = []
    if summary.get("gate_outcome") == "hold":
        state.append(f"held ({', '.join(summary.get('failed_gates') or []) or 'see gates'})")
    if summary.get("flags"):
        state.append(f"{len(summary['flags'])} flag(s)")
    if summary.get("retune_requested"):
        state.append("re-tune requested")
    subject = f"[{dag_id}] {decision} {v}" + (f": {'; '.join(state)}" if state else "")
    lines = [
        f"DAG {dag_id}: run {run_id}.",
        f"Decision: {decision}" + (f" ({summary['reason']})" if summary.get("reason") else ""),
        f"Gold: {summary.get('gold_run_id')} (V {v}, V_L {summary.get('v_labels')}, "
        f"verified {summary.get('gold_verified')})",
    ]
    if "model_version" in summary or "champion_version" in summary:
        version = summary.get("model_version", summary.get("champion_version"))
        lines.append(f"Champion: {summary.get('model_name') or ''} version {version}")
    if summary.get("gate_outcome"):
        lines.append(
            f"Gate: {summary['gate_outcome']}, failed {summary.get('failed_gates') or 'none'}"
        )
    if "n_facilities" in summary:
        lines.append(f"Scored facilities: {summary['n_facilities']}")
    for metric, iv in (summary.get("headline") or {}).items():
        lines.append(
            f"Test {metric}: {iv.get('estimate'):.4f} (95% CI {iv.get('ci_low'):.4f} to {iv.get('ci_high'):.4f})"
            if all(iv.get(k) is not None for k in ("estimate", "ci_low", "ci_high"))
            else f"Test {metric}: {iv}"
        )
    drift = summary.get("score_drift")
    if drift:
        lines.append(
            f"Score drift: {drift['prev_month']} -> {v}, PSI {drift['psi']:.4f}, mean p "
            f"{drift['mean_prev']:.4f} -> {drift['mean']:.4f} ({drift['mean_shift']:+.4f})"
            if drift.get("prev_month")
            else "Score drift: no previous month to compare"
        )
    for month, t in (summary.get("performance_trend") or {}).items():
        parts = [
            f"vs median {t['median_earlier']:.2f} of {t['n_earlier']} earlier months"
            if t["n_earlier"]
            else "no earlier months"
        ]
        if t.get("development"):
            parts.append("a development month, never flagged")
        elif t["flagged"]:
            parts.append("flagged")
        lines.append(f"Performance trend {month}: lift {t['lift']:.2f}, {', '.join(parts)}")
    if summary.get("skew_scope") not in (None, "full"):
        lines.append(f"Skew check: {summary['skew_scope']}")
    lines.append(f"Flags: {', '.join(summary.get('flags') or []) or 'none'}")
    if summary.get("note"):
        lines.append(summary["note"])
    return subject, "\n".join(lines)
