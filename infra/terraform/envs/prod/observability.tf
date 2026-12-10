# C4 (docs/AGENTS_PLAN.md): the agents' metrics, alerts and dashboard, from the JSON lines C2 writes to stdout
# (src/precursorintelligence/agents/logline.py). On Cloud Run each line is a log entry with the fields under
# jsonPayload: one `llm_call` line per model call and one `agent_run` line per agent run.
#
# The service is matched by name only, so this file needs nothing from the resource that creates it: the metrics exist
# from the first apply and start counting when precursor-api writes its first line. A log-based metric counts only
# entries written after it was created. tests/agents/test_observability_tf.py checks that every field used here is a
# field of CallLine or RunLine, and that the budget below matches configs/agents_runtime.yaml.
#
# This file's variables live here, not in variables.tf, so the two can change apart.

variable "agents_daily_budget_usd" {
  description = "The agents' daily spend stop: must equal cost_control.daily_spend_stop_usd in configs/agents_runtime.yaml (a test checks)."
  type        = number
  default     = 10.0
}

variable "spend_alert_fraction" {
  description = "The spend alert fires at this fraction of agents_daily_budget_usd, before D3's spend stop refuses runs at the full budget."
  type        = number
  default     = 0.75
}

variable "fallback_alert_rate" {
  description = "The fallback alert fires when more than this share of the last hour's runs that reached the model fell back."
  type        = number
  default     = 0.05
}

variable "fallback_alert_min_runs" {
  description = "The fallback alert needs at least this many runs that reached the model in the last hour; with fewer, one fallback reads as a large rate (infra/README.md)."
  type        = number
  default     = 20
}

variable "alert_notification_channels" {
  description = "Notification channel IDs (projects/<p>/notificationChannels/<id>) for the agents' alerts: the team's five email channels, the same ones the pi-vertex budget uses. Channels are made by hand in the console, since email addresses stay out of this repository. Empty: an alert opens an incident in the console and notifies no one."
  type        = list(string)
  default = [
    "projects/precursor-intel-mlops/notificationChannels/5257210066483254315",
    "projects/precursor-intel-mlops/notificationChannels/16752986865469770448",
    "projects/precursor-intel-mlops/notificationChannels/5257210066483256245",
    "projects/precursor-intel-mlops/notificationChannels/16752986865469769597",
    "projects/precursor-intel-mlops/notificationChannels/9527511528617890844",
  ]
}

variable "access_request_notification_channels" {
  description = "Extra notification channel IDs for the access-request alert only, on top of alert_notification_channels: the project's shared email (channel \"Precursor team\", made by hand in the console), where the team reads access requests."
  type        = list(string)
  default = [
    "projects/precursor-intel-mlops/notificationChannels/3643481276660988373",
  ]
}

locals {
  agents_service = "precursor-api"

  # Every metric reads only this service's lines.
  agents_log_filter = join(" AND ", [
    "resource.type=\"cloud_run_revision\"",
    "resource.labels.service_name=\"${local.agents_service}\"",
  ])

  # The PromQL names of the metrics below: logging.googleapis.com/user/<name>, with "/" and "." as "_".
  promql = {
    calls  = "logging_googleapis_com:user_agents_llm_calls"
    errors = "logging_googleapis_com:user_agents_llm_call_errors"
    runs   = "logging_googleapis_com:user_agents_runs"
    cost   = "logging_googleapis_com:user_agents_cost_usd_sum" # the distribution's running sum
    access = "logging_googleapis_com:user_api_access_requests"
    mail   = "logging_googleapis_com:user_api_mail_failures"
  }

  # Runs that reached the model, the fallback rate's denominator. A cache hit or a capped run made no call.
  model_runs = "sum(increase(${local.promql.runs}{outcome=~\"answered|fallback|error\"}[1h]))"

  # The spend alert's threshold, and the alerts' wording ("$1.50", "75%"). format() because "$${" is HCL's escape
  # for a literal "${".
  spend_alert_usd = var.agents_daily_budget_usd * var.spend_alert_fraction
  text = {
    budget       = format("$%.2f", var.agents_daily_budget_usd)
    spend_at     = format("$%.2f", var.agents_daily_budget_usd * var.spend_alert_fraction)
    spend_pct    = format("%g%%", var.spend_alert_fraction * 100)
    fallback_pct = format("%g%%", var.fallback_alert_rate * 100)
  }
}

# One count per model call, by agent and model.
resource "google_logging_metric" "agents_llm_calls" {
  name        = "agents/llm_calls"
  description = "Agent model calls (C2 llm_call lines from ${local.agents_service})"
  filter      = "${local.agents_log_filter} AND jsonPayload.event=\"llm_call\""

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
    labels {
      key = "agent"
    }
    labels {
      key = "model"
    }
  }

  label_extractors = {
    agent = "EXTRACT(jsonPayload.agent)"
    model = "EXTRACT(jsonPayload.model)"
  }
}

# The calls that failed. A call line has severity WARNING exactly when it carries an error (logline.call_line), which is
# simpler to match than a field that is null on every other line.
resource "google_logging_metric" "agents_llm_call_errors" {
  name        = "agents/llm_call_errors"
  description = "Agent model calls that failed (C2 llm_call lines with an error, from ${local.agents_service})"
  filter      = "${local.agents_log_filter} AND jsonPayload.event=\"llm_call\" AND severity=\"WARNING\""

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
    labels {
      key = "agent"
    }
    labels {
      key = "model"
    }
  }

  label_extractors = {
    agent = "EXTRACT(jsonPayload.agent)"
    model = "EXTRACT(jsonPayload.model)"
  }
}

# One count per agent run, by agent and outcome (answered, cache_hit, fallback, capped, error). Fallbacks are the
# runs with outcome="fallback", so this one metric gives both sides of the fallback rate.
resource "google_logging_metric" "agents_runs" {
  name        = "agents/runs"
  description = "Agent runs by outcome (C2 agent_run lines from ${local.agents_service})"
  filter      = "${local.agents_log_filter} AND jsonPayload.event=\"agent_run\""

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
    labels {
      key = "agent"
    }
    labels {
      key = "outcome"
    }
  }

  label_extractors = {
    agent   = "EXTRACT(jsonPayload.agent)"
    outcome = "EXTRACT(jsonPayload.outcome)"
  }
}

# Each call's cost estimate, as a distribution: its sum is the spend. From the call lines, not the run lines, so a nested
# run's calls are counted once. The buckets only shape the histogram; the sum is exact.
resource "google_logging_metric" "agents_cost_usd" {
  name            = "agents/cost_usd"
  description     = "Agent model call cost estimate in USD (C2 llm_call cost_usd, from ${local.agents_service})"
  filter          = "${local.agents_log_filter} AND jsonPayload.event=\"llm_call\""
  value_extractor = "EXTRACT(jsonPayload.cost_usd)"

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "DISTRIBUTION"
    labels {
      key = "agent"
    }
    labels {
      key = "model"
    }
  }

  label_extractors = {
    agent = "EXTRACT(jsonPayload.agent)"
    model = "EXTRACT(jsonPayload.model)"
  }

  bucket_options {
    exponential_buckets {
      num_finite_buckets = 20
      growth_factor      = 2
      scale              = 0.00001 # $0.00001 up to about $10.49 a call (0.00001 x 2^20); D4 caps a run near $0.04
    }
  }
}

# The fallback rate over the last hour, only once that hour has enough runs (fallback_alert_min_runs): with a handful
# of runs, one fallback is already 20% or more. No fallback at all gives no numerator and so no alert.
resource "google_monitoring_alert_policy" "agents_fallback_rate" {
  display_name          = "Agents: fallback rate over ${local.text.fallback_pct}"
  combiner              = "OR"
  severity              = "WARNING"
  notification_channels = var.alert_notification_channels

  conditions {
    display_name = "Fallback runs / runs that reached the model, last hour"
    condition_prometheus_query_language {
      query               = <<-EOT
        (
          sum(increase(${local.promql.runs}{outcome="fallback"}[1h])) / ${local.model_runs}
          > ${var.fallback_alert_rate}
        )
        and
        (${local.model_runs} >= ${var.fallback_alert_min_runs})
      EOT
      duration            = "0s"
      evaluation_interval = "60s"
    }
  }

  alert_strategy {
    auto_close = "3600s"
  }

  documentation {
    # The default subject ends "on <resource>", which a query that aggregates its series can't fill ("__missing__").
    subject   = "[Precursor Agents] Fallback rate over ${local.text.fallback_pct} in the last hour"
    mime_type = "text/markdown"
    content   = <<-EOT
      More than ${local.text.fallback_pct} of the last hour's agent runs (at least ${var.fallback_alert_min_runs}
      that reached the model) ended in the fallback template: the model failed, timed out, broke its budget or its
      answers failed validation (docs/AGENTS_PLAN.md D4). Look at the `agent_run` lines with `outcome="fallback"` on
      Cloud Run service `${local.agents_service}`, and the `llm_call` lines with an `error`, on the "Agents" dashboard.
    EOT
  }

  depends_on = [google_logging_metric.agents_runs]
}

# Spend over the last 24 hours, at spend_alert_fraction of the daily budget: D3's spend stop already refuses runs at
# the full budget, so the alert warns before that. The window rolls (any 24 hours), while D3's counter resets at
# midnight UTC, so the two don't line up exactly: the alert can fire on spend split across two UTC days, and stays open
# until the spend drops out of the window.
resource "google_monitoring_alert_policy" "agents_daily_spend" {
  display_name          = "Agents: spend over ${local.text.spend_pct} of the ${local.text.budget} daily budget"
  combiner              = "OR"
  severity              = "WARNING"
  notification_channels = var.alert_notification_channels

  conditions {
    display_name = "Model call cost estimate, last 24 hours"
    condition_prometheus_query_language {
      query               = "sum(increase(${local.promql.cost}[24h])) > ${local.spend_alert_usd}"
      duration            = "0s"
      evaluation_interval = "300s"
    }
  }

  alert_strategy {
    auto_close = "86400s"
  }

  documentation {
    subject   = "[Precursor Agents] Spend over ${local.text.spend_pct} of the ${local.text.budget} daily budget"
    mime_type = "text/markdown"
    content   = <<-EOT
      The agents' estimated model spend over the last 24 hours is over ${local.text.spend_at}
      (${local.text.spend_pct} of the ${local.text.budget} daily spend stop in
      `configs/agents_runtime.yaml`). At the full budget D3 answers 429 until midnight UTC. See cost by agent on the
      "Agents" dashboard; the per-call lines are the `llm_call` lines on Cloud Run service `${local.agents_service}`.
    EOT
  }

  depends_on = [google_logging_metric.agents_cost_usd]
}

# Runs that ended with no answer at all (outcome "error"): a fallback template that failed its own checks (B9's 500
# fallback_invalid), a data error, the daily counter's storage down (503) or a bug. They're worse than a fallback, so any
# of them alerts, on its own policy: they'd only dilute the fallback rate (Google allows one PromQL condition a policy).
resource "google_monitoring_alert_policy" "agents_failed_runs" {
  display_name          = "Agents: runs that ended with no answer"
  combiner              = "OR"
  severity              = "ERROR"
  notification_channels = var.alert_notification_channels

  conditions {
    display_name = "Agent runs with outcome error, last hour"
    condition_prometheus_query_language {
      query               = "sum(increase(${local.promql.runs}{outcome=\"error\"}[1h])) > 0"
      duration            = "0s"
      evaluation_interval = "60s"
    }
  }

  alert_strategy {
    auto_close = "3600s"
  }

  documentation {
    subject   = "[Precursor Agents] Runs that ended with no answer in the last hour"
    mime_type = "text/markdown"
    content   = <<-EOT
      At least one agent run in the last hour gave the user no answer (`agent_run` lines with `outcome="error"` on
      Cloud Run service `${local.agents_service}`). The line's `error` says why: `FallbackInvalid` (a template failed its
      checks, a bug in the template), `EvidenceInconsistent` (a data error), `CounterUnavailable` (the daily counter's
      storage is down) or an unexpected exception.
    EOT
  }

  depends_on = [google_logging_metric.agents_runs]
}

# Users being refused (outcome "capped", a 429): D3 reached its daily run cap or its spend stop, whichever came first
# (configs/agents_runtime.yaml cost_control). The spend alert warns before the spend stop; nothing else watches the run
# cap, and cheap runs reach it first.
resource "google_monitoring_alert_policy" "agents_capped_runs" {
  display_name          = "Agents: users refused by the daily cap"
  combiner              = "OR"
  severity              = "WARNING"
  notification_channels = var.alert_notification_channels

  conditions {
    display_name = "Agent runs with outcome capped, last hour"
    condition_prometheus_query_language {
      query               = "sum(increase(${local.promql.runs}{outcome=\"capped\"}[1h])) > 0"
      duration            = "0s"
      evaluation_interval = "60s"
    }
  }

  alert_strategy {
    auto_close = "3600s"
  }

  documentation {
    subject   = "[Precursor Agents] Users refused by the daily cap in the last hour"
    mime_type = "text/markdown"
    content   = <<-EOT
      Users are getting 429s: D3 reached the daily run cap or the daily spend stop (`cost_control` in
      `configs/agents_runtime.yaml`), and refuses runs until midnight UTC. Raise the cap there if it's expected (the
      runbook says how), or look for what is using it on the "Agents" dashboard.
    EOT
  }

  depends_on = [google_logging_metric.agents_runs]
}

locals {
  # One dashboard chart: PromQL series, one point per step (min_alignment).
  agents_charts = [
    {
      title = "Model calls per day, by model"
      query = "sum by (model) (increase(${local.promql.calls}[1d]))"
      step  = "86400s"
      plot  = "STACKED_BAR"
      label = "calls"
    },
    {
      title = "Failed model calls per day, by model"
      query = "sum by (model) (increase(${local.promql.errors}[1d]))"
      step  = "86400s"
      plot  = "STACKED_BAR"
      label = "calls"
    },
    {
      title = "Agent runs per day, by outcome"
      query = "sum by (outcome) (increase(${local.promql.runs}[1d]))"
      step  = "86400s"
      plot  = "STACKED_BAR"
      label = "runs"
    },
    {
      title     = "Fallback rate, last hour (runs that reached the model)"
      query     = "sum(increase(${local.promql.runs}{outcome=\"fallback\"}[1h])) / ${local.model_runs}"
      step      = "3600s"
      plot      = "LINE"
      label     = "share"
      threshold = var.fallback_alert_rate
    },
    {
      title     = "Cost per day (USD)"
      query     = "sum(increase(${local.promql.cost}[1d]))"
      step      = "86400s"
      plot      = "STACKED_BAR"
      label     = "USD"
      threshold = local.spend_alert_usd
    },
    {
      title = "Cost per day by agent (USD)"
      query = "sum by (agent) (increase(${local.promql.cost}[1d]))"
      step  = "86400s"
      plot  = "STACKED_BAR"
      label = "USD"
    },
  ]
}

resource "google_monitoring_dashboard" "agents" {
  dashboard_json = jsonencode({
    displayName = "Agents"
    mosaicLayout = {
      columns = 48
      tiles = [
        for i, c in local.agents_charts : {
          xPos   = (i % 2) * 24
          yPos   = floor(i / 2) * 16
          width  = 24
          height = 16
          widget = {
            title = c.title
            xyChart = {
              dataSets = [{
                timeSeriesQuery    = { prometheusQuery = c.query }
                plotType           = c.plot
                minAlignmentPeriod = c.step
              }]
              yAxis      = { label = c.label, scale = "LINEAR" }
              thresholds = can(c.threshold) ? [{ value = c.threshold }] : []
            }
          }
        }
      ]
    }
  })

  depends_on = [
    google_logging_metric.agents_llm_calls,
    google_logging_metric.agents_llm_call_errors,
    google_logging_metric.agents_runs,
    google_logging_metric.agents_cost_usd,
  ]
}

output "agents_dashboard" {
  description = "The C4 dashboard: console.cloud.google.com/monitoring/dashboards/builder/<the id after dashboards/>."
  value       = google_monitoring_dashboard.agents.id
}

# Each "Request access" on the sign-in screen (POST /api/v1/access-requests) logs one access_request_received line with
# the stored object's name, never the email. Nothing else reads the requests, so each one alerts the team.
resource "google_logging_metric" "api_access_requests" {
  name        = "api/access_requests"
  description = "Access requests from the sign-in screen (access_request_received lines from ${local.agents_service})"
  filter      = "${local.agents_log_filter} AND jsonPayload.event=\"access_request_received\""

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
  }
}

resource "google_monitoring_alert_policy" "api_access_request" {
  display_name          = "API: access request received"
  combiner              = "OR"
  severity              = "WARNING"
  notification_channels = concat(var.alert_notification_channels, var.access_request_notification_channels)

  conditions {
    display_name = "An access request in the last 5 minutes"
    condition_prometheus_query_language {
      query               = "sum(increase(${local.promql.access}[5m])) > 0"
      duration            = "0s"
      evaluation_interval = "60s"
    }
  }

  alert_strategy {
    auto_close = "1800s"
  }

  documentation {
    subject   = "[Precursor API] Access request received"
    mime_type = "text/markdown"
    content   = <<-EOT
      Someone asked for access on the sign-in screen.

      **Review and approve it: https://${var.api_domains[0]}/admin/access-requests** (sign in as a member of the team).

      Approve lets that email sign in at once. docs/runbooks/agents.md section 8 has the details. The log line on
      Cloud Run service `${local.agents_service}` names the stored request (`jsonPayload.object`).
    EOT
  }

  depends_on = [google_logging_metric.api_access_requests]
}

# An email the app couldn't send (backend/app/welcome.py `send`): an approval, or a set or reset link. For a non-Gmail
# user, email is the only way in, and "Forgot password?" answers the same whether or not one went out, so a broken key,
# domain or Resend's daily limit would otherwise show only as complaints. Python's logging has no handler in the API,
# so its last-resort handler prints the warning's text alone on stderr: no JSON and no severity, hence textPayload
# (tests/agents/test_observability_tf.py keeps it equal to welcome.py's message).
resource "google_logging_metric" "api_mail_failures" {
  name        = "api/mail_failures"
  description = "Emails the app couldn't send (\"... email for ... wasn't sent\" lines from ${local.agents_service})"
  filter      = "${local.agents_log_filter} AND textPayload:\"wasn't sent\""

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
  }
}

resource "google_monitoring_alert_policy" "api_mail_failed" {
  display_name          = "API: an email couldn't be sent"
  combiner              = "OR"
  severity              = "ERROR"
  notification_channels = var.alert_notification_channels

  conditions {
    display_name = "An email the app couldn't send in the last hour"
    condition_prometheus_query_language {
      query               = "sum(increase(${local.promql.mail}[1h])) > 0"
      duration            = "0s"
      evaluation_interval = "60s"
    }
  }

  alert_strategy {
    auto_close = "3600s"
  }

  documentation {
    subject   = "[Precursor API] An email couldn't be sent"
    mime_type = "text/markdown"
    content   = <<-EOT
      The app couldn't send an approval or a set or reset link, so someone may be waiting for an email that never came.

      Find the line on Cloud Run service `${local.agents_service}`: `textPayload:"wasn't sent"`. It names the email
      (welcome or password reset) and the error type, never the address. Then check Resend (resend.com): the domain
      `precursor.site` still verified, the API key in secret `api-mail-key` not revoked, and the free plan's 100 a day.
      docs/runbooks/gcp-bootstrap.md, "The app's email", has the setup.
    EOT
  }

  depends_on = [google_logging_metric.api_mail_failures]
}
