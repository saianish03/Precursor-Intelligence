# L5 (docs/AGENTS_PLAN.md): every model call's C2 `llm_call` line, from Cloud Logging into BigQuery, so spend and
# latency can be queried per agent, model and request with SQL (the C4 metrics in observability.tf only count). The
# sink uses observability.tf's service filter, so it matches precursor-api by name and starts exporting at its first
# call line (never lines written before the sink was created).
#
# A BigQuery sink names each table after the log, not after us: Cloud Run's stdout is the log
# run.googleapis.com/stdout, so the lines land in table `run_googleapis_com_stdout`, partitioned by day on
# `timestamp`, with the fields under the RECORD column `jsonPayload`. The sink creates that table, and its schema, from
# the first line it exports; a field that was null on every line so far (`error`) has no column yet. The `llm_calls`
# view reads the payload as JSON, so a missing column reads as NULL instead of breaking the view, and it gives the
# numbers back their types (Cloud Logging stores every JSON number as a double).
#
# BigQuery refuses a view whose table doesn't exist, so the view waits for agents_llm_calls_view (infra/README.md,
# "The agents' calls in BigQuery").

variable "agents_llm_calls_view" {
  description = "Create the llm_calls view. Set to true only once the sink has written its first line (the table run_googleapis_com_stdout exists); infra/README.md."
  type        = bool
  default     = true # the table exists since 2026-12-04 00:59Z (the first live calls)
}

variable "agents_logs_retention_days" {
  description = "Days each daily partition of the exported call lines is kept; Cloud Logging itself keeps them 30 days. Applies only to tables created after a change; see infra/README.md for the existing table."
  type        = number
  default     = 90
}

locals {
  agents_logs_table = "run_googleapis_com_stdout"
}

# Its own dataset: the score datasets are loaded by sa-pipeline, while this one is written only by the sink, and its
# partitions expire. default_partition_expiration_ms is copied into a table only when the table is created, so a later
# change to agents_logs_retention_days leaves run_googleapis_com_stdout at its old value (and the plan shows no change
# to it); infra/README.md has the `bq update` that changes it.
resource "google_bigquery_dataset" "agents" {
  dataset_id                      = "precursorintelligence_agents"
  location                        = var.region
  description                     = "The agents' llm_call log lines from precursor-api, exported by a log sink (docs/AGENTS_PLAN.md C2, L5)"
  default_partition_expiration_ms = var.agents_logs_retention_days * 24 * 60 * 60 * 1000
}

# Only the stdout log, the one table the view reads: lines under the service in any other log (the C4 test-fire's
# `c4-test`) are not exported. sa-tf-apply creates the sink with roles/logging.configWriter (gcp-bootstrap.md step 8).
resource "google_logging_project_sink" "agents_llm_calls" {
  name                   = "agents-llm-calls"
  description            = "C2 llm_call lines from ${local.agents_service} to BigQuery (docs/AGENTS_PLAN.md L5)"
  destination            = "bigquery.googleapis.com/projects/${var.project_id}/datasets/${google_bigquery_dataset.agents.dataset_id}"
  filter                 = "${local.agents_log_filter} AND log_id(\"run.googleapis.com/stdout\") AND jsonPayload.event=\"llm_call\""
  unique_writer_identity = true

  bigquery_options {
    use_partitioned_tables = true
  }
}

# The sink's own service account (writer_identity already reads "serviceAccount:..."), on this dataset only: it creates
# the table and streams the lines into it.
resource "google_bigquery_dataset_iam_member" "agents_sink_writer" {
  dataset_id = google_bigquery_dataset.agents.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = google_logging_project_sink.agents_llm_calls.writer_identity
}

# One row per model call, with the fields of logline.CallLine (tests/agents/test_agents_logs_tf.py checks). Filter on
# `timestamp` to read only the days you need: it is the table's partition column.
resource "google_bigquery_table" "agents_llm_calls" {
  count = var.agents_llm_calls_view ? 1 : 0

  dataset_id          = google_bigquery_dataset.agents.dataset_id
  table_id            = "llm_calls"
  description         = "One row per agent model call (C2 llm_call lines from ${local.agents_service})"
  deletion_protection = false

  view {
    use_legacy_sql = false
    query          = <<-EOT
      SELECT
        timestamp,
        severity,
        resource.labels.revision_name AS revision,
        LAX_STRING(p.request_id) AS request_id,
        LAX_STRING(p.parent) AS parent,
        LAX_STRING(p.agent) AS agent,
        LAX_INT64(p.prompt_version) AS prompt_version,
        LAX_STRING(p.model) AS model,
        LAX_INT64(p.`call`) AS `call`,
        LAX_STRING(p.phase) AS phase,
        LAX_INT64(p.input_tokens) AS input_tokens,
        LAX_INT64(p.output_tokens) AS output_tokens,
        LAX_FLOAT64(p.cost_usd) AS cost_usd,
        LAX_BOOL(p.estimated) AS estimated,
        LAX_FLOAT64(p.latency_ms) AS latency_ms,
        LAX_INT64(p.tool_calls) AS tool_calls,
        LAX_STRING(p.error) AS error
      FROM (
        SELECT *, TO_JSON(jsonPayload) AS p
        FROM `${var.project_id}.${google_bigquery_dataset.agents.dataset_id}.${local.agents_logs_table}`
      )
    EOT
  }

  depends_on = [google_logging_project_sink.agents_llm_calls]
}
