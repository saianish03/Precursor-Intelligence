# The ML model's metrics, alerts and dashboard in Cloud Monitoring (docs/ML_PIPELINE.md, "Alerts and dashboard in
# Cloud Monitoring"). The cms_nh_ml runs on the VM write these gauges themselves (src/precursorintelligence/monitoring/
# metrics.py), as sa-pipeline (pipeline_runtime grants roles/monitoring.metricWriter): their containers log to local
# Docker files, so a log-based metric would never see them. A run writes one point per series:
#   drift_flags{kind}        monitor: the run's flags of each kind (0 for the kinds it didn't raise);
#   retrain_triggered{path}  decide chose RETRAIN or RETUNE, or monitor requested a re-tune (retune_requested): 1;
#   test_pr_auc              monitor, on a run that trained and evaluated a model: its test PR-AUC.
#
# The descriptors exist before the first point, so the alert policies on them apply at once. The alerts reuse
# observability.tf's alert_notification_channels. tests/monitoring/test_ml_observability_tf.py keeps the names, labels
# and value types here equal to metrics.py's, and the drift alert's kinds equal to the flags that request a re-tune.

locals {
  ml_metric = "custom.googleapis.com/precursor/ml"

  # The PromQL names: custom_googleapis_com:<the path after the domain, "/" and "." as "_">.
  ml_promql = {
    flags   = "custom_googleapis_com:precursor_ml_drift_flags"
    retrain = "custom_googleapis_com:precursor_ml_retrain_triggered"
    pr_auc  = "custom_googleapis_com:precursor_ml_test_pr_auc"
  }

  # metrics.py writes every point against the "global" resource. A custom metric could be written against any
  # resource type, so Cloud Monitoring refuses a PromQL alert on it without this matcher (a 400 on create).
  ml_resource = "monitored_resource=\"global\""

  # The flags that request a re-tune (monitoring/status.py RETUNE_FLAGS). Skew, regime and stale-champion flags
  # only go in the run's email, as before.
  ml_retune_kinds = "drift|score_drift|performance"
}

resource "google_monitoring_metric_descriptor" "ml_drift_flags" {
  type         = "${local.ml_metric}/drift_flags"
  display_name = "ML: drift and decay flags"
  description  = "Flags of one kind that a cms_nh_ml run's monitor task raised, 0 for a kind it didn't raise. One point per run that reaches monitor."
  metric_kind  = "GAUGE"
  value_type   = "INT64"
  unit         = "1"

  labels {
    key         = "kind"
    value_type  = "STRING"
    description = "The flag's kind: drift, skew, regime, stale_champion, score_drift or performance."
  }
}

resource "google_monitoring_metric_descriptor" "ml_retrain_triggered" {
  type         = "${local.ml_metric}/retrain_triggered"
  display_name = "ML: retraining triggered"
  description  = "1 when a cms_nh_ml run's decide chose to train a model (RETRAIN or RETUNE), or its monitor requested a re-tune."
  metric_kind  = "GAUGE"
  value_type   = "INT64"
  unit         = "1"

  labels {
    key         = "path"
    value_type  = "STRING"
    description = "RETRAIN or RETUNE (decide's decision), or retune_requested (monitor's request)."
  }
}

resource "google_monitoring_metric_descriptor" "ml_test_pr_auc" {
  type         = "${local.ml_metric}/test_pr_auc"
  display_name = "ML: test PR-AUC of the evaluated model"
  description  = "The test PR-AUC of the model a cms_nh_ml run trained and evaluated (its selected candidate), written by monitor."
  metric_kind  = "GAUGE"
  value_type   = "DOUBLE"
  unit         = "1"
}

resource "google_monitoring_alert_policy" "ml_drift_flagged" {
  display_name          = "ML: drift or decay flagged"
  combiner              = "OR"
  severity              = "WARNING"
  notification_channels = var.alert_notification_channels

  conditions {
    display_name = "A drift, score-drift or performance flag in the last hour"
    condition_prometheus_query_language {
      query               = "max(max_over_time(${local.ml_promql.flags}{${local.ml_resource},kind=~\"${local.ml_retune_kinds}\"}[1h])) > 0"
      duration            = "0s"
      evaluation_interval = "60s"
    }
  }

  alert_strategy {
    auto_close = "3600s"
  }

  documentation {
    # The default subject ends "on <resource>", which a query that aggregates its series can't fill ("__missing__").
    subject   = "[Precursor ML] Drift or decay flagged: a run's monitor asks for a re-tune"
    mime_type = "text/markdown"
    content   = <<-EOT
      A cms_nh_ml run's monitor raised a flag that requests a re-tune (docs/ML_PIPELINE_SPEC.md §12):
      - `drift`: a key feature's PSI, score month vs the month before, is over `monitor.feature_psi_max`;
      - `score_drift`: the champion's scores moved (PSI over `score_psi_max`, or the mean over `mean_shift_max`);
      - `performance`: a test month's PR-AUC lift fell more than `lift_drop_max` under the earlier months' median.

      The run's email lists the flags, and the app's Model health page shows them. With the Airflow Variable
      `ml_auto_retune` on (the default), the run starts a follow-up run that re-tunes; otherwise re-tune by hand
      with `mode=retune` (docs/runbooks/vm.md). The thresholds are in configs/ml.yaml under `monitor:`.
    EOT
  }

  depends_on = [google_monitoring_metric_descriptor.ml_drift_flags]
}

resource "google_monitoring_alert_policy" "ml_retraining_triggered" {
  display_name          = "ML: retraining triggered"
  combiner              = "OR"
  severity              = "WARNING"
  notification_channels = var.alert_notification_channels

  conditions {
    display_name = "A retrain, a re-tune or a re-tune request in the last hour"
    condition_prometheus_query_language {
      query               = "max(max_over_time(${local.ml_promql.retrain}{${local.ml_resource}}[1h])) > 0"
      duration            = "0s"
      evaluation_interval = "60s"
    }
  }

  alert_strategy {
    auto_close = "3600s"
  }

  documentation {
    subject   = "[Precursor ML] Retraining triggered: a cms_nh_ml run is training a model"
    mime_type = "text/markdown"
    content   = <<-EOT
      A cms_nh_ml run is training a model (the metric's `path` label says which):
      - `RETRAIN`: new labels, a new recipe or a new gold build, or `mode=retrain`;
      - `RETUNE`: monitor's re-tune request, answered by the follow-up run, or `mode=retune`;
      - `retune_requested`: monitor asked for a re-tune (see "ML: drift or decay flagged").

      The model goes through the gates (G1-G5) before it can replace the champion; the run's email says whether it
      was promoted. Follow the run in Airflow on the VM (docs/runbooks/vm.md).
    EOT
  }

  depends_on = [google_monitoring_metric_descriptor.ml_retrain_triggered]
}

locals {
  # One chart per metric: the largest point of each day (a run writes one point per series).
  ml_charts = [
    {
      title = "Drift and decay flags, by kind"
      query = "max by (kind) (max_over_time(${local.ml_promql.flags}{${local.ml_resource}}[1d]))"
      plot  = "STACKED_BAR"
      label = "flags"
    },
    {
      title = "Retraining triggered, by path"
      query = "max by (path) (max_over_time(${local.ml_promql.retrain}{${local.ml_resource}}[1d]))"
      plot  = "STACKED_BAR"
      label = "runs"
    },
    {
      title = "Test PR-AUC of each model a run evaluated"
      query = "max(max_over_time(${local.ml_promql.pr_auc}{${local.ml_resource}}[1d]))"
      plot  = "LINE"
      label = "PR-AUC"
    },
  ]
}

resource "google_monitoring_dashboard" "ml" {
  dashboard_json = jsonencode({
    displayName = "ML model"
    mosaicLayout = {
      columns = 48
      tiles = [
        for i, c in local.ml_charts : {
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
                minAlignmentPeriod = "86400s"
              }]
              yAxis = { label = c.label, scale = "LINEAR" }
            }
          }
        }
      ]
    }
  })

  depends_on = [
    google_monitoring_metric_descriptor.ml_drift_flags,
    google_monitoring_metric_descriptor.ml_retrain_triggered,
    google_monitoring_metric_descriptor.ml_test_pr_auc,
  ]
}

output "ml_dashboard" {
  description = "The ML model dashboard: console.cloud.google.com/monitoring/dashboards/builder/<the id after dashboards/>."
  value       = google_monitoring_dashboard.ml.id
}
