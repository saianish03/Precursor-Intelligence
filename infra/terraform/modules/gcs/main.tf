resource "google_storage_bucket" "this" {
  name     = var.name
  location = var.location

  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = var.versioning
  }

  # Only the data bucket sets this: objects under these prefixes are deleted N days after they were written. No
  # live/noncurrent condition, so the version a delete leaves behind goes too (its age also counts from the write).
  dynamic "lifecycle_rule" {
    for_each = length(var.expire_prefixes) == 0 ? [] : [var.expire_prefixes]
    content {
      action {
        type = "Delete"
      }
      condition {
        age            = var.expire_after_days
        matches_prefix = lifecycle_rule.value
      }
    }
  }

  # Only the backups bucket sets this: every object expires, whatever its name.
  dynamic "lifecycle_rule" {
    for_each = var.delete_after_days == null ? [] : [var.delete_after_days]
    content {
      action {
        type = "Delete"
      }
      condition {
        age = lifecycle_rule.value
      }
    }
  }

  # Losing either bucket loses data or the Terraform state. Destroying one must be a deliberate, reviewed edit.
  lifecycle {
    prevent_destroy = true
  }
}
