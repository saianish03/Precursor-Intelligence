variable "name" {
  description = "Globally unique bucket name."
  type        = string
}

variable "location" {
  description = "Bucket region."
  type        = string
}

variable "versioning" {
  description = "Keep old object versions, so an overwrite or delete can be recovered."
  type        = bool
  default     = true
}

variable "expire_prefixes" {
  description = "Delete objects under these prefixes expire_after_days after they were written. Empty = no rule."
  type        = list(string)
  default     = []

  # "" or "/" would match every object in the bucket
  validation {
    condition     = alltrue([for p in var.expire_prefixes : length(p) > 1 && endswith(p, "/") && !startswith(p, "/")])
    error_message = "Each prefix must be a folder like \"tmp/\": not empty, ending in \"/\", not starting with \"/\"."
  }
}

variable "expire_after_days" {
  description = "Age in days at which objects under expire_prefixes are deleted."
  type        = number
  default     = 30
}

variable "delete_after_days" {
  description = "Delete every object after this many days. Null = no rule."
  type        = number
  default     = null
}
