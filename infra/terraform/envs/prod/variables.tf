variable "project_id" {
  type    = string
  default = "precursor-intel-mlops"
}

variable "project_number" {
  type    = string
  default = "852874974077"
}

variable "region" {
  description = "One region for every resource, so data and compute never cross regions."
  type        = string
  default     = "us-central1"
}

variable "github_repository" {
  type    = string
  default = "saianish03/Precursor-Intelligence"
}

variable "github_subject" {
  description = "Token subject prefix, with GitHub's numeric ids (owner 89864897, repository 1402453226). Read the real value from a run's login claims if it ever changes."
  type        = string
  default     = "repo:saianish03@89864897/Precursor-Intelligence@1402453226"
}

variable "apply_branches" {
  description = "Merges to these branches run `terraform apply`."
  type        = list(string)
  default     = ["dev", "main"]
}

variable "zone" {
  description = "The VM and its data disk; a disk can only attach to a VM in its own zone."
  type        = string
  default     = "us-central1-a"
}

variable "vm_machine_type" {
  description = "Spec §14 decision 26: e2-highmem-4 (4 vCPU, 32 GB) since T25 (2026-11-20), whose full-archive gold was OOM-killed at 10.46 GB under the 16 GB e2-standard-4's 10g task limit; gold holds the whole dataset in memory. Change it only while the VM is stopped."
  type        = string
  default     = "e2-highmem-4"
}

variable "api_image_tag" {
  description = "precursor-api's first image: a tag of <artifact_registry_url>/api that CD has pushed (L8), the full git sha. Null = no Cloud Run service yet (infra/README.md, \"The API: first apply\"). Only the first revision uses it; deploy-api.yml (L9) owns the image after that."
  type        = string
  default     = null

  validation {
    condition     = var.api_image_tag == null || can(regex("^(main-)?[0-9a-f]{40}$", var.api_image_tag))
    error_message = "A full git sha, as CD tags the images (main-<sha> on main)."
  }
}

variable "api_oauth_client_id" {
  description = "The OAuth client ID every Google ID token must be issued for: PI_API_OAUTH_CLIENT_ID, the same value as the React build's VITE_GOOGLE_CLIENT_ID. Not a secret. Required once api_image_tag is set."
  type        = string
  default     = null

  validation {
    condition     = endswith(coalesce(var.api_oauth_client_id, ".apps.googleusercontent.com"), ".apps.googleusercontent.com")
    error_message = "A Google OAuth client ID, ending in .apps.googleusercontent.com."
  }
}
