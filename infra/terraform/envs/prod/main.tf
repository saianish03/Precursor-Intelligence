provider "google" {
  project = var.project_id
  region  = var.region
}

# The one object-store root (spec 0.6): landing, bronze, silver, gold, reports and run manifests.
# No retention policy: bronze reloads and gold promotion rewrite objects. Versioning is the protection: outside the
# prefixes below, old versions never expire (an overwrite or delete stays recoverable). Under quarantine/ and tmp/ (the
# only prefixes the code deletes under) and gold's staged runs, every version, old ones included, is deleted 30 days
# after it was written (then 7 days of soft delete): a promoted run's staged files are what gold/ holds, a failed run's
# are for debugging. The same under ml-dev/, the laptop stack's prefix. An ML run's copy of the gold it trained on is
# under ml/runs/<id>/input/, which no rule touches.
module "data_bucket" {
  source   = "../../modules/gcs"
  name     = "${var.project_id}-data"
  location = var.region
  expire_prefixes = [
    "quarantine/", "tmp/", "gold/_staging/",
    "ml-dev/quarantine/", "ml-dev/tmp/", "ml-dev/gold/_staging/",
  ]
}

# DVC's remote (README, "Data versioning with DVC"): the toy pipeline's data versions. A bucket of its own, so
# whoever runs `dvc push` never needs write access to the production data above.
module "dvc_bucket" {
  source   = "../../modules/gcs"
  name     = "${var.project_id}-dvc"
  location = var.region
}

module "state_bucket" {
  source   = "../../modules/gcs"
  name     = "${var.project_id}-tfstate"
  location = var.region
}

# Postgres dumps taken on the VM before every stop (spec §14 decision 27). A bucket of its own, so clearing the data
# bucket never deletes them. No versioning, since every dump has a new name; dumps expire after 180 days.
module "backups_bucket" {
  source            = "../../modules/gcs"
  name              = "${var.project_id}-backups"
  location          = var.region
  versioning        = false
  delete_after_days = 180
}

# MLflow's artifact store (ML spec §14.1, §16.3): model packages, plots and reports, written through the MLflow server
# (--serve-artifacts). A bucket of its own with no expiry: registered models must survive a wipe of the data bucket
# (D11). Versioning keeps an overwritten artifact; GCS's default 7-day soft delete lets a person restore a deleted one
# (sa-pipeline can delete old versions, so versioning alone doesn't protect against a compromised VM).
module "mlflow_bucket" {
  source   = "../../modules/gcs"
  name     = "${var.project_id}-mlflow"
  location = var.region
}

# What the pipeline VM runs as. gcsfs checks the bucket itself before writing, which needs
# storage.buckets.get; objectAdmin alone makes every write fail with "bucket does not exist".
resource "google_service_account" "pipeline" {
  account_id   = "sa-pipeline"
  display_name = "Pipeline runtime (VM)"
}

resource "google_storage_bucket_iam_member" "pipeline_objects" {
  bucket = module.data_bucket.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.pipeline.email}"
}

resource "google_storage_bucket_iam_member" "pipeline_bucket_reader" {
  bucket = module.data_bucket.name
  role   = "roles/storage.legacyBucketReader"
  member = "serviceAccount:${google_service_account.pipeline.email}"
}

# The VM may only upload dumps, not read, list, overwrite or delete them: a broken or compromised VM cannot destroy its
# backups, and a compromised task container (it gets the VM's identity) cannot read them. A person restores with their
# own login (infra/vm/README.md). objectViewer was dropped by hand first, since CI refuses deletes; the for_each of
# one keeps objectCreator's existing state address.
resource "google_storage_bucket_iam_member" "pipeline_backups" {
  for_each = toset(["roles/storage.objectCreator"])

  bucket = module.backups_bucket.name
  role   = each.key
  member = "serviceAccount:${google_service_account.pipeline.email}"
}

# The MLflow server runs as sa-pipeline (the VM's identity; on a laptop, the impersonated ADC file) and writes, reads
# and deletes artifacts (an overwrite and `mlflow gc` need delete, so objectCreator + objectViewer would 403).
# objectUser, not objectAdmin: no IAM rights on the bucket's objects. The storage client checks the bucket first, so
# legacyBucketReader as on the data bucket.
resource "google_storage_bucket_iam_member" "pipeline_mlflow" {
  for_each = toset(["roles/storage.objectUser", "roles/storage.legacyBucketReader"])

  bucket = module.mlflow_bucket.name
  role   = each.key
  member = "serviceAccount:${google_service_account.pipeline.email}"
}

# The VM's logging and monitoring agents write as sa-pipeline; without these its logs and metrics are dropped.
# bigquery.jobUser: `ml publish` and `mirror-metadata` run their load jobs in the project (ML spec §16.3); the data
# rights are each dataset's.
resource "google_project_iam_member" "pipeline_runtime" {
  for_each = toset(["roles/logging.logWriter", "roles/monitoring.metricWriter", "roles/bigquery.jobUser"])

  project = var.project_id
  role    = each.key
  member  = "serviceAccount:${google_service_account.pipeline.email}"
}

# The month's scores for SQL readers (ML spec §11 Phase 2, ML-4): `ml publish` loads each month into its partition,
# WRITE_TRUNCATE, so a rerun replaces exactly that month. The schemas are configs/bigquery/*.json, which the load
# reads too (a test checks them against the score files). Every query must filter on score_month, so nobody scans
# every month by accident. dataEditor also lets sa-pipeline alter or drop these tables (deletion_protection only stops
# Terraform): acceptable, since the GCS score files stay the source, a rerun of publish rebuilds a month, and the next
# apply recreates a dropped table.
resource "google_bigquery_dataset" "scores" {
  dataset_id  = "precursorintelligence_scores"
  location    = var.region
  description = "Monthly facility and chain scores, loaded by ml publish (docs/ML_PIPELINE_SPEC.md §11)"

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_bigquery_table" "scores" {
  for_each = {
    facility_scores  = ["state"]
    facility_reasons = []
    chain_scores     = []
  }

  dataset_id               = google_bigquery_dataset.scores.dataset_id
  table_id                 = each.key
  schema                   = file("${path.module}/../../../../configs/bigquery/${each.key}.json")
  clustering               = length(each.value) > 0 ? each.value : null
  require_partition_filter = true
  deletion_protection      = true

  time_partitioning {
    type  = "MONTH"
    field = "score_month"
  }
}

resource "google_bigquery_dataset_iam_member" "pipeline_scores" {
  dataset_id = google_bigquery_dataset.scores.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.pipeline.email}"
}

# The read-only copy of the VM's metadata store (precursor_meta; data spec §0.6): `mirror-metadata` replaces every
# table at the end of each DAG run, creating it if missing, so the tables and their schemas are the mirror's, not
# Terraform's. A copy that the next run rebuilds, so no prevent_destroy, and a deliberate destroy takes its tables with
# it. Load jobs only (jobUser above).
resource "google_bigquery_dataset" "meta" {
  dataset_id                 = "precursorintelligence_meta"
  location                   = var.region
  description                = "Read-only copy of the precursor_meta database, replaced at the end of each DAG run (docs/DATA_PIPELINE_SPEC.md §0.6)"
  delete_contents_on_destroy = true
}

resource "google_bigquery_dataset_iam_member" "pipeline_meta" {
  dataset_id = google_bigquery_dataset.meta.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.pipeline.email}"
}

module "wif" {
  source = "../../modules/wif"

  project_id        = var.project_id
  project_number    = var.project_number
  github_repository = var.github_repository
  github_subject    = var.github_subject
  apply_branches    = var.apply_branches
  state_bucket_name = module.state_bucket.name
}

# Every image CI builds (pipeline, airflow), tagged with the full git sha. The VM pulls the sha it is told to run.
module "artifact_registry" {
  source        = "../../modules/artifact_registry"
  location      = var.region
  repository_id = "precursor"
}

resource "google_artifact_registry_repository_iam_member" "pipeline_pulls" {
  location   = module.artifact_registry.location
  repository = module.artifact_registry.name
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.pipeline.email}"
}

# CD pushes the images as this account. Like sa-tf-apply, only a run on one of apply_branches can act as it,
# never a pull request, so code that has not been reviewed and merged can never publish an image.
resource "google_service_account" "deployer" {
  account_id   = "sa-deployer"
  display_name = "CD image push (merged branches only)"

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_artifact_registry_repository_iam_member" "deployer_pushes" {
  location   = module.artifact_registry.location
  repository = module.artifact_registry.name
  role       = "roles/artifactregistry.writer"
  member     = "serviceAccount:${google_service_account.deployer.email}"
}

# CD's runs alone (cd.yml).
resource "google_service_account_iam_member" "deployer_from_workflow" {
  for_each = toset(var.apply_branches)

  service_account_id = google_service_account.deployer.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "${module.wif.workflow_principal_set}/${var.github_subject}:ref:refs/heads/${each.key}:${var.github_repository}/.github/workflows/cd.yml@refs/heads/${each.key}"
}

# The Deploy workflow (T22, .github/workflows/deploy.yml) points the VM at a release as this account: it sets the
# instance metadata pi-release. Only runs on apply_branches can act as it, like sa-deployer. A separate account, so a
# leaked sa-deployer token can't set metadata. release_from_workflow ties it to deploy.yml alone.
resource "google_service_account" "release" {
  account_id   = "sa-release"
  display_name = "VM release pointer (Deploy workflow, merged branches only)"

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_service_account_iam_member" "release_from_workflow" {
  for_each = toset(var.apply_branches)

  service_account_id = google_service_account.release.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "${module.wif.workflow_principal_set}/${var.github_subject}:ref:refs/heads/${each.key}:${var.github_repository}/.github/workflows/deploy.yml@refs/heads/${each.key}"
}

# Setting this VM's metadata is root on it (the startup script runs from metadata), so the role is granted on the one
# instance. The custom role piReleasePointer holds only what deploy.yml needs there: compute.instances.get and
# compute.instances.setMetadata (describe and get-guest-attributes also work through compute.viewer below). Creating a
# role needs iam.roles.create, which no CI account has, so an Owner created it (docs/runbooks/gcp-bootstrap.md, step 7).
resource "google_compute_instance_iam_member" "release_pointer" {
  zone          = var.zone
  instance_name = google_compute_instance.airflow.name
  role          = "projects/${var.project_id}/roles/piReleasePointer"
  member        = "serviceAccount:${google_service_account.release.email}"
}

# Changing the metadata of a VM that runs as sa-pipeline needs actAs on sa-pipeline (no token: that is TokenCreator).
resource "google_service_account_iam_member" "release_acts_as_pipeline" {
  service_account_id = google_service_account.pipeline.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.release.email}"
}

# gcloud waits for the zone operation a metadata change returns, and operations are checked on the project, not the
# instance. compute.viewer reads compute settings only (no data, nothing secret: nothing secret is in metadata).
resource "google_project_iam_member" "release_compute_viewer" {
  project = var.project_id
  role    = "roles/compute.viewer"
  member  = "serviceAccount:${google_service_account.release.email}"
}

# The workflow checks that both images of a sha exist before it sets the pointer.
resource "google_artifact_registry_repository_iam_member" "release_reads" {
  location   = module.artifact_registry.location
  repository = module.artifact_registry.name
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.release.email}"
}

# The LLM eval workflow (J3, .github/workflows/llm-eval.yml) runs an agent's golden set on Vertex AI's gpt-oss models as
# this account. It reads nothing else: the golden sets and their recorded tool outputs are in the repository. Only runs
# of llm-eval.yml on apply_branches can act as it, like sa-release; the harness caps each run's spend (agents_eval.yaml).
# roles/aiplatform.user is the predefined role that can call a model; it can also start other Vertex jobs, so a custom
# role with aiplatform.endpoints.predict alone would be tighter (an Owner creates custom roles, as for piReleasePointer).
resource "google_service_account" "llm_eval" {
  account_id   = "sa-llm-eval"
  display_name = "LLM eval workflow: Vertex AI calls only (merged branches only)"

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_service_account_iam_member" "llm_eval_from_workflow" {
  for_each = toset(var.apply_branches)

  service_account_id = google_service_account.llm_eval.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "${module.wif.workflow_principal_set}/${var.github_subject}:ref:refs/heads/${each.key}:${var.github_repository}/.github/workflows/llm-eval.yml@refs/heads/${each.key}"
}

resource "google_project_iam_member" "llm_eval_vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.llm_eval.email}"
}

locals {
  # The VM renders these into its .env at deploy time; the comment is the variable each becomes. The two alert
  # addresses aren't secret, but email addresses stay out of this public repository.
  vm_secrets = toset([
    "airflow-db-password",    # AIRFLOW_DB_PASSWORD     Postgres role `airflow`
    "pi-meta-db-password",    # PI_META_DB_PASSWORD     Postgres role `pi_meta` (pipeline metadata)
    "airflow-fernet-key",     # AIRFLOW_FERNET_KEY      never change it once set: it decrypts stored connections
    "airflow-jwt-secret",     # AIRFLOW_JWT_SECRET
    "airflow-api-secret-key", # AIRFLOW_API_SECRET_KEY  docker-compose.vm.yaml; a laptop reuses the JWT secret
    "smtp-password",          # PI_ALERT_SMTP_PASSWORD  the alert sender's Gmail app password
    "alert-smtp-user",        # PI_ALERT_SMTP_USER      the alert sender's Gmail address
    "alert-email-to",         # PI_ALERT_EMAIL_TO       the alert recipients, comma-separated
    "mlflow-db-password",     # MLFLOW_DB_PASSWORD      Postgres role `mlflow` (ML spec §16.1); hex only, it goes in a URL
  ])
}

# Empty containers only. A person adds each value with `gcloud secrets versions add` (gcp-bootstrap.md), so no
# value ever passes through Terraform or its state. sa-pipeline may read each one, and nothing else.
resource "google_secret_manager_secret" "vm" {
  for_each = local.vm_secrets

  secret_id = each.key
  labels    = { app = "precursor", consumer = "airflow-vm" }

  # One region for every resource, like the buckets.
  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }

  # Deleting a secret deletes its values with it; the Fernet key in particular cannot be recreated.
  lifecycle {
    prevent_destroy = true
  }
}

resource "google_secret_manager_secret_iam_member" "pipeline_reads" {
  for_each = local.vm_secrets

  secret_id = google_secret_manager_secret.vm[each.key].secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.pipeline.email}"
}

# The VM's own network, so it never shares the default network's open rules. The VM gets no external IP.
resource "google_compute_network" "vpc" {
  name                    = "pi-vpc"
  auto_create_subnetworks = false
  routing_mode            = "REGIONAL"
}

resource "google_compute_subnetwork" "main" {
  name          = "pi-subnet"
  region        = var.region
  network       = google_compute_network.vpc.id
  ip_cidr_range = "10.10.0.0/24"

  # GCS, Artifact Registry and Secret Manager are reached without an external IP.
  private_ip_google_access = true
}

resource "google_compute_router" "nat" {
  name    = "pi-router"
  region  = var.region
  network = google_compute_network.vpc.id
}

# Outbound internet for a VM with no external IP: the pipeline downloads the CMS archive from data.cms.gov, and
# compose pulls postgres and the Docker proxy from Docker Hub.
resource "google_compute_router_nat" "nat" {
  name                               = "pi-nat"
  router                             = google_compute_router.nat.name
  region                             = var.region
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "ALL_SUBNETWORKS_ALL_IP_RANGES"

  log_config {
    enable = true
    filter = "ERRORS_ONLY"
  }
}

# The only inbound rule: SSH from Google's IAP range to VMs tagged pi-airflow. The Airflow UI is reached through an
# SSH port forward, so 8080 is never opened; everything else inbound is denied by default.
resource "google_compute_firewall" "iap_ssh" {
  name          = "pi-allow-iap-ssh"
  network       = google_compute_network.vpc.id
  direction     = "INGRESS"
  source_ranges = ["35.235.240.0/20"]
  target_tags   = ["pi-airflow"]

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }
}

# Postgres's data disk (spec §14 decision 27). A disk of its own, outside the VM, so the database survives a replaced
# VM or boot disk; the VM's startup script formats it once and mounts it at /mnt/disks/pgdata. Backups are the
# pg_dumps in the backups bucket (infra/vm/README.md), not snapshots.
resource "google_compute_disk" "pgdata" {
  name   = "pi-airflow-pgdata"
  zone   = var.zone
  type   = "pd-balanced"
  size   = 10
  labels = { app = "precursor", role = "postgres-data" }

  lifecycle {
    prevent_destroy = true

    # One region for everything: the subnet and NAT are in var.region.
    precondition {
      condition     = startswith(var.zone, "${var.region}-")
      error_message = "var.zone must be a zone of var.region."
    }
  }
}

# The Airflow VM (spec §14 decisions 26–27). It only builds the machine: what runs on it comes from the images that
# the release pointer pi-release names (set by the Deploy workflow, T22, never by Terraform). It is started and
# stopped by people; a stopped VM costs only its disks.
resource "google_compute_instance" "airflow" {
  name         = "pi-airflow"
  zone         = var.zone
  machine_type = var.vm_machine_type
  tags         = [one(google_compute_firewall.iap_ssh.target_tags)] # the only rule that lets anything in: IAP SSH
  labels       = { app = "precursor", role = "airflow" }

  deletion_protection = true
  # A new machine type, service account, scope or Shielded VM setting needs a stopped VM. Never let an apply stop it:
  # it would kill a running backfill. On a running VM such an apply fails instead; stop the VM and re-run the job.
  allow_stopping_for_update = false

  boot_disk {
    auto_delete = true
    initialize_params {
      image = "debian-cloud/debian-12"
      size  = 30
      type  = "pd-balanced"
    }
  }

  attached_disk {
    source      = google_compute_disk.pgdata.id
    device_name = "pgdata" # /dev/disk/by-id/google-pgdata in infra/vm/startup.sh
  }

  # No access_config, so no external IP: egress through Cloud NAT, Google APIs through Private Google Access.
  network_interface {
    subnetwork = google_compute_subnetwork.main.id
  }

  # Tokens from the metadata server for sa-pipeline; what it may do is set by IAM alone.
  service_account {
    email  = google_service_account.pipeline.email
    scopes = ["cloud-platform"]
  }

  shielded_instance_config {
    enable_secure_boot          = true
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }

  scheduling {
    provisioning_model  = "STANDARD" # never Spot: a preemption would kill a backfill
    automatic_restart   = true
    on_host_maintenance = "MIGRATE"
  }

  # Files go to the VM as metadata values, read by the startup script at every boot. Changing one updates the
  # metadata in place; metadata_startup_script would replace the VM instead. No secret may go here: every process on
  # the VM, task containers included, can read the instance metadata.
  metadata = {
    enable-oslogin         = "TRUE" # people log in with their Google identity through IAP; no SSH keys
    block-project-ssh-keys = "TRUE"
    # pi-deploy reports the deployed sha there; informational only, since anything on the VM may write them.
    enable-guest-attributes = "TRUE"
    startup-script          = file("${path.module}/../../../vm/startup.sh")
    pi-pg-backup            = file("${path.module}/../../../vm/pi-pg-backup")
    pi-pg-restore           = file("${path.module}/../../../vm/pi-pg-restore")
    pi-pg-backup-service    = file("${path.module}/../../../vm/pi-pg-backup.service")
    pi-deploy               = file("${path.module}/../../../vm/pi-deploy")
    pi-deploy-service       = file("${path.module}/../../../vm/pi-deploy.service")
    pi-busy                 = file("${path.module}/../../../vm/pi-busy")
    pi-alert                = file("${path.module}/../../../vm/pi-alert")
    # The idle shutdown and pi-down (T21)
    pi-down                  = file("${path.module}/../../../vm/pi-down")
    pi-idle-shutdown-service = file("${path.module}/../../../vm/pi-idle-shutdown.service")
    pi-idle-shutdown-timer   = file("${path.module}/../../../vm/pi-idle-shutdown.timer")
  }
  # (terraform.yml also runs on infra/vm/**, so a change to one of these files gets its own plan and apply.)

  lifecycle {
    ignore_changes = [
      # The image family moves on; a new Debian image must not replace the VM. Packages are updated in place on the VM
      # (apt; check that unattended-upgrades is enabled, infra/README.md "The VM").
      boot_disk[0].initialize_params[0].image,
      # The release pointer belongs to the Deploy workflow (T22).
      metadata["pi-release"],
    ]
  }
}

# The API (docs/AGENTS_PLAN.md L1-L3, ADR 0001): precursor-api on Cloud Run, FastAPI plus the agents, which also
# serves the React app. It reads the evidence and the corpus under agents/ in the data bucket, keeps its answer cache
# and daily counter in a bucket of its own, and calls Vertex AI. It never reaches the VM.

# What precursor-api runs as (L1). Its grants are exactly the plan's list: objects under agents/ in the data bucket,
# the cache bucket, Vertex AI, logs, traces and the allowlist secret. Nothing on the VM, its secrets, BigQuery or the
# image repository (Cloud Run's own service agent pulls the image).
resource "google_service_account" "api" {
  account_id   = "sa-api"
  display_name = "API runtime (Cloud Run precursor-api)"
}

# Read under agents/ only (agents/evidence/, agents/corpus/). The API reads every object by its exact name, from
# _current.json, and never lists: a condition on resource.name can't cover objects.list (its resource is the bucket),
# so in practice this is get-only. IAM conditions need uniform access, which modules/gcs sets.
resource "google_storage_bucket_iam_member" "api_agents_objects" {
  bucket = module.data_bucket.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.api.email}"

  condition {
    title       = "agents-prefix-only"
    description = "Objects under agents/ only (AGENTS_PLAN L1)"
    expression  = "resource.name.startsWith(\"projects/_/buckets/${module.data_bucket.name}/objects/agents/\")"
  }
}

# gcsfs checks the bucket first (storage.buckets.get), as for sa-pipeline above. legacyBucketReader also holds
# storage.objects.list, so sa-api can list the data bucket's object names (never read them outside agents/): the role
# the plan names, accepted.
resource "google_storage_bucket_iam_member" "api_data_bucket_reader" {
  bucket = module.data_bucket.name
  role   = "roles/storage.legacyBucketReader"
  member = "serviceAccount:${google_service_account.api.email}"
}

# The answer cache (D1) and the shared daily counter (D3: one object per instance per day,
# counter/<day>/<instance>.json, each written only by its own instance and summed on read; agents/gcs.py) (L2). Both can
# be rebuilt, so no versioning: each counter write would otherwise leave an old version behind. The API also keeps its
# users' data here, which can't be rebuilt: sessions/ (12 hours), watchlists/ (saved again on a daily visit),
# access/approved.json (saved again when read after 7 days) and access_requests/ (never saved again, so each lasts 45
# days); backend/app.
# Every object is deleted 45 days after it was written; the next request rebuilds a missing answer, and a counter is
# needed only on its own day.
module "agents_cache_bucket" {
  source            = "../../modules/gcs"
  name              = "${var.project_id}-agents-cache"
  location          = var.region
  versioning        = false
  delete_after_days = 45
}

# sa-api and sa-pipeline (L11's pre-build, below) are the workloads that write the cache (L2): read, write, overwrite and delete (a rewrite needs delete),
# no IAM rights on the objects. The storage client checks the bucket first, so legacyBucketReader as on the MLflow
# bucket. (Project Owners and Editors, sa-tf-apply included, can still write any bucket.)
resource "google_storage_bucket_iam_member" "api_cache" {
  for_each = toset(["roles/storage.objectUser", "roles/storage.legacyBucketReader"])

  bucket = module.agents_cache_bucket.name
  role   = each.key
  member = "serviceAccount:${google_service_account.api.email}"
}

# The users' password accounts and their one-time set and reset links (backend/app/passwords.py): scrypt hashes, never
# a password; object names are unkeyed sha256s of the emails, so only who may list objects can test a guessed email
# (Owners, Editors and sa-api; below). Unlike the agents cache, nothing here may expire on its own, so
# there is no lifecycle rule. No versioning, so a changed password's old hash isn't kept as a version; the bucket's
# default soft delete still keeps an overwritten or deleted object 7 days, restorable only by an Owner (an accident's
# way back). A lost account is also recovered by the user's own "Forgot password?" link.
module "accounts_bucket" {
  source     = "../../modules/gcs"
  name       = "${var.project_id}-accounts"
  location   = var.region
  versioning = false
}

# The whole policy, so GCS's default bindings for a new bucket (project Viewers may read every object) don't apply:
# only sa-api reads and writes objects. Owners and Editors keep the bucket's management (sa-tf-apply's apply);
# Viewers (sa-tf-plan's PR plan) get bucketViewer: the bucket's settings for a refresh, but not its object list (a
# name is a hash of an email, so a list would show whether a guessed email has an account) and not an object.
data "google_iam_policy" "accounts_bucket" {
  binding {
    role    = "roles/storage.objectUser"
    members = ["serviceAccount:${google_service_account.api.email}"]
  }
  binding {
    role    = "roles/storage.legacyBucketOwner"
    members = ["projectOwner:${var.project_id}", "projectEditor:${var.project_id}"]
  }
  binding {
    role    = "roles/storage.bucketViewer"
    members = ["projectViewer:${var.project_id}"]
  }
}

resource "google_storage_bucket_iam_policy" "accounts_bucket" {
  bucket      = module.accounts_bucket.name
  policy_data = data.google_iam_policy.accounts_bucket.policy_data
}

# L11's pre-build runs on the VM as sa-pipeline (decision 7, 2026-12-02: the VM rather than a Cloud Run job, to save
# money): the cms_nh_agents DAG's prebuild_briefs task writes Agent 1's briefs into the same cache and calls Vertex
# AI's gpt-oss endpoint (below). sa-pipeline is every VM task's identity, so its object rights are held to answers/
# by an IAM condition (uniform access, modules/gcs): it can't rewrite counter/, the users' daily cap (D3). The cache
# reads and writes each object by its exact name and never lists, which a prefix condition can't cover (as for sa-api
# on the data bucket). legacyBucketReader is bucket-level (the client's storage.buckets.get), so it has no condition.
resource "google_storage_bucket_iam_member" "pipeline_cache_answers" {
  bucket = module.agents_cache_bucket.name
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.pipeline.email}"

  condition {
    title       = "answers-only"
    description = "The answer cache's answers/ objects only, never counter/ (AGENTS_PLAN L11)"
    expression  = "resource.name.startsWith(\"projects/_/buckets/${module.agents_cache_bucket.name}/objects/answers/\")"
  }
}

resource "google_storage_bucket_iam_member" "pipeline_cache_bucket" {
  bucket = module.agents_cache_bucket.name
  role   = "roles/storage.legacyBucketReader"
  member = "serviceAccount:${google_service_account.pipeline.email}"
}

# roles/aiplatform.user is the predefined role that can call a model; it can also start other Vertex jobs (custom and
# batch prediction jobs, endpoints, tuning). A custom role with aiplatform.endpoints.predict alone would be tighter,
# but only an Owner creates custom roles (as for piReleasePointer), so sa-pipeline joins sa-api's and sa-llm-eval's
# owner follow-up for that role, and this grant is replaced then.
resource "google_project_iam_member" "pipeline_vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.pipeline.email}"
}

# Vertex AI's gpt-oss endpoint (A2, with the service's own token), the JSON log lines (C2) and the spans for Cloud
# Trace.
resource "google_project_iam_member" "api_runtime" {
  for_each = toset(["roles/aiplatform.user", "roles/logging.logWriter", "roles/cloudtrace.agent"])

  project = var.project_id
  role    = each.key
  member  = "serviceAccount:${google_service_account.api.email}"
}

# The emails that may sign in (K1), comma-separated. Email addresses stay out of this public repository, so this is an
# empty container like the VM's: a person adds the value (gcp-bootstrap.md, "Secret values"). Cloud Run passes it to
# the app as PI_API_EMAIL_ALLOWLIST when an instance starts, so the app never calls Secret Manager itself.
resource "google_secret_manager_secret" "api_allowlist" {
  secret_id = "api-email-allowlist"
  labels    = { app = "precursor", consumer = "precursor-api" }

  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }

  # Without it no new instance of the service can start.
  lifecycle {
    prevent_destroy = true
  }
}

resource "google_secret_manager_secret_iam_member" "api_reads_allowlist" {
  secret_id = google_secret_manager_secret.api_allowlist.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.api.email}"
}

# The app's emails (backend/app/welcome.py: approvals, set and reset links), by var.api_mail_provider:
# - "gmail": from the Gmail account the VM's alerts send with (the two VM secrets alert-smtp-user and smtp-password);
# - "resend": through Resend's SMTP from no-reply@precursor.site, the domain the emails link to (a Gmail sender linking
#   to precursor.site is what Microsoft 365 quarantined), with the Resend API key in api-mail-key and replies to the
#   alert inbox. Its DNS records (DKIM, and SPF and MX on send.) are at IONOS (gcp-bootstrap.md).
resource "google_secret_manager_secret" "api_mail_key" {
  secret_id = "api-mail-key" # the Resend API key: sending access, precursor.site only; its value is added by hand
  labels    = { app = "precursor", consumer = "precursor-api" }

  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }

  # With api_mail_provider = "resend", no new instance of the service can start without it.
  lifecycle {
    prevent_destroy = true
  }
}

locals {
  api_mail_resend = var.api_mail_provider == "resend"
  api_mail_env = local.api_mail_resend ? {
    PI_API_MAIL_HOST = "smtp.resend.com"
    PI_API_MAIL_USER = "resend"
    PI_API_MAIL_FROM = "no-reply@precursor.site"
  } : {}
  # env name -> secret id
  api_mail_secrets = local.api_mail_resend ? {
    PI_API_MAIL_PASSWORD = google_secret_manager_secret.api_mail_key.secret_id
    PI_API_MAIL_REPLY_TO = google_secret_manager_secret.vm["alert-smtp-user"].secret_id
    } : {
    PI_API_MAIL_USER     = google_secret_manager_secret.vm["alert-smtp-user"].secret_id
    PI_API_MAIL_PASSWORD = google_secret_manager_secret.vm["smtp-password"].secret_id
  }
}

# Granted for both providers, so switching is only the variable (and the key's version, added before the switch).
resource "google_secret_manager_secret_iam_member" "api_reads_mail" {
  for_each = {
    alert-smtp-user = google_secret_manager_secret.vm["alert-smtp-user"].secret_id
    smtp-password   = google_secret_manager_secret.vm["smtp-password"].secret_id
    api-mail-key    = google_secret_manager_secret.api_mail_key.secret_id
  }

  secret_id = each.value
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.api.email}"
}

# The service (L3). Created only once var.api_image_tag is set: Cloud Run can't create a service without an image that
# exists and, here, an allowlist secret that has a version (infra/README.md, "The API: first apply"). From then on
# deploy-api.yml (L9) owns which image runs and where the traffic goes; Terraform owns everything else.
resource "google_cloud_run_v2_service" "api" {
  count = var.api_image_tag == null ? 0 : 1

  name     = "precursor-api"
  location = var.region
  labels   = { app = "precursor", role = "api" }

  # Public, by ADR 0001: sign-in is checked in FastAPI (a Google ID token and the email allowlist), and /api/v1/health
  # is the only path open without it. IAP was not taken.
  ingress = "INGRESS_TRAFFIC_ALL"

  template {
    service_account                  = google_service_account.api.email
    timeout                          = "120s"
    max_instance_request_concurrency = 10

    # 1 to 6, sized for about 100 people at once: 6 x 10 = 60 requests in flight, and one instance always up, so nobody
    # waits on a cold start (about $0.45 a day idle, AGENTS_PLAN.md §7). The instances share the answer cache and the
    # daily counter in the cache bucket (D1, D3; PI_AGENTS_CACHE_BACKEND=gcs below).
    scaling {
      min_instance_count = 1
      max_instance_count = 6
    }

    containers {
      # Only the first revision's image: CD pushes api:<sha> (L8), and deploy-api.yml picks the sha (ignore_changes).
      image = "${module.artifact_registry.url}/api:${var.api_image_tag}"

      ports {
        container_port = 8080 # docker/backend.Dockerfile
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
        cpu_idle = true # CPU only while a request runs: request-based billing (§7)
      }

      # Overrides of configs/agents_runtime.yaml's ${VAR:-default}s, so the project, region and cache bucket come from
      # here. The model ids keep the file's values.
      env {
        name  = "PI_GCP_PROJECT"
        value = var.project_id
      }
      env {
        name  = "PI_AGENTS_REGION"
        value = var.region
      }
      env {
        name  = "PI_AGENTS_CACHE_BUCKET"
        value = module.agents_cache_bucket.name
      }
      # The password accounts (backend/app/settings.py).
      env {
        name  = "PI_API_ACCOUNTS_BUCKET"
        value = module.accounts_bucket.name
      }
      # Email + password sign-in (backend/app/routers/passwords.py), on with the screens (#267) and mail from
      # precursor.site (api_mail_provider): approvals to non-Gmail addresses send a set-password link from then on.
      env {
        name  = "PI_API_PASSWORD_SIGNIN"
        value = "true"
      }
      # The shared cache and daily counter in that bucket (D1, D3). The file's default, memory, resets on every cold
      # start, so the daily cap and the spend stop would not bound a day's spend (backend/README.md).
      env {
        name  = "PI_AGENTS_CACHE_BACKEND"
        value = "gcs"
      }
      # configs/prod.yaml's object store, the data bucket: Agent 2's corpus (K4) and the month's evidence (K6). The
      # app refuses dev's local ./data on Cloud Run (backend/app/settings.py).
      env {
        name  = "PI_API_ENV"
        value = "prod"
      }
      # The spans (C1, agents/tracing.py) go to Cloud Trace; the file's default, none, sends nothing. sa-api has
      # roles/cloudtrace.agent (api_runtime, above).
      env {
        name  = "PI_AGENTS_TRACE_EXPORTER"
        value = "cloud_trace"
      }

      # backend/app/settings.py: the app doesn't start without both.
      env {
        name  = "PI_API_OAUTH_CLIENT_ID"
        value = var.api_oauth_client_id
      }
      env {
        name = "PI_API_EMAIL_ALLOWLIST"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.api_allowlist.secret_id
            version = "latest" # read when an instance starts: a new value needs a new revision
          }
        }
      }
      dynamic "env" {
        for_each = local.api_mail_secrets
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = env.value
              version = "latest"
            }
          }
        }
      }
      dynamic "env" {
        for_each = local.api_mail_env
        content {
          name  = env.key
          value = env.value
        }
      }

      # The one path open without sign-in. A revision whose app doesn't come up never serves.
      startup_probe {
        http_get {
          path = "/api/v1/health"
          port = 8080
        }
        period_seconds    = 5
        timeout_seconds   = 3
        failure_threshold = 12 # a minute, for a cold start
      }
    }
  }

  traffic {
    type    = "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST"
    percent = 100
  }

  depends_on = [
    google_project_iam_member.api_runtime,
    google_secret_manager_secret_iam_member.api_reads_allowlist,
    google_secret_manager_secret_iam_member.api_reads_mail,
    google_storage_bucket_iam_policy.accounts_bucket,
  ]

  lifecycle {
    ignore_changes = [
      # deploy-api.yml (L9) owns the image and the traffic: it deploys a sha with no traffic, smoke-tests it, then moves
      # the traffic. An apply must never put an older image back or move the traffic. A change to the template makes a
      # new revision that serves at once (the traffic follows "latest"), gated only by the startup probe.
      template[0].containers[0].image,
      traffic,
      # gcloud records itself here on each deploy.
      client,
      client_version,
      # Not template[0].revision: deploy-api.yml lets Cloud Run name revisions, so nothing sets it. Ignored, it would
      # keep a name that something else set (the console, gcloud --revision-suffix or --tag) and send it with the next
      # template change, which Cloud Run refuses with a 409 (provider issue #17218). Unignored, the plan shows it and
      # the next apply clears it.
      # gcloud run deploy stamps the revision template: a client.knative.dev/nonce label on every deploy (older gcloud
      # versions also wrote a client.knative.dev/user-image annotation), and the provider doesn't treat either field
      # as computed. Unignored, every apply after a deploy would remove them and so make a new revision that serves at
      # once. Terraform sets neither, so ignoring them loses nothing.
      template[0].annotations,
      template[0].labels,
    ]

    precondition {
      condition     = var.api_oauth_client_id != null
      error_message = "Set var.api_oauth_client_id together with var.api_image_tag: the app doesn't start without it."
    }
  }
}

# Anyone may reach the service; FastAPI decides who gets past /api/v1/health (ADR 0001).
resource "google_cloud_run_v2_service_iam_member" "api_public" {
  count = length(google_cloud_run_v2_service.api)

  location = google_cloud_run_v2_service.api[0].location
  name     = google_cloud_run_v2_service.api[0].name
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# The app's own domain (precursor.site, bought at IONOS on 2026-12-05): Cloud Run maps each name to precursor-api and
# issues and renews the certificate itself. Only a verified owner of the domain may create a mapping, so sa-tf-apply
# is an owner of precursor.site in Search Console (gcp-bootstrap.md). The DNS records Google asks for are in the
# api_domain_records output; they go in at IONOS by hand (infra/README.md, "The app's domain").
resource "google_cloud_run_domain_mapping" "api" {
  for_each = length(google_cloud_run_v2_service.api) == 0 ? toset([]) : toset(var.api_domains)

  location = google_cloud_run_v2_service.api[0].location
  name     = each.value

  metadata {
    namespace = var.project_id
  }

  spec {
    route_name = google_cloud_run_v2_service.api[0].name
  }
}

# The Deploy API workflow (L9, .github/workflows/deploy-api.yml) deploys a sha to precursor-api with no traffic,
# smoke-tests it and then moves the traffic, as this account. Only runs on apply_branches can act as it, like
# sa-release, and api_deployer_from_workflow ties it to deploy-api.yml alone. A separate account, so a leaked
# sa-deployer or sa-release token can't change the service, and this one can't push images or touch the VM.
resource "google_service_account" "api_deployer" {
  account_id   = "sa-api-deployer"
  display_name = "Cloud Run precursor-api deploys (Deploy API workflow, merged branches only)"

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_service_account_iam_member" "api_deployer_from_workflow" {
  for_each = toset(var.apply_branches)

  service_account_id = google_service_account.api_deployer.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "${module.wif.workflow_principal_set}/${var.github_subject}:ref:refs/heads/${each.key}:${var.github_repository}/.github/workflows/deploy-api.yml@refs/heads/${each.key}"
}

# run.developer on the one service, not the project: deploy a revision, tag it and move the traffic. It can't change
# the service's IAM (run.admin can), so it can't take allUsers away or let anyone else deploy. It can delete the
# service, though (run.services.delete), and neither prevent_destroy nor deletion_protection stops a delete outside
# Terraform; only a custom role (get, update, revisions.get/list, operations.get, as piReleasePointer for sa-release)
# would. Like api_public, it exists only once the service does.
resource "google_cloud_run_v2_service_iam_member" "api_deployer" {
  count = length(google_cloud_run_v2_service.api)

  location = google_cloud_run_v2_service.api[0].location
  name     = google_cloud_run_v2_service.api[0].name
  role     = "roles/run.developer"
  member   = "serviceAccount:${google_service_account.api_deployer.email}"
}

# A new revision runs as sa-api, so deploying one needs actAs on sa-api (no token: that is TokenCreator), and on no
# other account.
resource "google_service_account_iam_member" "api_deployer_acts_as_api" {
  service_account_id = google_service_account.api.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.api_deployer.email}"
}

# The workflow checks that a sha's api image exists, and picks main-<sha> over <sha> on main (the cleanup keeps only
# the former), before it deploys. Read only, on the one repository; Cloud Run's own service agent pulls the image.
resource "google_artifact_registry_repository_iam_member" "api_deployer_reads" {
  location   = module.artifact_registry.location
  repository = module.artifact_registry.name
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.api_deployer.email}"
}
