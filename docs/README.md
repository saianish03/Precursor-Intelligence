# docs/

| File / folder | Contents |
|---|---|
| `DEPLOYMENT.md` | **Deploy and replicate it, in one page**: what runs where, the one-time GCP setup, how a change reaches production, how to verify it, monitoring and retraining, rollback |
| `DATA_PIPELINE_SPEC.md` | **The single reference for building the data pipeline**: the 5 DAG nodes (`check_release → ingestion → bronze → silver → gold`), every step's rules, checks and decisions |
| `ML_PIPELINE_SPEC.md` | **The single reference for building the ML pipeline**: gold → train, calibrate, evaluate, bias, explain → MLflow registry and gates → monthly scores with per-facility reasons (GCS + BigQuery) → monitoring; the `cms_nh_ml` DAG, deployment, tests and decisions |
| `ML_PIPELINE.md` | **The ML pipeline as built, for the course deliverable**: each model-development guideline and where it is met, the results on the real gold (validation, bias and mitigation, tuning, SHAP and hyperparameter sensitivity), the evidence charts (`img/ml/`), how to run it and the runs behind the numbers |
| `AIRFLOW_PIPELINE.md` | **How the pipeline runs in Airflow**: the DAG, tasks, run lock, exit codes, the metadata DB schema, logs and artifacts (run it: `runbooks/airflow-local.md`) |
| `STEP1_DATA_INGESTION_PIPELINE.md` | Step 1 (ingestion node) technical design and results |
| `BRONZE_CONTRACT.md` | What the bronze node guarantees and what silver may assume: layout, columns, metadata tables, flags, exit codes, measured numbers |
| `SILVER_CONTRACT.md` | What the silver node guarantees and what gold may read: the `*_by_vintage` and all-vintage tables, leakage rules, labels from the ledgers, pitfalls, and how each gold column is merged |
| `GOLD_DATASET_CONTRACT.md` | What gold guarantees about `facility_month_dataset`: grain and key, columns, dtypes and nullability, label rules, row counts, `_current.json` and the manifest, and where each rule is enforced (`configs/contracts/facility_month_dataset.yaml`) |
| `VALIDATION.md` | `precursor-pipeline validate`: schema (Pandera) and month-over-month drift checks of silver and gold, outputs, exit codes, baselines, DAG wiring, known limitations |
| `bias/` | Data bias slicing on gold (`precursor-pipeline bias-report`): how to run it, what each output means, the gold schema findings and the assignment mapping |
| `adr/` | architecture decision records: `0001-ui-hosting-and-auth.md` (one Cloud Run service, the API under `/api/v1/`, Google sign-in) |
| `data/` | `step2_reference/`: the measured Step 2 drafts (column map, footnotes, value maps, the QM measure timeline, raw headers by vintage) that `configs/column_map.yaml` and `configs/features.yaml` cite as their source |
| `reference/` | reference material, e.g. `column_lineage.xlsx` (raw CMS column → feature lineage) |
| `runbooks/` | how to operate, backfill, recover, promote / roll back; `airflow-local.md` (run the stack), `vm.md` (operate the GCP VM: access, start and stop, deploy and roll back, moving `main`, runs, restore, alerts, costs, troubleshooting, production: the monthly CMS release); `gold-snapshot.md` (snapshot the published gold under DVC); `vertex-l4.md` (Vertex AI access for the agents: enabling gpt-oss, ADC on a laptop, running the L4 proof); `agents.md` (operate the API on Cloud Run: deploy and roll back, the allowlist, the daily cap, logs and traces, costs) |

At the repo root, for the frontend: `PRODUCT.md` (the product brief: users, purpose, constraints and principles) and `DESIGN.md` (the visual system: colours, dark mode, the AI panel, type, motion and components).
