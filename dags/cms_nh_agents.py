"""cms_nh_agents: the agents' batch step after each publish (docs/AGENTS_PLAN.md L10, §1).

Started by every `cms_nh_scores` event (`cms_nh_ml`'s `scores_ready`, after `publish` and `monitor`: emitted only
when scores were published, once `status/latest.json` is the month's) or by hand. Each task is one
`precursor-pipeline agents <command>` in a `precursor-pipeline` container; no business logic here.

    build_evidence    build_corpus      (independent: both start with the run)

- `build_evidence` writes the month's evidence under `agents/evidence/v=YYYY-MM/build=<id>/` and moves
  `agents/evidence/_current.json` to it last (E2). The month is `v` when given, else the newest month `ml_runs`
  records as published, which is the month the triggering `publish` recorded. Unpublished or changed scores are
  exit 2 (no retry); the pointer never moves to an older month.
- `build_corpus` (G1) runs every time: the corpus version is the hash of its passages, so on an unchanged silver it
  publishes nothing new and only rewrites `agents/corpus/_current.json` with the same version. A new version is
  written only when the version changes. Each passage carries its `valid_to_vintage`, and a current wording's is the
  newest CMS month, so every new month gives a new version even when no wording changed (the passage IDs stay the
  same). That moves `_current.json` off the version `evals/evidence_retriever/golden.yaml` pins; `retriever_eval`
  reads the pinned version's folder, not `_current.json`, so it keeps passing (#163). The answer cache misses once,
  and one version folder (about 212 KB) is kept per month.
- The two tasks share nothing (evidence reads the month's scores, silver citations and penalties and `ml_runs`; the
  corpus reads only silver `citation_lookup_versions`), so there is no edge: an evidence failure (e.g. exit 2 on
  changed scores) doesn't hold back the corpus, and the other way round. Either failing still fails the run.
- Neither task writes the metadata store (build-evidence only reads `ml_runs`), so there is no `mirror_metadata`.
- Alerts: a failed run emails through on_dag_failure, once, after the last retry.
- On the VM, the idle shutdown (`infra/vm/pi-down`) and `pi-deploy` wait for a run of this DAG (`pi-busy`).

Created paused: unpause it before the `cms_nh_ml` run whose publish should start it (Airflow keeps no asset events
for a paused DAG).

Params:
  v   null = the newest published month; YYYY-MM builds that month (never older than the one being served)
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import Asset, Param, dag
from utils.alerts import on_dag_failure
from utils.pipeline_operator import PipelineDockerOperator, docker_kwargs, pipeline_env

SCORES = Asset("cms_nh_scores")
AGENTS = "precursor-pipeline agents"
V = "{{ '--v ' ~ params.v if params.v else '' }}"
# Minutes on the VM (the evidence is MBs; the corpus reads one silver file): a hang fails instead of keeping the VM up
TASK_TIMEOUT = timedelta(minutes=30)
# Outlasts both tasks hanging on all 3 tries, even if they wait for each other's slot (2 x (3 x 30 min + 2 x 5 min)
# = 3 h 20 min), so a hang fails as its task
RUN_TIMEOUT = timedelta(hours=4)


@dag(
    dag_id="cms_nh_agents",
    schedule=[SCORES],
    start_date=datetime(2026, 10, 1),
    catchup=False,
    max_active_runs=1,  # one evidence build at a time (the pointer check is not atomic, evidence/build.py)
    is_paused_upon_creation=True,
    dagrun_timeout=RUN_TIMEOUT,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
        "execution_timeout": TASK_TIMEOUT,
    },  # exit 1 only (see the operator)
    on_failure_callback=on_dag_failure,
    params={
        "v": Param(None, type=["null", "string"], pattern=r"^20\d\d-(0[1-9]|1[0-2])$"),
    },
    tags=["agents"],
    doc_md=__doc__,
)
def cms_nh_agents():
    env = f"--env {pipeline_env()}"
    PipelineDockerOperator(
        task_id="build_evidence",
        command=f"{AGENTS} build-evidence {V} {env} --run-id {{{{ run_id }}}}",
        **docker_kwargs(),
    )
    PipelineDockerOperator(
        task_id="build_corpus",
        command=f"{AGENTS} build-corpus {env}",  # it takes no --run-id: it opens only the object store
        **docker_kwargs(),
    )


cms_nh_agents()
