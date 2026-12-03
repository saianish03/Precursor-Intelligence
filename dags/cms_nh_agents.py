"""cms_nh_agents: the agents' batch step after each publish (docs/AGENTS_PLAN.md L10, §1).

Started by every `cms_nh_scores` event (`cms_nh_ml`'s `scores_ready`, after `publish` and `monitor`: emitted only
when scores were published, once `status/latest.json` is the month's) or by hand. Each task is one
`precursor-pipeline agents <command>` in a `precursor-pipeline` container; no business logic here.

    build_evidence    build_corpus      (independent: both start with the run)
           |
    prebuild_briefs                     (L11: after build_evidence)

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
- The two builds share nothing (evidence reads the month's scores, silver citations and penalties and `ml_runs`; the
  corpus reads only silver `citation_lookup_versions`), so there is no edge: an evidence failure (e.g. exit 2 on
  changed scores) doesn't hold back the corpus, and the other way round. Either failing still fails the run.
- `prebuild_briefs` (L11, decision 7: on the VM, to save money) caches Agent 1's `overview` brief of the demo book
  (`configs/demo_book.yaml`) and of the month's 50 riskiest in the agents' answer cache, under the key the API's
  `POST /facilities/{ccn}/brief` reads, so the demo and Agent 4 find them (H2). It opens the month `_current.json`
  names, so it waits for `build_evidence`. Not for `build_corpus`: Agent 1 runs without Agent 2 (here and in K3),
  so a brief never reads the corpus, and a corpus failure mustn't cost the month its briefs. The edge from
  `build_corpus` comes with Agent 2 (then a brief must see the new corpus). It calls Vertex AI as `sa-pipeline` (the image's `agents` extra) and stops itself at
  `prebuild.spend_stop_usd` ($3, `configs/agents_runtime.yaml`): what doesn't fit is skipped and listed, exit 0.
  **No retries:** the stop counts one process's spend, so a retry would get another $3. A brief that failed or was
  answered by the fallback (a Vertex error, a 429) isn't cached and fails the task, so the run goes red and emails.
  To rerun, clear only `prebuild_briefs` of the month's run: it skips every brief already cached. Not a new DAG run:
  `build_evidence` stamps a new `built_at`, so a new manifest sha, which moves every key of the month (every brief
  is paid for again, and the users' cached answers miss once). With `--env dev` (a laptop) it briefs nothing (`--top 0 --book-top-n 0`): no Vertex call,
  and the in-memory cache it would fill is gone when the container exits.
- No task writes the metadata store (build-evidence only reads `ml_runs`), so there is no `mirror_metadata`.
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
# L11's pre-build: 60 briefs, 5 at a time, about 8-12 minutes; a brief's run stops itself at tools.run_timeout_s
# (100 s), so 12 rounds of it is 20 minutes at worst
PREBUILD_TIMEOUT = timedelta(minutes=45)
# Outlasts every task hanging on all its tries, even if they wait for each other's slot (2 x (3 x 30 min + 2 x 5 min)
# + 45 min = 4 h 5 min), so a hang fails as its task
RUN_TIMEOUT = timedelta(hours=5)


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
    evidence = PipelineDockerOperator(
        task_id="build_evidence",
        command=f"{AGENTS} build-evidence {V} {env} --run-id {{{{ run_id }}}}",
        **docker_kwargs(),
    )
    PipelineDockerOperator(
        task_id="build_corpus",
        command=f"{AGENTS} build-corpus {env}",  # it takes no --run-id: it opens only the object store
        **docker_kwargs(),
    )
    prod = pipeline_env() == "prod"
    kwargs = docker_kwargs()
    # prod: the shared answer cache the API reads (D1); dev: in memory, and nothing to brief (no Vertex call)
    kwargs["environment"] = {
        **kwargs["environment"],
        "PI_AGENTS_CACHE_BACKEND": "gcs" if prod else "memory",
    }
    prebuild = PipelineDockerOperator(
        task_id="prebuild_briefs",
        command=f"{AGENTS} prebuild-briefs {env}" + ("" if prod else " --top 0 --book-top-n 0"),
        retries=0,  # the $3 spend stop is per process: a retry would spend another $3 (rerun it by hand)
        execution_timeout=PREBUILD_TIMEOUT,
        **kwargs,
    )
    # not after build_corpus (yet): Agent 1 runs without Agent 2, so a brief never reads the corpus
    evidence >> prebuild


cms_nh_agents()
