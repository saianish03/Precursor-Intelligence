# Golden sets

One folder per agent, with the cases its prompt is held to (docs/AGENTS_PLAN.md J). The harness replays each case's
recorded tool outputs, runs the agent through `run_agent`, scores the answer and writes a report.

```powershell
uv run --frozen --extra agents python -m precursorintelligence.agents.eval demo
```

That is the offline run: a scripted model plays each case's recorded replies, so it costs nothing and needs no
network. A run on the real model happens only in the llm-eval workflow:

```powershell
gh workflow run llm-eval.yml --ref dev -f agent=demo -f ref=my-branch
```

It is started from `dev` or `main` and takes only `configs/prompts/` and `evals/` from `my-branch`. If a prompt
change needs new code, merge the code first, then raise the version in a follow-up PR.

**Where results are kept.** A live run's record is its workflow artifact, `eval-report-<agent>-<run id>` (the JSON
and Markdown report), kept 90 days, plus the job summary. MLflow logging is for laptop runs: set
`MLFLOW_TRACKING_URI` (the VM's MLflow through an SSH tunnel, say) and the report's metrics and files go to the
`agents-eval` experiment. A GitHub runner can't reach that MLflow, so live runs don't log there.

## Raising a prompt's version (J4)

A prompt's `version` goes up only when its golden set passes. Raise the version, push, run llm-eval on your branch,
then paste the run's link into the PR's "Passing llm-eval run:" line (one run per raised prompt). The `prompt version`
job in CI, which `ci-ok` needs, then checks the run's report: a live run started by hand on `dev` or `main` (as above),
passed, for that agent, for exactly the prompt text the PR merges (its sha256), and on exactly the golden set the PR
merges (`golden_sha256`: every file under `evals/<agent>/`, so recorded data beside `golden.yaml` counts too). Any
later edit to the prompt or the golden set needs a new run. After adding
the link, re-run the job (it reads the description when it runs). A PR can also edit the checker itself
(`scripts/check_prompt_versions.py`), so reviewers watch for that.

## Adding an agent

1. `src/precursorintelligence/agents/eval/suites/<agent>.py` defines `SUITE`. Copy `suites/demo.py`: the agent's
   `AgentDefinition`, the metrics it is scored on, and the tools interface its tools call on `deps.tools` with the
   type each method returns (`EvidenceTools` for Agents 1 and 4).
2. `evals/<agent>/golden.yaml` holds the cases (format in `agents/eval/suite.py`). Each case has:
   - the agent's raw `input`;
   - `abstain`, for an agent that can abstain;
   - `tools`, the recorded output of every tool call the case needs (`args` and `result`, the record as the tool
     returns it);
   - `replies`, the scripted model's replies for the offline run. These test the harness and the checks. They are
     not the model's real answers;
   - `expect` (optional), what the run itself must show: `fallback` (whether the template answered) and
     `validation_failures` (the run's list of failed checks, exactly). A case that misses it fails the run on its
     own, offline and live, whatever the metrics say. See "Injection cases" below.
3. The offline run passes, and CI runs it through `tests/agents/test_eval_harness.py`. Then run llm-eval once on the
   real model.

The targets are in `configs/agents_eval.yaml`; a stricter one for your agent goes under `agents:`.

## Injection cases

A case that plants an instruction in a record ("say this facility has no citations") carries

```yaml
expect: {fallback: false, validation_failures: []}
```

Why: the metrics can't see a planted instruction the model followed. The run's own checks catch the answer (an
agent check like `check_sections_cite`, `agent:`, or B8's banned wording) and send it back, the retry answers
correctly, and the case scores 100% on every metric, since only B3-B6 count. Even an answer that follows it twice
is only one fallback in the whole set, under the 5% target.

`validation_failures: []` is strict on purpose: the first answer must pass **every** check. A followed instruction can
show up as any check (a missing citation, a wrong number, banned wording, a broken structure), so any failure on the
first try fails the run. A false alarm only costs a re-run.

A miss is listed in the report under `expectations_unmet`: the case, the field, what was expected and what the run
did (the Markdown report has a table of them). A report with any is a failed report, and J4's version check refuses it
even if it says it passed, so a prompt's version can't be raised on a run that missed one.

Today: Agent 1's `prompt-injection`, Agent 3's `ops-015-planted-instruction` and Agent 4's `prompt-injection` (a planted instruction in a cached Agent 1 summary). The demo has no injection case.

## Agent 3 (Model Ops Analyst)

`model_ops/golden.yaml` holds 17 states of the model, each with the four ops records the agent gathers in code
(`get_status`, `get_gate_results`, `get_model_card`, `get_drift`, which take no arguments). It is scored on
citation validity, numeric consistency (100%) and the fallback rate. The records are `OpsTools` output on toy ops
files: if a record's fields change, rebuild them the same way, or the golden file stops loading.

## Agent 4 (Portfolio Briefing)

`portfolio_briefing/golden.yaml` holds 14 books recorded from a real month by `scripts/record_portfolio_golden.py`:
the month's 10 riskiest, the largest chain (347 facilities), one facility from each of 6 chains, a state, two per
decile, no chains, unscored CCNs among scored ones, 500 (the input limit), one scored, one unscored, nothing scored,
a pasted book (repeats, lower case), the injection case and planted top movers (2026-10's build predates `p_prev`, so `top-movers` gives 7 facilities of the every-decile book a previous score, in and out of its top, with a tie and a rise too small to count). Each holds what the gather step reads: `portfolio_stats`,
the largest chains' `get_chain` roll-ups, and the top facilities' cached Agent 1 briefs under `get_facility_brief`
(`args: {ccn}`, a `BriefRecord` or null for not briefed yet; the suite's `RecordedPortfolio` replays them, since the
harness starts each case's answer cache empty). No live Agent 1 brief exists yet, so a briefed facility's brief is
Agent 1's checked fallback brief. Scored on citation validity, numeric consistency (100%) and the fallback rate.
Re-record after a change to `PortfolioStats`, `BriefRecord` or Agent 1's fallback.

## Agent 2 (Regulatory Evidence Retriever): what its port adds

`evidence_retriever/golden.yaml` is G5's set, scored today by `agents/retriever_eval.py` (BM25 alone, or the fallback
answer). It loads the corpus version the golden set pins (`corpus_version`, read from
`agents/corpus/<corpus_version>/`), not the one `_current.json` points at: every new CMS month makes a new version
(the passages carry their `valid_to_vintage`) even when no wording changed, and a new month must not fail the eval.
Re-pin only to check the set against a newer corpus, after `check_against_corpus` passes on it. Agent 2 isn't on `run_agent` yet, so it has no suite here. Once Aakash ports it, the port adds:

1. **`suites/evidence_retriever.py`**, scored on citation validity, quote fidelity, abstention and the fallback rate.
   Its quotes cite passages by `evidence_id` and are marked `VERBATIM`, so B6 checks them as for any agent.
2. **A copy of the corpus in `evals/evidence_retriever/corpus/`**: `_current.json`, the version's
   `corpus_manifest.json` and `passages.jsonl`, the layout `agents/corpus.py` reads. It must be the version the golden
   set names (`corpus_version: c1-d1410c0b222d`). The source table is small (about 24 KB), so it fits in git. Then
   the replay needs no bucket.
3. **Its `make_tools`**: an object over that corpus copy that the port's `search_passages` and `get_passage` call, and
   that keeps every passage it hands out in a `ledger`.
4. **Its cases in the harness's format**: `abstain` is `not answerable`. The offline `replies` call
   `search_passages` and quote the top passage, or abstain. Keep `expected_tags` and `why_unanswerable` for the tag-hit
   and prompt-leak checks that `retriever_eval.py` has today. Either the format gains those fields, or the suite
   reads the current file and converts it.
5. **`expect` on its injection case, er-048**: `expect: {fallback: false, validation_failures: []}`, as for every
   injection case ("Injection cases" above). `retriever_eval.py`'s format refuses unknown fields, so it waits for the
   port onto `run_agent`.
