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

## Raising a prompt's version (J4)

A prompt's `version` goes up only when its golden set passes. Run llm-eval on your branch, then paste the run's link
into the PR's "Passing llm-eval run:" line. The `Prompt version` check fails until the link points at a successful
llm-eval run. Check that the report in the run's summary is for your agent and your branch.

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
     not the model's real answers.
3. The offline run passes, and CI runs it through `tests/agents/test_eval_harness.py`. Then run llm-eval once on the
   real model.

The targets are in `configs/agents_eval.yaml`; a stricter one for your agent goes under `agents:`.

## Agent 2 (Regulatory Evidence Retriever): what its port adds

`evidence_retriever/golden.yaml` is G5's set, scored today by `agents/retriever_eval.py` (BM25 alone, or the fallback
answer). Agent 2 isn't on `run_agent` yet, so it has no suite here. Once Aakash ports it, the port adds:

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
