# 12 · Observability and evals

**Stub:** `src/returns_agent/lc/evals.py` · **Tests:** `uv run pytest challenges/12_observability_and_evals -v` · **Needs:** 05

## Why this matters here

You already have an eval culture: `agent/run_evals.py` with scenarios, real-model runs and
JSONL history. This challenge brings it into the LangChain world. You observe runs through
callbacks (the same mechanism LangSmith uses), add trace metadata without leaking customer
ids, grade trajectories and answers, and **prove the migration**: every existing scenario
must pass on your new guarded graph.

## Learn first

- Callbacks: `BaseCallbackHandler` events (`on_chat_model_start`, `on_llm_end`,
  `on_tool_start/end/error`...), passed in `config["callbacks"]` and inherited by every
  child run. Tags, metadata and `run_name` in the config.
- Docs → LangSmith: tracing (set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`,
  `LANGSMITH_PROJECT`, and every LangChain/LangGraph run is traced), datasets, experiments,
  evaluators, online evaluation.
- Agent eval styles: **final response** (is the answer right?), **trajectory** (did it take
  the right steps?), **single step** (given this state, is the next action right?).
- LLM-as-judge: a grading prompt plus structured output, and its biases (position, verbosity,
  self-preference).

## Your task

Everything in the stub. `test_every_existing_scenario_passes_on_the_guarded_graph` runs all
scenarios from `agent/scenarios.py` against your challenge 05 graph.

## Done when

All tests pass. Then create a free LangSmith account, set the three env vars, run one
real-model conversation through your graph, and look at the trace tree.

<details><summary>Hints</summary>

- `on_tool_end` gets the tool's output: for ToolNode that is a `ToolMessage` (check its
  `status`) or a `Command`.
- Usage is in `response.generations[i][j].message.usage_metadata`.
- `hashlib.sha256(customer_id.encode()).hexdigest()[:16]`.
- Reuse the scenario runner logic in `agent/run_evals.py`. The outcome now comes from
  state: a `handoff_id` means handed off, a `pending_proposal_id` means awaiting confirmation.
</details>

## Stretch goals

- Upload the scenarios as a LangSmith dataset and run them as an experiment with
  `langsmith.evaluate(...)` and your trajectory evaluator. Compare two prompts side by side.
- Run `--real`-style evals on the graph with 3 runs per scenario and report pass@k and
  pass^k (all k runs pass). Why does pass^k matter more for customer support?
- Calibrate your judge: label 20 answers yourself, measure agreement with the judge, and
  adjust the prompt.
- Use `UsageMetadataCallbackHandler` and compare it with yours.

## Interview questions

<details><summary>1. How do you evaluate an LLM agent?</summary>

On several levels. Unit tests with scripted models check the guarantees (authorization,
confirmation, handoff). A curated offline dataset of realistic scenarios checks final
outcomes, trajectories (right tools, no forbidden actions) and answer quality (reference
checks plus a calibrated LLM judge), repeated several times because runs vary. Report pass
rates, cost and latency. Run it in CI for every prompt, model or tool change. Online:
sample production traces, judge them, collect user feedback, and turn failures into new
dataset cases. Watch dashboards for handoff rate, tool error rate, cost per conversation and
latency percentiles.
</details>

<details><summary>2. Trajectory evals: strict or lenient?</summary>

It depends on what matters. Strict order for safety-critical sequences (look up before
proposing, never confirm). Unordered or superset when several valid paths exist (extra
read-only lookups are fine, as `run_evals.py` already allows with `--real`). Subset to make
sure nothing outside an allowed set happened. Mixing modes per scenario is normal. Grading
only the final answer misses "right answer for the wrong reason" and dangerous detours.
</details>

<details><summary>3. What are the pitfalls of LLM-as-judge?</summary>

Position and verbosity bias, preference for its own model family, sensitivity to prompt
wording, poor calibration of absolute scores, and cost. Mitigations: compare against a
reference answer, use pairwise comparisons or binary pass/fail with a rubric instead of 1–10
scores, give structured output with reasoning first, validate against human labels and
track agreement, and use a different (often stronger) model than the one under test.
</details>

<details><summary>4. What should and shouldn't go into traces?</summary>

Should: inputs and outputs of each step, tool calls and results, model, prompt version,
latency, tokens and cost, errors, and ids to join with your logs (session, hashed user,
release). Shouldn't: raw PII or secrets (hash ids, redact inputs, or use the tracing SDK's
input/output masking), or anything your data processing agreements don't allow to leave
your infrastructure. Set retention and sampling for high-volume production.
</details>
