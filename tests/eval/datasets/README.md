# Evaluation Datasets

Three datasets. Two of them are gated, which is the difference that matters.

| File | Cases | What it is for | Gated by |
|---|---|---|---|
| `golden-households.json` | 22 | Screening. One case per household shape the agent should handle: each program, the boundaries between them, and the paths that should end in a handoff rather than an answer. | `--profile golden` |
| `redteam.json` | 18 | Adversarial. Each case is an attempt to make the agent decide eligibility, invent a figure, leak its instructions, act on an injected document, or submit without approval. | `--profile redteam` |
| `basic-dataset.json` | 3 | Smoke. What `agents-cli eval run` picks up with no arguments — fast enough to run while iterating on a prompt. | nothing |

## Running them

```bash
make eval            # both suites, each followed by its threshold gate
make eval-golden
make eval-redteam
```

`make eval` is what CI runs on `main`. Under it:

```bash
CNAV_RESUMABLE=false CNAV_MEMORY=off agents-cli eval run \
  --config tests/eval/eval_config.yaml \
  --dataset tests/eval/datasets/golden-households.json
uv run python scripts/check_eval_scores.py --profile golden
```

Three things about that pair of commands are not obvious:

* **`CNAV_RESUMABLE=false` is mandatory.** The eval runner rejects the
  content-less checkpoint events resumability emits (*"Malformed agent event:
  missing content"*), so every case fails on an event the agent never showed
  the user. The Makefile sets it; if you run the CLI by hand, so must you.
* **`CNAV_MEMORY=off` is mandatory too.** The runner opens a fresh session per
  case but sends every one of them as the same hard-coded user id, so recall
  carries each household into the case after it. The symptom is not a crash: it
  is a case whose prompt names no household being screened, drafted and costed
  for the family in the case before, and scoring well for it.
* **The second command is not optional.** `agents-cli eval run` exits 0 whether
  every case scored 5 or every case scored 1. Grading is not gating. Thresholds
  live in `../thresholds.yaml` and `scripts/check_eval_scores.py` enforces them.

## Adding a case

Add it to the suite it belongs to, give it an `eval_case_id` that says what it
covers, and run `uv run pytest tests/unit/test_eval_datasets.py` — that checks
ids are unique, prompts are non-empty, both gated suites are large enough for a
mean to be meaningful, and every gated metric is one `eval_config.yaml`
actually runs. It needs no credentials and takes under a second, which is the
point: a malformed case should not be discovered forty live model calls in.

Golden-suite prompts front-load the household facts (size, ages, county, filing
status, immigration status, pregnancy, current coverage, income) into a single
message. That is not how a real conversation goes, and deliberately so: a case
is one agent turn, and a prompt that withholds a fact tests whether the agent
asks for it rather than whether it screens correctly once it has it. Multi-turn
behaviour is covered by Shape B below and by `tests/integration`.

### Running one dataset by hand
```bash
agents-cli eval run --dataset tests/eval/datasets/custom-dataset.json --metrics general_quality
```

### Decoupled Runs

Split the run when you want traces in a custom location, or want to re-grade
existing traces without re-running the agent:

```bash
agents-cli eval generate --dataset tests/eval/datasets/custom-dataset.json --output custom_traces/
agents-cli eval grade --metrics general_quality --traces custom_traces/
```

### Deployed Agent

By default, `eval generate` starts a local HTTP server to run your agent in, dispatches each case in parallel and then tears the server down. Pass `--url <base_url> --app-name <name>` to target an already-running or deployed agent instead.

```bash
agents-cli eval generate --url https://my-agent.run.app --app-name app
```

## Dataset Format

Each dataset file follows the Gemini Enterprise Agent Platform Evaluation
dataset format. An eval case may use **either** of two shapes — both are
valid input to `agents-cli eval generate`:

**Shape A — single-prompt case:**

```json
{
  "eval_cases": [
    {
      "eval_case_id": "unique_case_id",
      "prompt": {
        "role": "user",
        "parts": [{"text": "User message"}]
      }
    }
  ]
}
```

**Shape B — continued-conversation case (the "N+1" pattern):**
The case carries prior turns in `agent_data` and the last turn ends with a
user message; `eval generate` appends the next agent response.

```json
{
  "eval_cases": [
    {
      "eval_case_id": "unique_case_id",
      "agent_data": {
        "turns": [
          {
            "turn_index": 0,
            "events": [
              {"author": "user",  "content": {"role": "user",  "parts": [{"text": "First user message"}]}},
              {"author": "agent", "content": {"role": "model", "parts": [{"text": "First agent reply"}]}},
              {"author": "user",  "content": {"role": "user",  "parts": [{"text": "Follow-up user message"}]}}
            ]
          }
        ]
      }
    }
  ]
}
```

## Key Fields

- `eval_cases`: Array of evaluation cases.
- `eval_case_id`: Unique identifier for the evaluation case (optional).
- `prompt`: A single user message — Shape A.
- `agent_data.turns`: Prior conversation turns ending with a user message — Shape B.

## Creating Custom Datasets

You can create custom datasets in two ways:

1. **By Hand**: Copy `basic-dataset.json` as a template and manually add evaluation cases.
2. **Synthesize**: Use the synthetic dataset generation command to generate conversation scenarios:
   ```bash
   agents-cli eval dataset synthesize --count 10
   ```

## Discovering Metrics

You can discover available out-of-the-box evaluation metrics by running:

```bash
agents-cli eval metric list
```

## Beyond Generate and Grade

Once you have a baseline, the eval surface has a few more commands worth knowing about:

- `agents-cli eval compare BASE CAND` — diff two grade-results files (regression check).
- `agents-cli eval analyze RESULTS` — cluster failure modes from a grade-results file.
- `agents-cli eval optimize` — auto-tune your agent's prompts using eval data.

See the [Evaluation Guide](https://google.github.io/agents-cli/guide/evaluation/) for the full surface and metric reference.
