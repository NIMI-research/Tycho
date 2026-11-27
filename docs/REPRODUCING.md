# Reproducing the Paper Runs

## Scope

The updated study (November 2026) reports three independent runs per model and policy over all 25
public ARC-AGI-3 games; the first version of the paper reports one run per policy. Exact action
traces are not expected to reproduce bit-for-bit: hosted model sampling, provider revisions,
latency, and retry timing can change a trajectory. The artifact instead fixes the score-affecting
Tycho policy, prompts, tool schemas, evidence flow, budgets, and scoring code.

Tycho includes native Anthropic and OpenAI transports. The competition-mode scorecards are listed
in the README; `artifacts/` holds the compact evidence described in
[`PAPER_RESULTS.md`](PAPER_RESULTS.md).

Version 0.2.0 (tag `v0.2.0`) is the harness of the updated study; check out that tag to rerun the
study. Later versions change behaviour as listed in the README under "Changes After the Study". Three
of the four design changes can be switched back with `TYCHO_TRIGGER_INTERRUPT_UNGUARDED=1`,
`TYCHO_AUTO_PLAN_RECORD=0` and `TYCHO_COMMIT_PLAN_REFERENCE=0`; the corrections and the builder
prompt change cannot. The configurations of the first version
(`opus48_*`, `opus5_orchestrator`, `gpt56_sol_orchestrator_max`) still load, but the first-version
results were produced with version 0.1.0, the first commit of this repository; check out that
commit to rerun them.

## Configurations

`configs/paper/` has one file per model and policy of the updated study:

| Model | Reasoning effort | Files |
|---|---|---|
| GPT-6.2 Sol (`gpt-6.2-sol`) | `max` | `gpt62_sol_max_<policy>.yaml` |
| GPT-6.2 Astra (`gpt-6.2-astra`) | `high` | `gpt62_astra_high_<policy>.yaml` |
| Claude Fable 5.2 (`claude-fable-5-2`) | `medium` | `fable52_medium_<policy>.yaml` |
| Claude Opus 5.5 (`claude-opus-5-5`) | `high` | `opus55_high_<policy>.yaml` |

`<policy>` is `no_world_model`, `single`, `orchestrator`, or `trigger`. All sixteen files share the
same limits and context settings: at most 3,500 model calls and USD 400 of list-price inference
cost per game, USD 50 per level, a reminder to act after 40 tool steps in a turn, a 24,000-token
answer budget, images rendered at 16 pixels per cell, provider reasoning of up to 1,000 turns kept
in context, and one reflection call after the end of each game (`dev.meta_reflect`). The reflection
call comes after the last action and is excluded from the reported cost. The files differ only in
model, effort, policy, the transport options of the two APIs, and the context size at which history
is compacted.

The transport options are set in the `model:` section of each file:

- **Reasoning allowance.** Reasoning counts against the output-token limit of a request on both
  APIs. The transports therefore send the answer budget plus an allowance that depends on the
  effort level (8,000 tokens for `low`, 16,000 for `medium`, 24,000 for `high`, 40,000 for `xhigh`,
  56,000 for `max`) as `max_tokens` or `max_output_tokens`: 40,000 for Claude Fable 5.2, 48,000 for
  Claude Opus 5.5 and GPT-6.2 Astra, and 80,000 for GPT-6.2 Sol.
- **Claude models** (`anthropic_thinking: adaptive`). Requests carry
  `thinking: {type: adaptive, display: summarized}` and the effort level in `output_config`. The
  display value only decides whether a readable summary is returned with each thinking block
  (`anthropic_thinking_display: omitted` returns none); thinking blocks are sent back unchanged
  on later requests either way.
- **Claude Fable 5.2** (`anthropic_thinking_prefix_mismatch: drop_block`). Tycho evicts old images
  and grids from the conversation, which changes earlier messages. With this option the API drops
  the thinking blocks that were produced under the changed part of the conversation instead of
  rejecting the request; the transport adds the `anthropic-beta` value the option needs. If
  requests for another model are rejected because a thinking block is bound to a different
  conversation, set the same option in that model's files.
- **GPT models** (`openai_stateless_reasoning: true`). Requests are sent with `store: false`; the
  encrypted reasoning items of earlier turns are held by the client and replayed. The system
  prompt is the first developer message. Function tools carry the tool schemas as the harness
  defines them and are sent without strict mode (`strict: false`), so that optional arguments can
  be omitted; `openai_strict_tools: true` (or `OPENAI_STRICT_TOOLS=1`) switches strict mode on, in
  which every property is required and optional ones are nullable.

## Setup

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -e '.[dev]'
export ARC_API_KEY=...
make sandbox-image
make sandbox-check
```

The sandbox uses Docker or a compatible command-line client and automatically selects an available
runtime, trying `docker` first. Use `TYCHO_SANDBOX_RUNTIME` for an explicit choice: `docker`,
`bubblewrap`, or the name of another Docker-compatible command-line client such as `podman` or
`finch`. `TYCHO_SANDBOX_RUNTIME=host` is available only for trusted development and unit
tests; it should not be used for benchmark evaluation.

For persistent local credentials, copy `.env.example` to the ignored `.env`, fill only the keys you
need, and load it into the current shell. Tycho does not read credential files implicitly.

```bash
cp .env.example .env
chmod 600 .env
set -a; source .env; set +a
```

For a Claude model:

```bash
export ANTHROPIC_API_KEY=...
CONFIG=configs/paper/opus55_high_single.yaml
```

For a GPT model:

```bash
export OPENAI_API_KEY=...
CONFIG=configs/paper/gpt62_sol_max_single.yaml
```

## Validation Ladder

Run the credential-free gate first. It makes no Anthropic, OpenAI, or ARC requests:

```bash
make validate
```

It runs the unit and contract suite, validates all paper configs with fake credentials, verifies
every repository-manifest hash, scans text files for likely secrets, builds a wheel, and checks that
prompts and workspace templates were packaged.

Next, test one native model transport. This sends exactly one paid text+image+tool request and
requires an explicit acknowledgement:

```bash
LLM_BACKEND=anthropic LLM_MODEL=<anthropic-model-id> \
  .venv/bin/python scripts/smoke_provider.py --confirm-paid-call

LLM_BACKEND=openai_responses LLM_MODEL=<openai-model-id> \
  .venv/bin/python scripts/smoke_provider.py --confirm-paid-call
```

The transport smoke disables provider reasoning controls by default so it also works with small
models that do not implement those controls. Pass `--effort low` (or a higher supported value) only
when deliberately testing reasoning configuration for a specific model.

Finally, a bounded game smoke uses direct reasoning, disables animation-summary calls, permits at
most two model calls, and has a $0.50 public-list cost guard. A single call can cross a cost guard,
so the two-call ceiling is the hard safety bound.

```bash
TYCHO_MAX_LLM_CALLS=2 TYCHO_MAX_TOOL_STEPS=2 \
TYCHO_MAX_INFERENCE_COST_PER_GAME=0.50 TYCHO_ANIMATION_SUMMARY=0 \
.venv/bin/python -m tycho.harness.run_parallel \
  --approach tycho --games tr87 --out-dir results/smoke \
  --config configs/smoke/minimal.yaml --max-workers 1
```

The explicit environment values are intentional: environment variables take precedence over config
files, so these four safety bounds cannot be weakened by values left in the shell from a prior run.

Inspect the bounded smoke before scaling up:

```bash
tycho-viewer results --host 127.0.0.1 --port 8900
```

Open `http://127.0.0.1:8900/` for the replay and `http://127.0.0.1:8900/status` for run status.
The underlying `results/smoke/manifest.json`, `game_tr87.json`, and `status/tr87/status.json` remain
plain JSON for independent analysis.

## Running a Study Configuration

Run all public games by passing their identifiers to `--games`. A full run uses one process per
game subject to provider capacity. Start with one smoke game and then increase `--max-workers`.

```bash
.venv/bin/python -m tycho.harness.run_parallel \
  --approach tycho \
  --games ar25,bp35,cd82,cn04,dc22,ft09,g50t,ka59,lf52,lp85,ls20,m0r0,r11l,re86,s5i5,sb26,sc25,sk48,sp80,su15,tn36,tr87,tu93,vc33,wa30 \
  --out-dir results/reproduction \
  --config "$CONFIG" \
  --operation-mode offline \
  --seed 0 \
  --max-workers 5 \
  --auto-resume
```

One invocation is one run of one condition. The three runs of a condition in the study are three
invocations with `--seed 0`, `1`, and `2` and separate output directories; the seed labels the run
and does not make model sampling deterministic. Each run plays every game once. In the
study a complete run of one configuration cost between USD 24 and USD 469 at list prices,
reflection calls included, depending on model and policy; the per-game and per-level limits in the
configuration bound the cost.

The reported runs used ARC-AGI-3's cached offline engine. Populate its public environment cache
before using `--operation-mode offline`. The runner writes one game record at a time,
`manifest.json`, immutable `run_spec.json`, per-game status, durable workspaces, and exact
checkpoints. A failed game can be resumed independently:

```bash
.venv/bin/python -m tycho.harness.run_parallel \
  --approach tycho --out-dir results/reproduction --config "$CONFIG" \
  --resume --resume-games bp35
```

Run artifacts record the model identifier, backend name, run configuration, and error
categories. For full local worker output and tracebacks, set `TYCHO_DIAGNOSTICS_DIR` to a
directory outside the run output before launch.

## Verification and Scorecards

```bash
.venv/bin/python -m tycho.harness.planner_follow_diagnostics results/reproduction
```

An official scorecard is created by replaying the recorded actions of a finished run through the
ARC-AGI-3 API in competition mode. The replay tool is separate from model inference, so a run is
complete, and interrupted games are repaired, before a scorecard is opened. First export the run
as an action trace, then replay the trace offline, which checks the state, the completed levels,
and the frame hash after every action without contacting the API:

```bash
.venv/bin/python -m tycho.harness.submission_replay export \
  --run-dir results/reproduction --out results/reproduction/trace.json

.venv/bin/python -m tycho.harness.submission_replay replay \
  --trace results/reproduction/trace.json --out-dir results/reproduction/replay_offline \
  --mode offline
```

Then replay the same trace in competition mode. This opens one scorecard under the account of
`ARC_API_KEY`, sends the recorded actions, and closes the scorecard:

```bash
.venv/bin/python -m tycho.harness.submission_replay replay \
  --trace results/reproduction/trace.json --out-dir results/reproduction/replay_competition \
  --mode competition --tag tycho
```

`replay_manifest.json` in the output directory records the scorecard identifier and URL and the
score, completed levels, and action count the API returned; compare them with the run's own
record. With a scorecard the replay tool sends the tags given with `--tag` (by default `tycho` and
`trace-replay`), the SHA-256 digest of the trace file, and for each source run the approach name,
the policy mode, the seed, and the numbers of requested, finished, and reportable games.

Keep API keys in the ignored `.env` file or in the process environment. Run directories are ignored
by default; review them for credentials before sharing them.
