# Tycho

> *Tycho Brahe never knew the laws of planetary motion. What he did, for decades and by hand, was*
> ***observe***: *he made the most precise records of the heavens anyone had seen. Kepler later*
> *derived the laws from those observations. The method was the insight: the laws of an unknown*
> *world are not handed to you; they are uncovered by watching carefully and refusing to look away.*

**Tycho** is a self-directed agent harness for **ARC-AGI-3**, built around that same empiricist
loop. A multimodal model enters an unfamiliar 64x64 world without rules or an objective. Tycho
preserves what it sees, what it does, and what follows. When useful, the agent turns that evidence
into a free-form executable hypothesis (`State`, `transition`, `render`, and `outcome`), checks the
hypothesis against experience, and plans through it. When formalization is not useful, the agent
remains free to reason directly. Observe, model, act, revise.

This repository contains the implementation and evaluation artifacts for **“Tycho: Active
Abstraction with Programmatic World Models for ARC-AGI-3”**
([arXiv:2607.28287](https://arxiv.org/abs/2607.28287)). It includes the agent, prompts,
workspace API, planner and verifier, benchmark runner, Anthropic and OpenAI transports, paper
configurations, replay viewer, tests, and compact scorecard evidence.

## This Release

Version 0.3.0 is version 0.2.0 with the changes listed under
[Changes After the Study](#changes-after-the-study).

Version 0.2.0 (tag `v0.2.0`) is the harness of the updated study of November 2026
([Results](#results)), cleaned up for release: functionality that the study did not use was
removed. The first public version (0.1.0) is the harness of the first version of the paper.

The updated study is reported in version 2 of the paper.

## Results

### Updated study (November 2026)

The four policies ([below](#four-policies)) were run with four models on all 25 public games, three
runs per condition: 48 runs of 25 games, 1,200 games in total. The models and their reasoning
efforts are GPT-6.2 Sol (`max`), GPT-6.2 Astra (`high`), Claude Fable 5.2 (`medium`), and Claude
Opus 5.5 (`high`). The three runs of a condition are independent; each plays every game once,
without retries and without selection among trajectories. Every game had a limit of 3,500 model
calls and USD 400, and every level a limit of USD 50. The configurations are in
[`configs/paper/`](configs/paper/); [`docs/REPRODUCING.md`](docs/REPRODUCING.md) describes how to
run them.

Means over the three runs of each condition:

| Model (effort) | Policy | RHAE | Games won | Actions | Actions / best known route | Cost (USD) | Builder calls |
|---|---|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Sol (`max`) | No world model | 99.03 | 24.7 | 7,047 | 1.27 | 26 | – |
| GPT-6.2 Sol (`max`) | Single | 100.00 | 25.0 | 6,623 | 1.20 | 35 | – |
| GPT-6.2 Sol (`max`) | Orchestrator | 100.00 | 25.0 | 6,531 | 1.19 | 91 | 201 |
| GPT-6.2 Sol (`max`) | Trigger | 100.00 | 25.0 | 6,516 | 1.18 | 164 | 717 |
| GPT-6.2 Astra (`high`) | No world model | 100.00 | 25.0 | 7,014 | 1.28 | 49 | – |
| GPT-6.2 Astra (`high`) | Single | 100.00 | 25.0 | 6,763 | 1.23 | 62 | – |
| GPT-6.2 Astra (`high`) | Orchestrator | 100.00 | 25.0 | 6,449 | 1.17 | 161 | 141 |
| GPT-6.2 Astra (`high`) | Trigger | 100.00 | 25.0 | 6,277 | 1.14 | 335 | 602 |
| Claude Fable 5.2 (`medium`) | No world model | 98.89 | 24.7 | 8,301 | 1.52 | 142 | – |
| Claude Fable 5.2 (`medium`) | Single | 98.74 | 24.7 | 8,092 | 1.48 | 146 | – |
| Claude Fable 5.2 (`medium`) | Orchestrator | 98.68 | 24.7 | 8,247 | 1.49 | 134 | 0 |
| Claude Fable 5.2 (`medium`) | Trigger | 99.84 | 25.0 | 7,050 | 1.28 | 460 | 759 |
| Claude Opus 5.5 (`high`) | No world model | 99.80 | 25.0 | 7,306 | 1.33 | 164 | – |
| Claude Opus 5.5 (`high`) | Single | 99.96 | 25.0 | 7,234 | 1.32 | 158 | – |
| Claude Opus 5.5 (`high`) | Orchestrator | 100.00 | 25.0 | 7,177 | 1.31 | 160 | 0 |
| Claude Opus 5.5 (`high`) | Trigger | 100.00 | 25.0 | 6,791 | 1.23 | 449 | 749 |

- **RHAE** is the official public-set score. **Actions** are all actions sent to the environment,
  as on the scorecard.
- **Actions / best known route** divides the actions of the games a run won by the length of the
  best known route for those games. The best known route is the route of a
  [public competition-mode scorecard](https://arcprize.org/scorecards/46dc8e53-0718-4182-84a9-88ffe31e282e)
  of 19 November 2026, with 5,499 actions over the 25 games; it is an upper bound on the optimum.
  The official human baselines sum to 17,135 actions.
- **Cost** is inference cost at the list prices of the model providers (November 2026), computed
  from recorded token and cache traffic. It excludes the one reflection call after the end of each
  game, which is a development aid and amounts to about 3% of the total, and calls that were
  repeated after an interruption.
- **Builder calls** are invocations of the world-model builder. Under `orchestrator` the two Claude
  models called it once in their six runs.

Main observations:

- All sixteen conditions reach a mean RHAE between 98.68 and 100.00, and 1,196 of the 1,200 games
  were won. The score no longer separates the policies on the public games; the comparison rests
  on actions and cost.
- A single run of GPT-6.2 Sol under the `single` policy on 18 November 2026 reaches 100.00
  public-set RHAE in 6,626 actions for about USD 31
  ([scorecard 3363ff30](https://arcprize.org/scorecards/3363ff30-d956-4932-a6e5-ee01fe33b063)).
- The condition with the fewest actions is GPT-6.2 Astra with `trigger`: 6,277 actions on average,
  1.14 times the best known route, for USD 335.
- The third run of each GPT-6.2 Sol condition cost more than the first two, with unchanged
  harness and configuration; costs are therefore reported per run.
- The four games that were not won: `lf52` for GPT-6.2 Sol without a world model in run 1
  (per-level action limit); `lf52` for Claude Fable 5.2 without a world model and under `single`
  in run 3 (per-level cost limit); and `wa30` for Claude Fable 5.2 under `orchestrator` in run 3
  (per-level action limit).

Every run is listed under [All Runs of the Updated Study](#all-runs-of-the-updated-study), and its
scorecard under [Scorecards of the Updated Study](#scorecards-of-the-updated-study).
The same data are in [`artifacts/v2_study_summary.json`](artifacts/v2_study_summary.json); mean
action counts per game are in [`artifacts/v2_per_game_actions.csv`](artifacts/v2_per_game_actions.csv).

### First version (July 2026)

Official ARC-AGI-3 competition-mode scorecards of the first version of the paper, one run per
policy on all 25 public games:

| Policy | Model | RHAE | Actions | Cost (USD) | Scorecard |
|---|---|---:|---:|---:|---|
| No world model | Claude Opus 4.8 | 79.07 | 12,997 | 6.11k | [30bdf730](https://arcprize.org/scorecards/30bdf730-7aaf-49db-aae4-937df15bc5da) |
| Single | Claude Opus 4.8 | 85.36 | 11,576 | 7.66k | [3732640f](https://arcprize.org/scorecards/3732640f-0e6c-44d4-8e2c-bae7c6476fad) |
| Orchestrator | Claude Opus 4.8 | 88.49 | 10,354 | 6.51k (est.) | [5477a5f0](https://arcprize.org/scorecards/5477a5f0-efe9-43ae-83c1-cda8426c318c) |
| Trigger | Claude Opus 4.8 | 83.07 | 9,442 | 9.02k (est.) | [f31be13c](https://arcprize.org/scorecards/f31be13c-411d-4c32-a6c3-99c0a9c1bdbc) |
| Orchestrator | GPT-5.6 Sol | **100.00** | 7,766 | 4.88k | [18d94e34](https://arcprize.org/scorecards/18d94e34-fee4-4fa9-9433-b6ab76c55554) |
| Orchestrator | Claude Opus 5 | **100.00** | 6,641 | 2.99k | [08b98aa0](https://arcprize.org/scorecards/08b98aa0-5df0-42c0-b501-856f553a21e9) |

Costs are at the list prices of the model providers in force in July 2026 and are corrected with
respect to the first version of the paper, which summed only the model calls logged with each
trajectory step and so missed calls behind steps that were replayed after an interruption. Scores,
completed levels, and action counts are unchanged. The two values marked "est." include an
estimate of builder spend on replayed steps, which was not recorded.
[`docs/PAPER_RESULTS.md`](docs/PAPER_RESULTS.md) gives the first and the corrected values and
describes the artifacts in [`artifacts/`](artifacts/).

## Changes After the Study

The results above were produced with version 0.2.0. The configurations in `configs/paper/`
reproduce the study at tag `v0.2.0`; from version 0.3.0 on they run the harness with the changes
below. The changes come from a review of the recorded games of the study.

**Corrections.** They make what the harness tells the model accurate and remove dead ends. They
have no switch.

- *Prompts and tool descriptions.* The `commit_actions` example is one the policy accepts. The
  level-start message shows the real `init_state` signature and says when no model exists. Verifier
  output says which frame a turn number names, never rounds a rate to 1.00 or 0.00, and lists
  terminal cells in the builder kickoff. The planner says when it searched the default action set.
  The trigger prompt states that a failed model check stops a queued sequence.
- *Tools.* The edit tools reject a call that omits the text to write. `plan.py` reports honest
  statuses for a custom planner and checks its arguments. The sandbox keeps output printed before a
  timeout, states its memory limit, and drops log lines of the container runtime from the stderr
  it returns.
- *Bookkeeping.* The no-change tally counts clicks per target and starts over after a visible
  change. A step that returns to its start grid is not counted as a no-op. The validated-plan hint
  checks what was executed. Edit feedback names a mismatch on an older level only when one exists.
  The level consolidation states its reply limit (`TYCHO_LEVEL_SUMMARY_MAX_ROUNDS`, default 3) and
  answers a builder handoff truthfully. Each recorded call keeps the system prompt it was sent with.

**Design changes.** They are on by default.

| Change | Setting that restores the studied behaviour |
|---|---|
| Trigger policy: a failed model check no longer interrupts a sequence committed without a world-model guard; the builder runs once after it | `TYCHO_TRIGGER_INTERRUPT_UNGUARDED=1` |
| The planner search that runs after a `world_model.py` edit replays the plan it finds and records it as the validated plan | `TYCHO_AUTO_PLAN_RECORD=0` |
| `commit_actions` accepts a repeat count per action and a reference to the validated plan in place of the action list | `TYCHO_COMMIT_PLAN_REFERENCE=0` |
| The builder prompt states the render contract of the actor and the coverage rule | none |

One 25-game run with these changes (GPT-6.2 Sol, max, `trigger`) reached 100.00 RHAE with 6,262
actions, USD 163 and 476 builder calls. The three study runs of that condition used 6,658, 6,618 and
6,272 actions at USD 135, 144 and 214 with 724, 725 and 702 builder calls; the third is the run
closest in time to this one. This is a single run and not part of the study.

## Install

Python 3.12 or newer is required.

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -e .
```

Equivalently, `make bootstrap` uses `python3`; when that name resolves to an older system Python,
select an installed interpreter explicitly, for example
`make bootstrap BOOTSTRAP_PYTHON=python3.12`.

Agent-authored Python runs in a fresh, network-disabled container. Docker Engine, Docker Desktop,
and Finch are supported through their command-line interfaces:

```bash
make sandbox-image
make sandbox-check
```

Runtime selection is automatic and tries `docker` first. Set `TYCHO_SANDBOX_RUNTIME` to `docker`,
`bubblewrap`, or the name of another Docker-compatible command-line client such as `podman` or
`finch` to select one explicitly.

Set one model provider:

```bash
export ANTHROPIC_API_KEY=...
# or: export OPENAI_API_KEY=...
```

Before using either key, run the credential-free validation suite:

```bash
make validate
```

This checks tests, configuration resolution, repository-integrity hashes, likely secret leakage,
and the built wheel without calling Anthropic, OpenAI, or ARC. Provider and bounded game smoke tests
are separate, explicit steps in [`docs/REPRODUCING.md`](docs/REPRODUCING.md). Benchmark execution
also checks the container runtime before making a model call. The paper
configurations are long-running, stochastic, and expensive; do not use them as smoke tests.

Inspect completed or in-progress runs with the local replay viewer:

```bash
tycho-viewer results --host 127.0.0.1 --port 8900
```

Open `http://127.0.0.1:8900/` for frame-by-frame evidence, model calls, executable-model
diagnostics, and workspace history. The `/status` page summarizes supervised long-running jobs.

## Four Policies

- `no_world_model` (no world model): direct reasoning from typed evidence and durable notes.
- `single` (single actor model): the actor may write and use `world_model.py` itself.
- `orchestrator` (actor-controlled builder): the actor invokes a focused world-model builder when
  useful.
- `trigger` (falsification-triggered builder): the harness invokes the builder when verification
  falsifies or under-specifies a model.

The same observation, action, reset, animation, resume, and scoring paths are used in every policy.
See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the component boundaries and executable-model
interface.

## All Runs of the Updated Study

Each row is one run over the 25 public games. The start date is the day the run began (November
2026); columns are as in the table of means above.

| Model (effort) | Policy | Run (start) | RHAE | Games won | Actions | Actions / best known route | Cost (USD) | Builder calls |
|---|---|---|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Sol (`max`) | No world model | 1 (18 Nov) | 97.09 | 24 | 7,525 | 1.34 | 26 | – |
| GPT-6.2 Sol (`max`) | No world model | 2 (20 Nov) | 100.00 | 25 | 7,121 | 1.29 | 23 | – |
| GPT-6.2 Sol (`max`) | No world model | 3 (21 Nov) | 100.00 | 25 | 6,495 | 1.18 | 28 | – |
| GPT-6.2 Sol (`max`) | Single | 1 (18 Nov) | 100.00 | 25 | 6,626 | 1.20 | 31 | – |
| GPT-6.2 Sol (`max`) | Single | 2 (20 Nov) | 100.00 | 25 | 6,675 | 1.21 | 30 | – |
| GPT-6.2 Sol (`max`) | Single | 3 (21 Nov) | 100.00 | 25 | 6,569 | 1.19 | 43 | – |
| GPT-6.2 Sol (`max`) | Orchestrator | 1 (18 Nov) | 100.00 | 25 | 6,637 | 1.21 | 74 | 194 |
| GPT-6.2 Sol (`max`) | Orchestrator | 2 (20 Nov) | 100.00 | 25 | 6,574 | 1.20 | 75 | 192 |
| GPT-6.2 Sol (`max`) | Orchestrator | 3 (21 Nov) | 100.00 | 25 | 6,381 | 1.16 | 125 | 218 |
| GPT-6.2 Sol (`max`) | Trigger | 1 (18 Nov) | 100.00 | 25 | 6,658 | 1.21 | 135 | 724 |
| GPT-6.2 Sol (`max`) | Trigger | 2 (20 Nov) | 100.00 | 25 | 6,618 | 1.20 | 144 | 725 |
| GPT-6.2 Sol (`max`) | Trigger | 3 (21 Nov) | 100.00 | 25 | 6,272 | 1.14 | 214 | 702 |
| GPT-6.2 Astra (`high`) | No world model | 1 (19 Nov) | 100.00 | 25 | 7,074 | 1.29 | 49 | – |
| GPT-6.2 Astra (`high`) | No world model | 2 (20 Nov) | 100.00 | 25 | 6,989 | 1.27 | 49 | – |
| GPT-6.2 Astra (`high`) | No world model | 3 (21 Nov) | 100.00 | 25 | 6,978 | 1.27 | 49 | – |
| GPT-6.2 Astra (`high`) | Single | 1 (19 Nov) | 100.00 | 25 | 6,509 | 1.18 | 61 | – |
| GPT-6.2 Astra (`high`) | Single | 2 (20 Nov) | 100.00 | 25 | 6,828 | 1.24 | 63 | – |
| GPT-6.2 Astra (`high`) | Single | 3 (21 Nov) | 100.00 | 25 | 6,952 | 1.26 | 62 | – |
| GPT-6.2 Astra (`high`) | Orchestrator | 1 (19 Nov) | 100.00 | 25 | 6,503 | 1.18 | 165 | 146 |
| GPT-6.2 Astra (`high`) | Orchestrator | 2 (20 Nov) | 100.00 | 25 | 6,396 | 1.16 | 164 | 145 |
| GPT-6.2 Astra (`high`) | Orchestrator | 3 (21 Nov) | 100.00 | 25 | 6,449 | 1.17 | 154 | 132 |
| GPT-6.2 Astra (`high`) | Trigger | 1 (19 Nov) | 100.00 | 25 | 6,216 | 1.13 | 338 | 615 |
| GPT-6.2 Astra (`high`) | Trigger | 2 (20 Nov) | 100.00 | 25 | 6,313 | 1.15 | 339 | 594 |
| GPT-6.2 Astra (`high`) | Trigger | 3 (21 Nov) | 100.00 | 25 | 6,303 | 1.15 | 329 | 598 |
| Claude Fable 5.2 (`medium`) | No world model | 1 (19 Nov) | 100.00 | 25 | 8,357 | 1.52 | 118 | – |
| Claude Fable 5.2 (`medium`) | No world model | 2 (20 Nov) | 99.64 | 25 | 8,420 | 1.53 | 134 | – |
| Claude Fable 5.2 (`medium`) | No world model | 3 (21 Nov) | 97.03 | 24 | 8,125 | 1.50 | 175 | – |
| Claude Fable 5.2 (`medium`) | Single | 1 (19 Nov) | 100.00 | 25 | 7,804 | 1.42 | 116 | – |
| Claude Fable 5.2 (`medium`) | Single | 2 (20 Nov) | 99.98 | 25 | 8,003 | 1.46 | 127 | – |
| Claude Fable 5.2 (`medium`) | Single | 3 (21 Nov) | 96.25 | 24 | 8,469 | 1.57 | 194 | – |
| Claude Fable 5.2 (`medium`) | Orchestrator | 1 (19 Nov) | 99.33 | 25 | 8,158 | 1.48 | 123 | 0 |
| Claude Fable 5.2 (`medium`) | Orchestrator | 2 (20 Nov) | 98.89 | 25 | 8,470 | 1.54 | 127 | 0 |
| Claude Fable 5.2 (`medium`) | Orchestrator | 3 (21 Nov) | 97.83 | 24 | 8,114 | 1.44 | 153 | 1 |
| Claude Fable 5.2 (`medium`) | Trigger | 1 (19 Nov) | 100.00 | 25 | 6,923 | 1.26 | 461 | 768 |
| Claude Fable 5.2 (`medium`) | Trigger | 2 (20 Nov) | 100.00 | 25 | 7,170 | 1.30 | 461 | 755 |
| Claude Fable 5.2 (`medium`) | Trigger | 3 (21 Nov) | 99.53 | 25 | 7,058 | 1.28 | 459 | 755 |
| Claude Opus 5.5 (`high`) | No world model | 1 (19 Nov) | 100.00 | 25 | 7,209 | 1.31 | 160 | – |
| Claude Opus 5.5 (`high`) | No world model | 2 (20 Nov) | 99.40 | 25 | 7,494 | 1.36 | 164 | – |
| Claude Opus 5.5 (`high`) | No world model | 3 (21 Nov) | 100.00 | 25 | 7,214 | 1.31 | 168 | – |
| Claude Opus 5.5 (`high`) | Single | 1 (19 Nov) | 100.00 | 25 | 7,208 | 1.31 | 164 | – |
| Claude Opus 5.5 (`high`) | Single | 2 (20 Nov) | 100.00 | 25 | 7,365 | 1.34 | 159 | – |
| Claude Opus 5.5 (`high`) | Single | 3 (21 Nov) | 99.87 | 25 | 7,130 | 1.30 | 151 | – |
| Claude Opus 5.5 (`high`) | Orchestrator | 1 (19 Nov) | 100.00 | 25 | 7,123 | 1.30 | 157 | 0 |
| Claude Opus 5.5 (`high`) | Orchestrator | 2 (20 Nov) | 100.00 | 25 | 7,130 | 1.30 | 156 | 0 |
| Claude Opus 5.5 (`high`) | Orchestrator | 3 (21 Nov) | 100.00 | 25 | 7,277 | 1.32 | 165 | 0 |
| Claude Opus 5.5 (`high`) | Trigger | 1 (19 Nov) | 100.00 | 25 | 6,743 | 1.23 | 429 | 722 |
| Claude Opus 5.5 (`high`) | Trigger | 2 (20 Nov) | 100.00 | 25 | 6,741 | 1.23 | 458 | 781 |
| Claude Opus 5.5 (`high`) | Trigger | 3 (21 Nov) | 100.00 | 25 | 6,889 | 1.25 | 460 | 744 |

## Scorecards of the Updated Study

The scorecards were issued by the official ARC-AGI-3 API in competition mode by replaying the
recorded action traces. Each scorecard reproduces the locally recorded score, completed levels, and
action count of its run. Each scorecard carries the tag `tycho-v2`. All but the scorecard of the
first GPT-6.2 Sol `single` run also carry a condition label (`sol62`, `astra62`, `fable52` or
`opus55` with effort and policy, for example `sol62_max_trigger`), and the scorecards of the
second and third runs carry the run number (`run2`, `run3`).

| Model | Policy | Run | Scorecard | Score | Actions | Levels |
|---|---|---:|---|---:|---:|---:|
| GPT-6.2 Sol | No world model | 1 | [9833282e](https://arcprize.org/scorecards/9833282e-e2fb-4b09-8784-2f44da6ce34e) | 97.09 | 7,525 | 178/183 |
| GPT-6.2 Sol | No world model | 2 | [5c4c0d82](https://arcprize.org/scorecards/5c4c0d82-3a5f-47fa-a069-be69af034fbc) | 100.00 | 7,121 | 183/183 |
| GPT-6.2 Sol | No world model | 3 | [35c11b96](https://arcprize.org/scorecards/35c11b96-0a96-470f-9ea1-3568b55e2c80) | 100.00 | 6,495 | 183/183 |
| GPT-6.2 Sol | Single | 1 | [3363ff30](https://arcprize.org/scorecards/3363ff30-d956-4932-a6e5-ee01fe33b063) | 100.00 | 6,626 | 183/183 |
| GPT-6.2 Sol | Single | 2 | [84793f42](https://arcprize.org/scorecards/84793f42-6ab1-4339-a208-03709d199623) | 100.00 | 6,675 | 183/183 |
| GPT-6.2 Sol | Single | 3 | [3fd73d10](https://arcprize.org/scorecards/3fd73d10-608c-4754-9a17-11d8c384b60e) | 100.00 | 6,569 | 183/183 |
| GPT-6.2 Sol | Orchestrator | 1 | [eb555a6d](https://arcprize.org/scorecards/eb555a6d-6cc9-469c-a1ad-6f708e4a0b89) | 100.00 | 6,637 | 183/183 |
| GPT-6.2 Sol | Orchestrator | 2 | [d7b47d79](https://arcprize.org/scorecards/d7b47d79-8646-4f50-a1db-94ad43d7adde) | 100.00 | 6,574 | 183/183 |
| GPT-6.2 Sol | Orchestrator | 3 | [9baec68d](https://arcprize.org/scorecards/9baec68d-288c-41c6-ab05-c40df387940c) | 100.00 | 6,381 | 183/183 |
| GPT-6.2 Sol | Trigger | 1 | [8bf35af9](https://arcprize.org/scorecards/8bf35af9-e48d-4c62-9dd3-13ce400a9192) | 100.00 | 6,658 | 183/183 |
| GPT-6.2 Sol | Trigger | 2 | [6f0c19df](https://arcprize.org/scorecards/6f0c19df-da56-4585-94e8-903cd9cb0f77) | 100.00 | 6,618 | 183/183 |
| GPT-6.2 Sol | Trigger | 3 | [48934200](https://arcprize.org/scorecards/48934200-1b6c-49d0-a2e6-27b8762b15ce) | 100.00 | 6,272 | 183/183 |
| GPT-6.2 Astra | No world model | 1 | [66f8989c](https://arcprize.org/scorecards/66f8989c-ce07-4fb9-ac8e-65c15ef33de3) | 100.00 | 7,074 | 183/183 |
| GPT-6.2 Astra | No world model | 2 | [ecf65ec1](https://arcprize.org/scorecards/ecf65ec1-9ba4-4aee-a14e-26e07b8a5f5a) | 100.00 | 6,989 | 183/183 |
| GPT-6.2 Astra | No world model | 3 | [8f86b10a](https://arcprize.org/scorecards/8f86b10a-95b1-4cca-abc4-f899fc38c672) | 100.00 | 6,978 | 183/183 |
| GPT-6.2 Astra | Single | 1 | [939d5d89](https://arcprize.org/scorecards/939d5d89-41af-4d8a-bd43-6c4ae40e930f) | 100.00 | 6,509 | 183/183 |
| GPT-6.2 Astra | Single | 2 | [ebddc6aa](https://arcprize.org/scorecards/ebddc6aa-c136-48bd-b6e2-da8d63003855) | 100.00 | 6,828 | 183/183 |
| GPT-6.2 Astra | Single | 3 | [ff61672b](https://arcprize.org/scorecards/ff61672b-15b4-4f68-8902-15f0c884ff76) | 100.00 | 6,952 | 183/183 |
| GPT-6.2 Astra | Orchestrator | 1 | [11cc882f](https://arcprize.org/scorecards/11cc882f-ff81-4128-a719-a3ef0546a1fb) | 100.00 | 6,503 | 183/183 |
| GPT-6.2 Astra | Orchestrator | 2 | [d188198f](https://arcprize.org/scorecards/d188198f-eaa4-4e9d-8e3e-95fb4edb4be4) | 100.00 | 6,396 | 183/183 |
| GPT-6.2 Astra | Orchestrator | 3 | [1cca351b](https://arcprize.org/scorecards/1cca351b-e51f-48a7-9600-0c26f067faa0) | 100.00 | 6,449 | 183/183 |
| GPT-6.2 Astra | Trigger | 1 | [53a7ced2](https://arcprize.org/scorecards/53a7ced2-9546-4ff6-a5d4-780522790cb4) | 100.00 | 6,216 | 183/183 |
| GPT-6.2 Astra | Trigger | 2 | [5ff3c3f6](https://arcprize.org/scorecards/5ff3c3f6-25e6-4078-8531-791eae9bd840) | 100.00 | 6,313 | 183/183 |
| GPT-6.2 Astra | Trigger | 3 | [a6fc186d](https://arcprize.org/scorecards/a6fc186d-58ea-452c-8c37-b811f8c66d93) | 100.00 | 6,303 | 183/183 |
| Claude Fable 5.2 | No world model | 1 | [5699a542](https://arcprize.org/scorecards/5699a542-3c24-47ed-ab19-5d2113b9694c) | 100.00 | 8,357 | 183/183 |
| Claude Fable 5.2 | No world model | 2 | [2057091e](https://arcprize.org/scorecards/2057091e-be36-429d-994c-dee1923dc77c) | 99.64 | 8,420 | 183/183 |
| Claude Fable 5.2 | No world model | 3 | [84a92a1b](https://arcprize.org/scorecards/84a92a1b-1bcd-485d-987b-d7a163bb181d) | 97.03 | 8,125 | 178/183 |
| Claude Fable 5.2 | Single | 1 | [27d92313](https://arcprize.org/scorecards/27d92313-8fdb-4e57-9a38-93583bb7f5ba) | 100.00 | 7,804 | 183/183 |
| Claude Fable 5.2 | Single | 2 | [85b7832f](https://arcprize.org/scorecards/85b7832f-abdc-4f46-ae5c-f1c1a2650f28) | 99.98 | 8,003 | 183/183 |
| Claude Fable 5.2 | Single | 3 | [9d4862c7](https://arcprize.org/scorecards/9d4862c7-808b-4fe3-9a5b-ab03f1ebf23d) | 96.25 | 8,469 | 178/183 |
| Claude Fable 5.2 | Orchestrator | 1 | [257d9418](https://arcprize.org/scorecards/257d9418-9d2f-4e43-9da5-4a5673be14cb) | 99.33 | 8,158 | 183/183 |
| Claude Fable 5.2 | Orchestrator | 2 | [a9dfea86](https://arcprize.org/scorecards/a9dfea86-334f-4b8e-9a3e-c9f1c298e506) | 98.89 | 8,470 | 183/183 |
| Claude Fable 5.2 | Orchestrator | 3 | [592cb34e](https://arcprize.org/scorecards/592cb34e-e60b-4407-bfe8-9265f5c3c1e4) | 97.83 | 8,114 | 180/183 |
| Claude Fable 5.2 | Trigger | 1 | [82ae4f9a](https://arcprize.org/scorecards/82ae4f9a-03ae-4186-9263-d32b45393cad) | 100.00 | 6,923 | 183/183 |
| Claude Fable 5.2 | Trigger | 2 | [bf7c9e6a](https://arcprize.org/scorecards/bf7c9e6a-39a2-48f2-8c15-cb6b0611f9e2) | 100.00 | 7,170 | 183/183 |
| Claude Fable 5.2 | Trigger | 3 | [867af38c](https://arcprize.org/scorecards/867af38c-9a4b-4f70-90e8-fb3381df564f) | 99.53 | 7,058 | 183/183 |
| Claude Opus 5.5 | No world model | 1 | [40d7b6b9](https://arcprize.org/scorecards/40d7b6b9-3637-4a7f-b447-3e0b369914bd) | 100.00 | 7,209 | 183/183 |
| Claude Opus 5.5 | No world model | 2 | [e6eb038a](https://arcprize.org/scorecards/e6eb038a-f260-429f-9001-204f2b04dbbf) | 99.40 | 7,494 | 183/183 |
| Claude Opus 5.5 | No world model | 3 | [6dfd9b5a](https://arcprize.org/scorecards/6dfd9b5a-33ad-45bf-ae8e-23c33bd9e456) | 100.00 | 7,214 | 183/183 |
| Claude Opus 5.5 | Single | 1 | [df671ab6](https://arcprize.org/scorecards/df671ab6-dd8d-4bde-8140-b6221002f421) | 100.00 | 7,208 | 183/183 |
| Claude Opus 5.5 | Single | 2 | [28edb648](https://arcprize.org/scorecards/28edb648-2e8e-406e-8aad-1914c3c479d9) | 100.00 | 7,365 | 183/183 |
| Claude Opus 5.5 | Single | 3 | [cca6e734](https://arcprize.org/scorecards/cca6e734-a621-4d5e-b0ad-1a25041b7294) | 99.87 | 7,130 | 183/183 |
| Claude Opus 5.5 | Orchestrator | 1 | [fa9177f2](https://arcprize.org/scorecards/fa9177f2-e197-4d80-869e-abee81c6c59d) | 100.00 | 7,123 | 183/183 |
| Claude Opus 5.5 | Orchestrator | 2 | [d5bf49d3](https://arcprize.org/scorecards/d5bf49d3-a066-4818-8d7a-33dacc2bd9be) | 100.00 | 7,130 | 183/183 |
| Claude Opus 5.5 | Orchestrator | 3 | [3c922b68](https://arcprize.org/scorecards/3c922b68-0023-4df8-80ac-242c67f7b3af) | 100.00 | 7,277 | 183/183 |
| Claude Opus 5.5 | Trigger | 1 | [bd4e458f](https://arcprize.org/scorecards/bd4e458f-640e-4e3b-8523-19df055e00c9) | 100.00 | 6,743 | 183/183 |
| Claude Opus 5.5 | Trigger | 2 | [7f099b60](https://arcprize.org/scorecards/7f099b60-45c8-4b96-88f7-e0f25daf08de) | 100.00 | 6,741 | 183/183 |
| Claude Opus 5.5 | Trigger | 3 | [ae7827a0](https://arcprize.org/scorecards/ae7827a0-30b7-46a6-8b73-bdd38d1354a9) | 100.00 | 6,889 | 183/183 |

The ARC-AGI-3 Human Leaderboard page of ARC Prize lists, per account, the sum of the fewest
actions per game; over these 48 scorecards that sum is 5,922. No single run used that few actions.

## License

Apache License 2.0. ARC-AGI-3 environments and engine packages retain their own licenses and terms.
