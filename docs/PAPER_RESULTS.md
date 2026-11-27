# Paper Result Artifacts

The repository carries compact evidence for two sets of experiments: the updated study of November
2026, run with version 0.2.0, and the experiments of the first version of the paper (July 2026),
run with version 0.1.0.

## Updated Study (November 2026)

Four policies, four models, 25 public games, three runs per condition (48 runs, 1,200 games). The
README lists the means, every run, and all 48 scorecards.

`artifacts/v2_study_summary.json` holds the same data in machine-readable form:

- `study`: the design, the per-game and per-level limits, the list prices used, and the definitions
  of the reported quantities.
- `conditions`: one entry per model and policy with the mean, minimum, and maximum over its three
  runs.
- `runs`: one entry per run with the model's public name and API identifier, reasoning effort,
  policy, run number, start date, configuration file, RHAE, games won, completed levels, actions,
  actions relative to the best known route, cost, builder calls, and the scorecard
  (identifier, URL, score, actions, completed levels).

`artifacts/v2_per_game_actions.csv` has one row per game: the official human baseline, the best
known route, the fewest actions any of the 48 runs used, and, for each condition, the mean action
count over the runs that won the game.

Definitions:

- **Actions** are all actions sent to the environment, as on the scorecard, including those of
  a level that was not completed.
- **Best known route.** The route of a public competition-mode scorecard of 19 November 2026
  (<https://arcprize.org/scorecards/46dc8e53-0718-4182-84a9-88ffe31e282e>), with 5,499 actions over
  the 25 games. Replayed in the offline engine, its recorded actions win all 25 games and 183 levels
  in 5,499 actions. It is an upper bound on the optimum. `actions_vs_best_known_route` divides the
  actions of the games a run won by the route length of those games.
- **Cost** is inference cost at the list prices of the model providers as of November 2026,
  computed from recorded token and cache traffic. Per million fresh-input, output, cache-read, and
  cache-write tokens the accounting uses USD 2 / 10 / 0.10 / 2.50 for GPT-6.2 Sol, 8 / 40 / 0.40 / 10
  for GPT-6.2 Astra, 8 / 40 / 0.20 / 10 for Claude Fable 5.2, and 4 / 20 / 0.20 / 5 for Claude
  Opus 5.5 (`tycho/serving/pricing.py`). `cost_usd` is the cost of the calls that produced the
  retained trajectory. It excludes the one reflection call after the end of each game
  (`reflection_cost_usd`) and calls that were repeated after an interruption.
- **Scorecards.** Every run was exported as an action trace, checked offline, and replayed through
  the official ARC-AGI-3 API in competition mode. Each scorecard reproduces the recorded score,
  completed levels, and action count of its run.

Four of the 1,200 games were not won: `lf52` for GPT-6.2 Sol without a world model in run 1
(per-level action limit, 5 of 10 levels); `lf52` for Claude Fable 5.2 without a world model and
under `single` in run 3 (per-level cost limit, 5 of 10 levels each); and `wa30` for Claude Fable 5.2
under `orchestrator` in run 3 (per-level action limit, 6 of 9 levels). No game ended at the
model-call limit or the per-game cost limit.

## First Version (July 2026)

`artifacts/evaluation_integrity.json` binds each reported policy to its canonical public-25 trace,
SHA-256 digest, official scorecard ID, and RHAE. `artifacts/appendix_metrics.json` contains the
per-game and aggregate metrics used by the first version of the paper. `artifacts/figure_data.json`
is the compact source for its evaluation plots. Human-comparison tables use the released ARC-AGI-3
first-run human replays. `artifacts/scorecards/` holds compact manifests of the six official
scorecards:

- Opus 4.8 no model: https://arcprize.org/scorecards/30bdf730-7aaf-49db-aae4-937df15bc5da
- Opus 4.8 single: https://arcprize.org/scorecards/3732640f-0e6c-44d4-8e2c-bae7c6476fad
- Opus 4.8 orchestrator: https://arcprize.org/scorecards/5477a5f0-efe9-43ae-83c1-cda8426c318c
- Opus 4.8 trigger: https://arcprize.org/scorecards/f31be13c-411d-4c32-a6c3-99c0a9c1bdbc
- GPT-5.6 Sol orchestrator: https://arcprize.org/scorecards/18d94e34-fee4-4fa9-9433-b6ab76c55554
- Opus 5 orchestrator: https://arcprize.org/scorecards/08b98aa0-5df0-42c0-b501-856f553a21e9

Two corrections apply to the first version; neither changes a score, a completed level, or an
action count. The artifacts in this release carry the corrected values.

**Inference cost.** The first version computed cost as the sum over the model calls logged with
each trajectory step. When a game resumed after an interruption, the steps replayed from the
checkpoint kept their actions but not their call logs, so calls that produced retained actions were
missing from the sum. The corrected figure is the cost of all calls that produced steps kept in the
final trajectory. In `figure_data.json` the `estimated_list_cost_usd*` fields, `model_calls`, and
the cost-ceiling curves in `budget_sensitivity` are on this basis (`cost_basis`), each curve value
as the range the retained records allow; `logged_token_usage` keeps the token sums of the call
logs, and the two fields derived from them (cost without caching, cache savings) are no longer
included. `appendix_metrics.json` gives the corrected count as `model_calls` and the logged count
as `logged_model_calls`.

| Policy / model | Cost first (USD) | Cost corrected (USD) | Model calls first | Model calls corrected |
|---|---:|---:|---:|---:|
| No world model / Claude Opus 4.8 | 5.66k | 6.11k | 22.9k | 24.5k |
| Single / Claude Opus 4.8 | 7.27k | 7.66k | 25.6k | 26.7k |
| Orchestrator / Claude Opus 4.8 | 5.78k | 6.51k (estimate, bounds 6.24k–6.63k) | 24.1k | 26.9k |
| Trigger / Claude Opus 4.8 | 8.03k | 9.02k (estimate, bounds 8.62k–9.31k) | 44.4k | 50.3k |
| Orchestrator / GPT-5.6 Sol | 4.47k | 4.88k | 26.5k | 29.1k |
| Orchestrator / Claude Opus 5 | 2.99k | 2.99k | 15.1k | 18.7k |

All first-version runs keep the list prices of the model providers in force when they ran (July
2026; `inference_budget.price_schedule` names the table, defined in `tycho/serving/pricing.py`).
The label `public-list-2026-06-18` of the four Opus 4.8 runs names the table those runs were
recorded with; its Opus 4.8 prices are those of the `opus-4-8` row.
The Opus 5 cost is unchanged because it was already taken from the run's cumulative meter; its call
count is corrected. For the two Opus 4.8 policies with a builder, builder spend on replayed steps
was not recorded and is estimated (`estimated_list_cost_usd_is_exact` false, with a lower and an
upper figure). The USD 750 per-game ceiling of the four Opus 4.8 runs was applied to the logged
sum; the published trajectories are kept as they are, so under the corrected accounting the cost
of some games exceeds USD 750.

**Terminal frame.** The environment returns a stack of frames per action. On a level-completing
action the stack ends with the goal-reached board followed by the first board of the next level.
Version 0.1.0 stored the first frame of the stack as the recorded terminal of the level, and
likewise the first frame instead of the final one after a fatal action. Official scores, level
counts, action counts, and costs do not read these frames. The affected frames were shown to the
agent at level boundaries and after fatal actions under every policy and were the reference of the
terminal-render check, so agent behaviour can depend on them; the corrections note in version 2 of
the paper gives the details. The count of games with a verified outcome reported in the first
version was computed against the stored terminals and is withdrawn; `appendix_metrics.json` no
longer contains it. The harness in this release selects the terminal by the engine's frame-stack
rule.
