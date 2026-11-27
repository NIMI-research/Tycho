"""Semantic contracts for actor prompts.

Golden snapshots catch byte drift. These checks protect the instructions most likely to affect
RHAE when the prompt is rewritten: action economics, world-model ownership, terminal evidence,
planner workflow, variants, and click-action pruning.
"""

from __future__ import annotations

from tycho.agent import agent as A
from tycho.prompts.render import render_prompt


def _render(mode: str, **switches) -> str:
    return render_prompt(
        "actor.system",
        colormap=A._COLORMAP,
        wm_variant=mode,
        show_grid=False,
        show_diff=True,
        vision=True,
        lossless_cells=False,
        meta_reflect=False,
        **switches,
    )


def _check_common() -> dict[str, bool]:
    texts = {mode: _render(mode) for mode in ("single", "orch", "trigger", "none")}
    return {
        "all_modes_state_action_economics": all(
            "Use `commit_actions` for every environment decision" in text
            and "Workspace and cognitive tool calls spend no environment action" in text
            # The scorer charges a level's actions in proportion to its level index and never
            # charges exploration on a level that is not completed, so run time is the scarce
            # resource. The contract must say that rather than implying actions are the budget.
            and "run time, and run time — not the action count — is what limits" in text
            and "a level's actions are charged in proportion to that level's number" in text
            and "Each executed commit item, including RESET, spends one scored environment action" in text
            and "one compact sequence result only when the sequence finishes or stops" in text
            for text in texts.values()
        ),
        "all_modes_separate_reset_control_from_game_actions": all(
            "RESET is always available to restart the current level/attempt" in text
            and "it is an API recovery control, not a learned game mechanic" in text
            and "Game-specific actions may include ACTION1-ACTION4" in text
            and "The current turn header lists the valid controls: RESET plus the frame-declared game actions" in text
            and "prefer RESET over deliberately wasting actions" in text
            for text in texts.values()
        ),
        "all_modes_require_agent_selected_sequence_guard": all(
            "Choose the guard deliberately" in text
            and "`sparse` stops" in text
            and "`none` runs open-loop" in text
            and "RESET must be committed alone" in text
            for text in texts.values()
        ),
        "world_model_modes_offer_model_guard_only_when_available": (
            all("`world_model` stops" in texts[mode] for mode in ("single", "orch", "trigger"))
            and "`world_model` stops" not in texts["none"]
        ),
        "all_modes_include_direction_action_prior": all(
            "ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right" in text
            for text in texts.values()
        ),
        "all_modes_keep_action7_soft_undo_prior": all(
            "ACTION7, which is commonly intended as undo but may still be game-specific" in text
            and "ACTION7≈undo" not in text
            for text in texts.values()
        ),
        "all_modes_have_exact_grid_tooling": all(
            "run_python" in text and "wmlib.current_grid()" in text and "wmlib.frames()" in text
            for text in texts.values()
        ),
        "all_modes_offer_deterministic_diff_summary": all(
            "diff='on' inlines exact cell changes" in text
            and "'summary' only their deterministic count and bounding box" in text
            for text in texts.values()
        ),
        "all_modes_document_wmlib_schema_and_txt_format": all(
            "wmlib.frames() and wmlib.transitions() return current-attempt observations" in text
            and "wmlib.attempts() lists prior attempts" in text
            and "wmlib.death_events() returns a list of API GAME_OVER events" in text
            and "wmlib.terminal_events() returns a dict {level: solved-terminal event}" in text
            and "wmlib.animation_index(level=..., turn=..., last=N)" in text
            and "Do not use np.loadtxt on turn_*.txt" in text
            and "Use wmlib.frames() for parsed prior grids" in text
            and "labeled grid text with row/column guides" in text
            and "space-separated cell colors" not in text
            for text in texts.values()
        ),
        "builder_modes_use_actor_beliefs": (
            "notes/actor_beliefs.md" in texts["orch"]
            and "notes/actor_beliefs.md" in texts["trigger"]
        ),
        "builder_modes_do_not_claim_actor_owns_world_model": (
            "you own `world_model.py`" not in texts["orch"]
            and "you own `world_model.py`" not in texts["trigger"]
        ),
        "builder_modes_qualify_planner_by_grounded_model": (
            "Planner advice only searches goals/subgoals grounded in the current model" in texts["orch"]
            and "no-plan is not proof that the level is impossible" in texts["orch"]
            and "Planner no-plan means not reachable in the current grounded model, not impossible" in texts["trigger"]
        ),
        "no_world_model_keeps_frame_tooling_but_not_wm_loop": (
            "Solve the game by direct reasoning from observations" in texts["none"]
            and "wmlib.current_grid()" in texts["none"]
            and "persistent simulator or planner" in texts["none"]
            and "world_model.py" not in texts["none"]
            and "verify.py" not in texts["none"]
            and "plan.py" not in texts["none"]
            and "No-world-model" not in texts["none"]
            and "executable world-model loop" not in texts["none"]
            and "Single-mode world modeling" not in texts["none"]
            and "invoke_builder" not in texts["none"]
        ),
    }


def _check_single() -> dict[str, bool]:
    text = _render("single")
    report_only = _render("single", auto_plan_record=False)
    return {
        "single_owns_model_and_notes": (
            "You own `world_model.py` and `notes/world_model.md`" in text
            and "Single-mode" not in text
        ),
        "single_no_actor_beliefs_channel": "notes/actor_beliefs.md" not in text,
        "single_states_what_a_verified_model_provides": (
            "Building the model is optional" in text
            and "search for a complete solution offline with `python plan.py`" in text
            and "under a `world_model` guard" in text
            and "where your conversation is cleared and the file is not" in text
            and "act or probe to distinguish competing hypotheses" in text
            and "decision aid" not in text
        ),
        "single_waits_for_model_feedback_before_acting": (
            "After each successful `world_model.py` edit, the harness verifies the model" in text
            and "dynamics and outcome separately" in text
            and "Wait for that feedback before acting" in text
        ),
        "single_states_the_automatic_planner_search": (
            "the same feedback includes a bounded planner search from the current state" in text
            # The automatic search validates and records the plan it finds; plan.py is for a
            # different search or a custom planner.
            and ("That search is the generic one and does not use a custom `planner.py`. A plan it "
                 "finds is replayed through `world_model.py` and, when the replay reaches "
                 "`level_complete`, recorded in `notes/validated_plan.json`, which the "
                 "plan-tracking hints in later turns follow; the feedback says whether a plan was "
                 "recorded. Run `python plan.py` yourself only for a different search (`bfs`, "
                 "`subgoals`) or a custom `planner.py`. Wait for that feedback before acting.") in text
            and "does not validate or record a plan" not in text
        ),
        "single_states_a_report_only_search_when_recording_is_off": (
            # TYCHO_AUTO_PLAN_RECORD=0: the search prints a result but records nothing.
            "That search only reports its result: it does not validate or record a plan." in report_only
            and ("Run `python plan.py` yourself to validate a plan and record it in "
                 "`notes/validated_plan.json`, which the plan-tracking hints in later turns follow, "
                 "or for a different search (`bfs`, `subgoals`, or a custom `planner.py`)") in report_only
            and "only for a different search" not in report_only
        ),
        "single_blocks_same_batch_planner_action": (
            "Do not combine a planner call and `commit_actions` in the same tool batch" in text
            and "the planner result should be visible before you decide" in text
        ),
        "single_terminal_evidence_explicit": (
            "pre-win decision frame" in text
            and "winning action" in text
            and "terminal.txt" in text
            and "terminal.json" in text
        ),
        "single_has_one_render_with_cell_abstention_only": (
            "`render()` is the single predicted grid" in text
            and "leave the unresolved cells `-1`" in text
            and "alternative grids" in text
            and "observation_variants" not in text
        ),
        "single_states_the_partial_render_contract": (
            "`render()` may claim only the cells the `State` determines and return `-1` elsewhere" in text
            and "Unclaimed cells are not checked by the verifier or the `world_model` guard" in text
            and "claimed cells must be exact, and a render that claims no cell fails both" in text
            and "sparingly" not in text
            and "coverage high" not in text
        ),
        "action_cost_sentence_is_balanced_by_free_computation": (
            "actions spent understanding an early level cost very little" in text
            and "Computation in `run_python` and planner searches spend no environment actions." in text
            and "Computation in `run_python` spends no environment actions." in _render("none")
        ),
        "single_cli_planner_instruction": (
            "`python plan.py astar`" in text
            and "`python plan.py bfs`" in text
            and "`python plan.py subgoals`" in text
        ),
        "single_planner_requires_grounded_goal_or_subgoal": (
            "Planning only searches for goals/subgoals that are grounded" in text
            and "if the target, route, or off-screen terrain is still unseen or unencoded" in text
            and "no-plan means" in text
            and "not reachable in this model" in text
            and "the level is impossible" in text
        ),
        "single_focused_click_actions": (
            "`actions(state)` defines the planner's candidate actions" in text
            and "Do not return all 4096 cells" in text
        ),
        "single_noop_death_reset_evidence": (
            "Treat no-ops and fatal/reset outcomes as evidence" in text
        ),
    }


def _check_scribe() -> dict[str, bool]:
    text = render_prompt(
        "scribe.user",
        level=0,
        actor_writes_wm=False,
        wm_variant="none",
        max_rounds=3,
    )
    return {
        # The consolidation loop allows a fixed number of replies; the prompt states it and asks
        # for the required note before any other update.
        "scribe_states_the_reply_limit_and_asks_for_the_note_first": (
            "This step gives you at most 3 replies and ends earlier when a reply contains no tool call" in text
            and "the calls in your last reply are still executed, but you will not see their results" in text
            and "First, in your first reply, write a concise carry-forward summary to notes/level_0_insights.md" in text
            and text.index("notes/level_0_insights.md") < text.index("terminal evidence")
            and text.index("This note is required") < text.index("After that, with the replies that remain")
        ),
        "no_world_model_scribe_not_builder_owned": (
            "world_model.py is builder-owned" not in text
            and "world_model.py" not in text
            and "verify.py" not in text
            and "plan.py" not in text
            and "world-model loop" not in text
            and "future direct reasoning" in text
        ),
    }


def _check_builder_kickoff() -> dict[str, bool]:
    from tycho.agent.builder import REPORT_FILE

    text = render_prompt(
        "builder.user",
        level=2,
        hint="[auto-trigger] test",
        available_actions=["ACTION1", "ACTION6"],
        report_file=REPORT_FILE,
    )
    return {
        "builder_kickoff_includes_current_legal_actions": (
            "Current legal actions for the actor are: ACTION1, ACTION6" in text
        ),
    }


def _builder_system(**switches) -> str:
    return render_prompt(
        "builder.system",
        colormap=A._COLORMAP,
        report_file="notes/builder_report.md",
        meta_reflect=False,
        **switches,
    )


def _check_builder_system() -> dict[str, bool]:
    from tycho.agent.builder import _BUILDER_SYS, builder_system_prompt

    text = _builder_system()
    report_only = _builder_system(auto_plan_record=False)
    return {
        "builder_report_allows_no_action_when_planning_not_grounded": (
            "use none when the objective/route/off-screen state is not grounded enough to plan" in text
        ),
        "builder_knows_the_automatic_search_records_its_plan": (
            ("the same feedback includes a bounded planner search from the current state. That "
             "search is the generic one and does not use a custom `planner.py`. A plan it finds is "
             "replayed through `world_model.py` and, when the replay reaches `level_complete`, "
             "recorded in `notes/validated_plan.json`, which the actor's plan-tracking hints "
             "follow; the feedback says whether a plan was recorded. Run `python plan.py` yourself "
             "only for a different search (`bfs`, `subgoals`) or a custom `planner.py`. Iterate:") in text
            and "does not validate or record a plan" not in text
        ),
        "builder_knows_a_report_only_search_when_recording_is_off": (
            "That search only reports its result: it does not validate or record a plan." in report_only
            and ("Run `python plan.py` yourself to validate a plan and record it in "
                 "`notes/validated_plan.json`, which the actor's plan-tracking hints follow, or for "
                 "a different search (`bfs`, `subgoals`, or a custom `planner.py`). Iterate:") in report_only
            and "only for a different search" not in report_only
        ),
        "builder_prompt_follows_the_run_setting": (
            builder_system_prompt(auto_plan_record=False) != _BUILDER_SYS
            and "does not validate or record a plan" in builder_system_prompt(auto_plan_record=False)
            and builder_system_prompt() == _BUILDER_SYS
        ),
        **_check_builder_render_contract(),
    }


# The render contract the actor-owner is given (wm_single.j2), sentence by sentence. The builder
# gets the same contract; only the guard is named from its side ("the actor's").
_RENDER_CONTRACT = (
    "`render()` may claim only the cells the `State` determines and return `-1` elsewhere, for "
    "example unseen terrain in a scrolling viewport.",
    "Unclaimed cells are not checked by the verifier or {guard}; claimed cells must be exact, "
    "and a render that claims no cell fails both.",
    "When a visible display rule is uncertain, either infer one canonical rule from evidence or "
    "leave the unresolved cells `-1`; do not encode multiple alternative grids.",
)


def _check_builder_render_contract() -> dict[str, bool]:
    from tycho.agent.builder import builder_system_prompt
    from tycho.agent.wm_signal import min_coverage

    actor = _render("single")
    pulled = builder_system_prompt()
    fired = builder_system_prompt(harness_fires_builder=True)
    coverage_rule = (
        " In this run the harness checks the model after every executed action and asks you for "
        "another repair while `render()` claims less than 75% of the cells over the graded "
        "transitions or of an observed winning frame (prediction_coverage below 0.75), even when "
        "every claimed cell matches."
    )
    return {
        "builder_has_the_actor_render_contract": all(
            sentence.format(guard="the `world_model` guard") in actor
            and sentence.format(guard="the actor's `world_model` guard") in text
            for sentence in _RENDER_CONTRACT for text in (pulled, fired)
        ),
        "builder_may_leave_cells_unclaimed": all(
            "do not mark known HUD/state cells unknown" not in text
            and "only for cells genuinely not determined" not in text
            and "use `-1` only on genuinely unresolved cells" not in text
            and "even when the rounding rule is non-obvious" not in text
            and "with high coverage" not in text
            and "project it back to the exact 64x64 grid" not in text
            and ("hold its value in a field when it affects dynamics, planning, or terminal "
                 "status, and paint it once you can state its pixel rule") in text
            and ("paint it in render() once you can derive its pixel rule from the frames, and "
                 "leave those cells `-1` until then") in text
            and "`-1` unknown cells are not graded" in text
            for text in (pulled, fired)
        ),
        "builder_coverage_rule_is_stated_only_where_it_exists": (
            min_coverage() == 0.75
            and coverage_rule in fired
            and "prediction_coverage below" not in pulled
            and fired.replace(coverage_rule, "") == pulled
        ),
    }


def _actor_user_for_variant(wm_variant: str) -> str:
    return render_prompt(
        "actor.user",
        header="=== Level 1, turn 0 (state=NOT_FINISHED; available actions=['ACTION1']) ===",
        level=1,
        turn_in_level=0,
        frame_boundary="level_start",
        ld="level_1",
        grid_text="0 0\n0 0",
        wm_variant=wm_variant,
        show_grid=False,
        show_diff=False,
        vision=False,
        diff="",
        no_op=False,
        last_action="ACTION1",
        completed_sequence_length=0,
        plan_hint=None,
        turn3="000",
    )


def _actor_user_no_visible_change() -> str:
    return render_prompt(
        "actor.user",
        header="=== Level 1, turn 3 (state=NOT_FINISHED; available actions=['RESET', 'ACTION1']) ===",
        level=1,
        turn_in_level=3,
        frame_boundary=None,
        ld="level_1",
        grid_text="0 0\n0 0",
        wm_variant="single",
        show_grid=False,
        show_diff=True,
        vision=True,
        diff="no cells changed",
        no_op=True,
        last_action="ACTION1",
        completed_sequence_length=0,
        plan_hint=None,
        turn3="003",
    )


def _actor_user_with_plan_hint() -> str:
    return render_prompt(
        "actor.user",
        header="=== Level 1, turn 3 (state=NOT_FINISHED; available actions=['ACTION1']) ===",
        level=1,
        turn_in_level=3,
        frame_boundary=None,
        ld="level_1",
        grid_text="0 0\n0 0",
        wm_variant="single",
        show_grid=False,
        show_diff=False,
        vision=False,
        diff="",
        no_op=False,
        last_action="ACTION1",
        completed_sequence_length=0,
        plan_hint=(
            "Validated plan continuation: observed trajectory matches 2/5 action(s); "
            "next action is ACTION1. Stop and re-plan on any later divergence."
        ),
        turn3="003",
    )


def _check_actor_user_level_start() -> dict[str, bool]:
    none_text = _actor_user_for_variant("none")
    single_text = _actor_user_for_variant("single")
    no_visible_change_text = _actor_user_no_visible_change()
    return {
        "no_world_model_level_start_omits_world_model_terms": (
            "notes/level_0_insights.md exists" in none_text
            and "world model" not in none_text
            and "world_model.py" not in none_text
            and "init_state()" not in none_text
        ),
        "world_model_level_start_mentions_reliable_model_and_init": (
            "notes/level_0_insights.md exists" in single_text
            and "reliable world model" in single_text
            # the real signature, so the check can be run as written
            and "whether init_state(grid0, level) still holds for it" in single_text
            and "init_state()" not in single_text
        ),
        "attempt_restart_names_current_level_without_claiming_game_start": (
            "fresh playable frame for the restarted attempt of level 7" in render_prompt(
                "actor.user",
                header="=== Level 7, turn 0 ===",
                level=7,
                turn_in_level=0,
                frame_boundary="attempt_restart",
                ld="level_7",
                grid_text="0 0\n0 0",
                wm_variant="single",
                        show_grid=False,
                show_diff=False,
                vision=False,
                diff="",
                no_op=False,
                last_action=None,
                completed_sequence_length=0,
                plan_hint=None,
                turn3="000",
            )
        ),
        "no_visible_change_is_factual_not_semantic_noop": (
            "produced no visible cell changes" in no_visible_change_text
            and "This does not prove the action had no effect" in no_visible_change_text
            and "It may be a no-op" not in no_visible_change_text
        ),
        "validated_plan_hint_is_surfaced": (
            "observed trajectory matches 2/5 action(s); next action is ACTION1"
            in _actor_user_with_plan_hint()
        ),
    }


# sha256 over the 128 actor system prompts (every combination of the prompt options below) as
# they were before the three behaviour switches existed (JSON object, sorted keys, UTF-8).
_EARLIER_ACTOR_PROMPTS_SHA256 = "417c40848c3840e17ca1f22b08b1717e8612eb00b405133ea604c4ce988144a8"


def test_earlier_behaviour_switches_reproduce_the_earlier_actor_prompts() -> None:
    """With TYCHO_TRIGGER_INTERRUPT_UNGUARDED=1, TYCHO_AUTO_PLAN_RECORD=0 and
    TYCHO_COMMIT_PLAN_REFERENCE=0 the actor is told exactly what it was told before them.

    The digest pins that. A deliberate prompt edit that is meant to apply under those settings
    too changes it; update the digest in that case.
    """
    import hashlib
    import json

    rendered = {}
    for variant in ("single", "orch", "trigger", "none"):
        for loss in (False, True):
            for grid in (False, True):
                for meta in (False, True):
                    for vis in (False, True):
                        for diff in (False, True):
                            key = (f"actor_sys|{variant}|loss={loss}|grid={grid}|meta={meta}"
                                   f"|vis={vis}|diff={diff}")
                            rendered[key] = render_prompt(
                                "actor.system", colormap=A._COLORMAP, wm_variant=variant,
                                show_grid=grid, show_diff=diff, vision=vis,
                                lossless_cells=loss, meta_reflect=meta,
                                trigger_interrupt_unguarded=True, auto_plan_record=False,
                                commit_plan_reference=False)
    blob = json.dumps(rendered, sort_keys=True, ensure_ascii=False).encode()
    assert len(rendered) == 128
    assert hashlib.sha256(blob).hexdigest() == _EARLIER_ACTOR_PROMPTS_SHA256


def test_actor_prompt_contracts() -> None:
    groups = {
        "common": _check_common(),
        "single": _check_single(),
        "scribe": _check_scribe(),
        "builder_kickoff": _check_builder_kickoff(),
        "builder_system": _check_builder_system(),
        "actor_user": _check_actor_user_level_start(),
    }
    failed = [f"{group}.{name}" for group, checks in groups.items()
              for name, passed in checks.items() if not passed]
    assert not failed


def main() -> int:
    ok = True
    for group, checks in (
        ("common", _check_common()),
        ("single", _check_single()),
        ("scribe", _check_scribe()),
        ("builder_kickoff", _check_builder_kickoff()),
        ("builder_system", _check_builder_system()),
        ("actor_user", _check_actor_user_level_start()),
    ):
        print(f"=== {group} ===")
        for name, passed in checks.items():
            print(f"  {name}: {passed}")
            ok = ok and passed
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
