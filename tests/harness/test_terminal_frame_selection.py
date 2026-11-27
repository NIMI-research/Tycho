"""Terminal-frame selection at ARC-AGI level boundaries.

The derivation of the stack shape these cases encode lives in tycho.harness.frame_stack.
In short: perform_action appends renders in strict
order, so a level ADVANCE ends [..., terminal, next_level_init] (terminal at [-2]) while a
final-level WIN or a GAME_OVER ends ON the terminal (terminal at [-1]).
"""

from __future__ import annotations

from tycho.harness.harness import _grid_to_list, _grid_to_terminal


def _check_level_completion_frame_list() -> dict[str, bool]:
    animation = [[3, 3], [3, 3]]
    terminal = [[1, 1], [2, 2]]
    next_playable = [[4, 4], [5, 5]]
    frames = [animation, terminal, next_playable]
    return {
        # Level advance: the goal-reached board is the LAST old-level frame, not frames[0].
        "terminal_uses_second_to_last_frame":
            _grid_to_terminal(frames, level_advanced=True) == terminal,
        "terminal_is_not_the_first_frame":
            _grid_to_terminal(frames, level_advanced=True) != animation,
        "playable_uses_last_frame": _grid_to_list(frames) == next_playable,
    }


def _check_terminating_frame_list() -> dict[str, bool]:
    """WIN and GAME_OVER append nothing after the terminal, so it is the last frame."""
    animation = [[3, 3], [3, 3]]
    terminal = [[1, 1], [2, 2]]
    frames = [animation, terminal]
    return {
        "terminal_uses_last_frame":
            _grid_to_terminal(frames, level_advanced=False) == terminal,
        "terminal_is_not_the_first_frame":
            _grid_to_terminal(frames, level_advanced=False) != animation,
        "single_frame_stack_is_its_own_terminal":
            _grid_to_terminal([terminal], level_advanced=False) == terminal,
        # A degenerate 1-frame stack must not index off the front of the list.
        "advance_on_single_frame_stack_does_not_underflow":
            _grid_to_terminal([terminal], level_advanced=True) == terminal,
    }


def _check_empty_frame_list() -> dict[str, bool]:
    return {
        "empty_terminal_is_none": _grid_to_terminal([], level_advanced=True) is None,
        "empty_list_is_none": _grid_to_list([]) is None,
        "none_terminal_is_none": _grid_to_terminal(None, level_advanced=True) is None,
        "none_list_is_none": _grid_to_list(None) is None,
    }


def _check_groups():
    return (
        ("level_completion_frame_list", _check_level_completion_frame_list()),
        ("terminating_frame_list", _check_terminating_frame_list()),
        ("empty_frame_list", _check_empty_frame_list()),
    )


def test_terminal_frame_selection() -> None:
    """pytest entry point. Without this the module was collected but never executed."""
    failed = [
        f"{group}.{name}"
        for group, checks in _check_groups()
        for name, passed in checks.items()
        if not passed
    ]
    assert not failed, "terminal-frame selection failures: " + ", ".join(failed)


def main() -> int:
    ok = True
    for group, checks in _check_groups():
        print(f"=== {group} ===")
        for name, passed in checks.items():
            print(f"  {name}: {passed}")
            ok = ok and passed
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
