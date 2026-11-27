"""Single source of truth for picking a grid out of ONE engine frame stack.

Every module that reads a grid back out of ``FrameData.frame`` must go through here. The rule is
not a convention Tycho picks -- it is whatever ``arcengine.base_game.ARCBaseGame.perform_action``
appends -- and open-coding it invites reading the terminal off the FRONT of the stack. Keep this
module dependency-free so any layer (harness, agent, workspace) can import it without a cycle.

``perform_action`` renders and appends in strict order, with no terminal slot and no reordering::

    while not self.is_action_complete():          # (not self._next_level) and self._action_complete
        if self._next_level: self._really_set_next_level()
        else:                self.step()
        frame_list.append(self.camera.render(...))

so the layout follows mechanically:

* **LEVEL ADVANCE** -- ``next_level()`` bumps ``_score`` and sets ``_next_level`` *inside*
  ``step()``, i.e. BEFORE that same iteration renders, so the goal-reached board is appended in
  place like any other frame. ``_next_level`` then buys exactly ONE more iteration, which takes
  ``_really_set_next_level()`` and appends the new level's first frame. The stack is
  ``[...decorative animation ticks..., goal_reached_terminal, new_level_init]`` and the terminal is
  ``frame[-2]``. A post-goal old-level decorative frame is structurally unreachable.
* **FINAL-LEVEL WIN and GAME_OVER** -- ``next_level()`` calls ``win()`` rather than arming the
  advance when ``is_last_level()``, and ``lose()`` only sets state. Neither arms the extra
  iteration, so nothing is appended after the terminal and it is ``frame[-1]``.

``frame[0]`` is the FIRST decorative animation tick. It is the terminal only when the stack happens
to be minimal (``len(frame) == 2`` on an advance). Many of the public games return longer advance
stacks, on which ``frame[0]`` is a decorative animation frame.

``level_advanced`` must key on whether a level was ENTERED, never on ``state`` alone. The canonical
predicate is ``state != GameState.WIN`` *given that a level completed*, because it mirrors the
engine's own branch: ``next_level()`` arms the advance iff ``not is_last_level()`` and otherwise
calls ``win()``. It therefore stays correct even when a game completes a level and dies in the same
action -- ``lose()`` does not disarm ``_next_level``, so ``state == GAME_OVER`` with the advance
still armed and the terminal still at ``-2``. Branching on ``state == GAME_OVER -> -1`` is wrong
there. (That combination is rare but reachable by construction, so mirror the engine.)

Indexing is end-relative throughout so animation length cannot make it drift.
"""

from __future__ import annotations

__all__ = ["level_was_entered", "terminal_index", "terminal_frame", "decision_frame"]


def terminal_index(frame_count: int, *, level_advanced: bool) -> int:
    """End-relative index of the goal-reached / death terminal in a stack of ``frame_count`` renders.

    ``-2`` only when a new level was actually entered AND there is a frame to step back over; the
    length guard matters because a stack can be degenerate (41% of recorded WIN stacks are a single
    frame) and stepping off the front would silently return the wrong end of the list.
    """
    if level_advanced and frame_count >= 2:
        return -2
    return -1


def terminal_frame(frame, *, level_advanced: bool):
    """The terminal render itself, in the stack's own element type, or ``None`` if there is none.

    Returns ``None`` for an empty or missing stack: a post-terminal ``perform_action`` returns
    ``frame == []``, so callers must never assume a grid comes back.
    """
    if frame is None or not len(frame):
        return None
    return frame[terminal_index(len(frame), level_advanced=level_advanced)]


def decision_frame(frame):
    """The next PLAYABLE state the agent will act from: always the LAST render, unconditionally.

    This is not the terminal on a level advance -- there it is already the new level's first board.
    """
    if frame is None or not len(frame):
        return None
    return frame[-1]


def level_was_entered(state, *, level_completed: bool) -> bool:
    """The ONLY correct input to ``level_advanced``: did this action ENTER a new level?

    Accepts a ``GameState``, a ``"GameState.WIN"`` string, or a bare ``"WIN"``.

    Mirrors the engine's own branch rather than inspecting the outcome: ``next_level()`` arms the
    advance iff ``not is_last_level()`` and otherwise calls ``win()``. So *given that a level
    completed*, a new level was entered exactly when the reported state is not WIN.

    The tempting ``state not in {WIN, GAME_OVER}`` is WRONG. ``lose()`` only sets state; it never
    clears ``_next_level``. A game that completes a level and dies in the same ``step()`` still gets
    the extra ``_really_set_next_level()`` iteration and the new level's opening board appended, so
    its terminal is still ``frame[-2]`` despite ``state == GAME_OVER``. Excluding GAME_OVER there
    records that opening board as the fatal/goal grid.
    """
    if not level_completed:
        return False
    name = getattr(state, "name", None) or str(state)
    return name.rsplit(".", 1)[-1].upper() != "WIN"
