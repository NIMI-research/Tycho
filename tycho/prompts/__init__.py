"""LLM prompts for Tycho — Jinja2 templates, one <agent>.<role>.j2 per prompt surface.

Each agent's prompt is a pair of templates: <agent>.system.j2 (the system prompt) and
<agent>.user.j2 (the user message). The actor's per-turn message is actor.user.j2; the builder's
kickoff is builder.user.j2. At a level boundary, the same actor receives scribe.user.j2; it does
not switch to a separate model. All prompt conditionals (perception fidelity, the
world-model-paragraph variant, and per-turn grid/diff/no-op toggles) are VISIBLE {% if %}/{% include
%} in the templates. Actor meta-reflection is an explicit terminal harness callback rather than a
standing system instruction. Shared fragments live in partials/.

Render via tycho.prompts.render.render_prompt(name, **ctx). Code TEMPLATES (the Python seeded into the
workspace: world_model.py / verify.py / plan.py / the wm-feedback probe) are NOT prompts and live in
tycho/workspace/templates/*.py.tmpl.
"""
