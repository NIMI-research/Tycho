#!/usr/bin/env python3
"""Credential-free validation of a Tycho checkout."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "PUBLIC_RELEASE_MANIFEST.json"
TEXT_SUFFIXES = {".cff", ".example", ".j2", ".json", ".md", ".py", ".tmpl", ".toml", ".txt", ".yaml", ".yml"}
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{24,}"),
    re.compile(r"/(?:Users|home)/[^/\s\"']+/"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+\\"),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_checks() -> list[str]:
    errors = []
    if not MANIFEST.is_file():
        return ["PUBLIC_RELEASE_MANIFEST.json is missing"]
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("schema") != "tycho.release_manifest":
        errors.append("unexpected release-manifest schema")
    allowed_top_level = {"schema", "schema_version", "generated_at", "files"}
    unexpected = set(manifest) - allowed_top_level
    if unexpected:
        errors.append(f"unexpected release-manifest fields: {sorted(unexpected)}")
    expected = manifest.get("files") or {}
    for rel, metadata in expected.items():
        path = ROOT / rel
        if not path.is_file():
            errors.append(f"manifest file is missing: {rel}")
        elif set(metadata) != {"sha256"}:
            errors.append(f"unexpected manifest metadata for {rel}: {sorted(metadata)}")
        elif _sha(path) != metadata.get("sha256"):
            errors.append(f"manifest hash mismatch: {rel}")
    try:
        tracked = set(
            subprocess.run(
                ["git", "-C", str(ROOT), "ls-files"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()
        )
    except (OSError, subprocess.CalledProcessError):
        tracked = set()
    if tracked:
        declared = set(expected) | {MANIFEST.name}
        for rel in sorted(tracked - declared):
            # A tracked file that is gone from the working tree is a deletion that has not been
            # committed yet, not a file outside the manifest.
            if (ROOT / rel).exists():
                errors.append(f"tracked file is absent from release manifest: {rel}")
    return errors


def _content_checks() -> list[str]:
    errors = []
    manifest = json.loads(MANIFEST.read_text())
    paths = [ROOT / rel for rel in manifest.get("files", {})] + [MANIFEST]
    for path in paths:
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                errors.append(f"possible credential or local path: {path.relative_to(ROOT)}")
    return errors


def _config_checks() -> list[str]:
    errors = []
    original = dict(os.environ)
    # Validate in a clean environment: no setting of the caller's shell applies.
    for name in original:
        if name.startswith(("TYCHO_", "LLM_", "ANTHROPIC_", "OPENAI_")):
            del os.environ[name]
    clean = dict(os.environ)
    try:
        from tycho.config.run_config import CONFIG_KEYS, apply_config_file, resolve_orchestration
        from tycho.config.settings import TychoSettings
        from tycho.serving import llm_client

        for path in sorted((ROOT / "configs" / "paper").glob("*.yaml")):
            os.environ.clear()
            os.environ.update(clean)
            for key in CONFIG_KEYS:
                os.environ.pop(key.env, None)
            apply_config_file(path)
            backend = os.environ.get("LLM_BACKEND")
            if backend == "anthropic":
                os.environ["ANTHROPIC_API_KEY"] = "offline-validation"
            elif backend == "openai_responses":
                os.environ["OPENAI_API_KEY"] = "offline-validation"
            try:
                llm = llm_client.LLMConfig.from_env()
                settings = TychoSettings.from_env()
                orchestration = resolve_orchestration(path) or {}
                if settings.mode != orchestration.get("mode"):
                    errors.append(f"mode mismatch in {path.relative_to(ROOT)}")
                if llm.model != os.environ.get("LLM_MODEL"):
                    errors.append(f"model mismatch in {path.relative_to(ROOT)}")
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - aggregate release errors
                errors.append(f"invalid config {path.relative_to(ROOT)}: {type(exc).__name__}: {exc}")
        smoke = ROOT / "configs" / "smoke" / "minimal.yaml"
        os.environ.clear()
        os.environ.update(clean)
        for key in CONFIG_KEYS:
            os.environ.pop(key.env, None)
        os.environ.update(
            LLM_BACKEND="anthropic",
            LLM_MODEL="offline-model",
            ANTHROPIC_API_KEY="offline-validation",
        )
        try:
            apply_config_file(smoke)
            settings = TychoSettings.from_env()
            if settings.mode != "no_world_model" or settings.max_calls != 2:
                errors.append("bounded smoke config lost its mode or two-call ceiling")
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - aggregate release errors
            errors.append(f"invalid config {smoke.relative_to(ROOT)}: {type(exc).__name__}: {exc}")
    finally:
        os.environ.clear()
        os.environ.update(original)
    return errors


def _artifact_checks() -> list[str]:
    errors = []
    scorecards = sorted((ROOT / "artifacts" / "scorecards").glob("*.json"))
    if not scorecards:
        errors.append("no scorecard artifacts found")
    scorecard_ids = set()
    for path in scorecards:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid scorecard {path.relative_to(ROOT)}: {exc}")
            continue
        card_id = data.get("scorecard_id")
        scorecard_ids.add(card_id)
        if data.get("schema") != "tycho.public_scorecard_evidence":
            errors.append(f"unexpected scorecard schema: {path.relative_to(ROOT)}")
        if data.get("operation_mode") != "competition":
            errors.append(f"scorecard is not competition-mode: {path.relative_to(ROOT)}")
        if len(data.get("completed_games") or []) != 25 or len(data.get("environments") or []) != 25:
            errors.append(f"scorecard does not cover 25 games: {path.relative_to(ROOT)}")
        if not card_id or not str(data.get("scorecard_url", "")).endswith(str(card_id)):
            errors.append(f"scorecard URL/ID mismatch: {path.relative_to(ROOT)}")

    metrics_path = ROOT / "artifacts" / "appendix_metrics.json"
    integrity_path = ROOT / "artifacts" / "evaluation_integrity.json"
    try:
        metrics = json.loads(metrics_path.read_text())
        if any("git_version" in run for run in metrics.values()):
            errors.append("appendix metrics must not include source revisions")
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid appendix metrics: {exc}")
    try:
        integrity = json.loads(integrity_path.read_text())
        entries = {
            **(integrity.get("modes") or {}),
            **(integrity.get("selected_policy_runs") or {}),
        }
        if not entries:
            errors.append("evaluation integrity lists no runs")
        for name, entry in entries.items():
            card_id = entry.get("scorecard_id")
            if not card_id or not str(entry.get("scorecard_url", "")).endswith(str(card_id)):
                errors.append(f"evaluation integrity: scorecard URL/ID mismatch for {name}")
        # Every run named there has its scorecard evidence, and no evidence file is unreferenced.
        if {entry.get("scorecard_id") for entry in entries.values()} != scorecard_ids:
            errors.append("evaluation integrity and artifacts/scorecards name different scorecards")
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid evaluation integrity: {exc}")
    errors.extend(_study_summary_checks())
    return errors


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _study_summary_checks() -> list[str]:
    """Internal consistency of the updated-study summary, its configurations and the README."""
    import yaml

    errors = []
    path = ROOT / "artifacts" / "v2_study_summary.json"
    try:
        summary = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return [f"invalid study summary: {exc}"]
    if summary.get("schema") != "tycho.public_study_summary":
        errors.append("unexpected study-summary schema")
    study = summary.get("study") or {}
    runs = summary.get("runs") or []
    conditions = summary.get("conditions") or []
    models = {entry["model"]: entry for entry in study.get("models") or []}
    policies = study.get("policies") or []
    per_condition = study.get("runs_per_condition") or 0
    expected = {
        (model, policy, run)
        for model in models for policy in policies for run in range(1, per_condition + 1)
    }
    if not expected or {(r["model"], r["policy"], r["run"]) for r in runs} != expected \
            or len(runs) != len(expected):
        errors.append("study summary does not list every model, policy and run exactly once")
    if len({r["scorecard_id"] for r in runs}) != len(runs):
        errors.append("study summary repeats a scorecard")
    readme = (ROOT / "README.md").read_text()
    for run in runs:
        label = f"{run['model']} / {run['policy']} / run {run['run']}"
        card_id = run["scorecard_id"]
        if run["scorecard_url"] != f"https://arcprize.org/scorecards/{card_id}":
            errors.append(f"study summary: scorecard URL/ID mismatch for {label}")
        if run["scorecard_url"] not in readme:
            errors.append(f"README does not list the scorecard of {label}")
        if run["scorecard_actions"] != run["actions"] \
                or run["scorecard_levels_completed"] != run["levels_completed"] \
                or abs(run["scorecard_score"] - run["rhae"]) > 0.005:
            errors.append(f"study summary: scorecard and run record differ for {label}")
        config_path = ROOT / run["config"]
        if not config_path.is_file():
            errors.append(f"study summary names a missing configuration: {run['config']}")
            continue
        config = yaml.safe_load(config_path.read_text()) or {}
        model = models.get(run["model"]) or {}
        if (config.get("model") or {}).get("llm_model") != run["model_id"] \
                or run["model_id"] != model.get("model_id") \
                or (config.get("reasoning") or {}).get("effort") != run["effort"] \
                or run["effort"] != model.get("effort") \
                or (config.get("orchestration") or {}).get("mode") != run["policy"]:
            errors.append(f"configuration {run['config']} does not match {label}")
    for condition in conditions:
        own = [r for r in runs if (r["model"], r["policy"]) == (condition["model"], condition["policy"])]
        if len(own) != per_condition:
            errors.append(f"study summary: wrong number of runs for {condition['model']} / {condition['policy']}")
            continue
        for key in ("rhae", "games_won", "actions", "actions_vs_best_known_route", "cost_usd", "builder_calls"):
            values = [r[key] for r in own]
            entry = condition[key]
            if abs(entry["mean"] - _mean(values)) > 0.01 or entry["min"] != min(values) \
                    or entry["max"] != max(values):
                errors.append(f"study summary: {key} of {condition['model']} / {condition['policy']} "
                              "is not the mean and range of its runs")
    if len(conditions) != len(models) * len(policies):
        errors.append("study summary does not list every condition")

    table = ROOT / "artifacts" / "v2_per_game_actions.csv"
    try:
        import csv

        with table.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        return errors + [f"invalid per-game action table: {exc}"]
    totals = {
        "human_actions": study.get("human_actions"),
        "best_known_route_actions": (study.get("best_known_route") or {}).get("actions"),
        "fewest_actions_over_all_runs": study.get("fewest_actions_per_game_over_all_runs"),
    }
    if len(rows) != study.get("games"):
        errors.append("per-game action table does not cover every game")
    for column, total in totals.items():
        if sum(int(row[column]) for row in rows) != total:
            errors.append(f"per-game action table: {column} does not sum to the study summary")
    condition_columns = {f"{models[c['model']]['model_id']}/{c['policy']}" for c in conditions}
    if rows and set(rows[0]) - set(totals) - {"game"} != condition_columns:
        errors.append("per-game action table and study summary name different conditions")
    return errors


def _cli_checks() -> list[str]:
    errors = []
    for module in (
        "tycho.harness.run_parallel",
        "tycho.harness.submission_replay",
        "tycho.harness.planner_follow_diagnostics",
        "tycho.viewer.serve",
    ):
        result = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            errors.append(f"CLI failed: {module}: {result.stderr.strip()}")
    return errors


def main() -> int:
    errors = _manifest_checks()
    if MANIFEST.is_file():
        errors.extend(_content_checks())
    errors.extend(_config_checks())
    errors.extend(_artifact_checks())
    errors.extend(_cli_checks())
    if errors:
        print("TYCHO VALIDATION FAILED")
        for error in errors:
            print(f"  - {error}")
        return 1
    count = len(json.loads(MANIFEST.read_text()).get("files") or {})
    config_count = len(list((ROOT / "configs" / "paper").glob("*.yaml"))) + 1
    print(
        f"TYCHO VALIDATION PASSED: {count} manifest files, "
        f"{config_count} configs, no credentials used"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
