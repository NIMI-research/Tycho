"""Sequence result wording and the forced-action helpers."""
from types import SimpleNamespace

from tycho.agent import action_commit as ac
from tycho.agent.agent import TychoAgent


def test_macro_result_text_names_no_op_and_reports_counts():
    commit = {"id": "c1", "guard": "none", "actions": ["ACTION1", "ACTION2"],
              "observations": [
                  {"index": 0, "action": "ACTION1", "delta": {"changed": 0, "bbox": None}},
                  {"index": 1, "action": "ACTION2", "delta": {"changed": 1, "bbox": [3, 4, 3, 4]}},
              ]}
    text = ac.macro_result_text(commit)
    assert "changed=0 (no cells changed: blocked move or no-op)" in text
    assert "2. ACTION2: changed=1 bbox=[3, 4, 3, 4]." in text


def test_forced_tool_name_and_random_legal_control_helpers():
    tools = [{"name": "commit_actions"}, {"name": "run_python"}]
    fake = SimpleNamespace(_tools_spec=tools, _active_tools_spec=list(tools), history=[], token_stats={})
    fake._flavored_tool_name = lambda n: TychoAgent._flavored_tool_name(fake, n)
    trace = []
    assert TychoAgent._flavored_tool_name(fake, "commit_actions") == "commit_actions"
    assert TychoAgent._flavored_tool_name(fake, "nonexistent") is None
    avail = [SimpleNamespace(name="RESET"), SimpleNamespace(name="ACTION6"), SimpleNamespace(name="ACTION2")]
    call = TychoAgent._random_commit_call(fake, avail, trace)
    assert call["name"] == "commit_actions" and call["input"]["actions"][0]["action"] == "ACTION2"
    assert call["input"]["guard"] == {"type": "none"} and fake.token_stats["decision_random_fallbacks"] == 1
    click = TychoAgent._random_commit_call(fake, [SimpleNamespace(name="ACTION6")], trace)["input"]["actions"][0]
    assert click["action"] == "ACTION6" and 0 <= click["row"] < 64 and 0 <= click["col"] < 64


