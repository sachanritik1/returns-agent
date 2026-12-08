import json
from pathlib import Path

from returns_agent.agent.run_evals import append_record, execute, scripted_model
from returns_agent.agent.scenarios import SCENARIOS


def test_a_passing_scenario_produces_a_complete_record() -> None:
    record = execute(SCENARIOS[0])

    assert record.passed and record.problems == []
    assert record.scenario == SCENARIOS[0].name
    assert record.model == "scripted" and record.mode == "scripted"
    assert record.outcome == "awaiting_confirmation"
    assert [c["name"] for c in record.tool_calls] == ["get_order", "propose_return"]
    assert record.transcript[0] == {"role": "customer", "text": SCENARIOS[0].messages[0]}


def test_a_failing_scenario_records_why() -> None:
    wrong = SCENARIOS[0].__class__(**{**SCENARIOS[0].__dict__, "expect_tools": ("get_order",)})

    record = execute(wrong, scripted_model)

    assert not record.passed
    assert any(p.startswith("tools:") for p in record.problems)
    assert record.tool_calls  # the evidence is kept even though it failed


def test_a_crashing_run_is_recorded_not_raised() -> None:
    from returns_agent.agent.llm import ModelReply

    short = SCENARIOS[0].__class__(**{**SCENARIOS[0].__dict__, "script": (ModelReply(text="only one reply"),)})

    record = execute(short)

    assert not record.passed
    assert record.problems[0].startswith("crashed") or record.handoff_reason == "unexpected_failure"


def test_records_are_appended_as_one_json_line_each(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "out.jsonl"

    append_record(path, execute(SCENARIOS[0], run=1))
    append_record(path, execute(SCENARIOS[1], run=2, model_name="some/model"))

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["scenario"], r["run"], r["model"], r["mode"]) for r in lines] == [
        (SCENARIOS[0].name, 1, "scripted", "scripted"),
        (SCENARIOS[1].name, 2, "some/model", "real"),
    ]
    assert all(set(r) >= {"passed", "problems", "transcript", "tool_calls", "at"} for r in lines)
