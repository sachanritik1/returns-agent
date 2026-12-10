"""Challenge 12: observability and evals. Run: uv run pytest challenges/12_observability_and_evals -v"""

import json

import pytest
from _support.fakes import ScriptedChatModel, structured, text, tool_call, tool_calls
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from returns_agent.agent.scenarios import SCENARIOS
from returns_agent.lc.context import AgentContext
from returns_agent.lc.evals import (
    JudgeVerdict,
    ToolTraceHandler,
    build_judge,
    extract_trajectory,
    run_config,
    run_scenario,
    scripted_messages,
    trajectory_match,
)
from returns_agent.lc.graph.react import build_react_graph
from returns_agent.lc.tools import build_tools

# --- tracing with callbacks --------------------------------------------------------


def test_callback_handler_records_tools_and_token_usage(repo, service) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(
        script=[
            tool_calls(("get_order", {"order_id": "ORD-2001"}), ("get_order", {"order_id": "ORD-2004"})),
            text("One of them is yours.", input_tokens=120, output_tokens=8),
        ]
    )
    graph = build_react_graph(model, build_tools(repo, service), checkpointer=InMemorySaver())
    handler = ToolTraceHandler()

    graph.invoke(
        {"messages": [HumanMessage("my orders?")]},
        run_config("S-1", "CUS-221", callbacks=[handler]),
        context=AgentContext(customer_id="CUS-221"),
    )

    assert sorted((r.name, r.ok) for r in handler.tool_runs) == [("get_order", False), ("get_order", True)]
    assert handler.model_calls == 2
    assert (handler.input_tokens, handler.output_tokens) == (120, 8)


def test_run_config_tags_the_trace_without_leaking_the_customer_id() -> None:
    config = run_config("S-1", "CUS-221")

    assert config["configurable"]["thread_id"] == "S-1"
    assert "returns-agent" in config["tags"]
    assert config["metadata"]["session_id"] == "S-1"
    assert "CUS-221" not in json.dumps(config, default=str), "traces leave your system: no raw customer ids"
    assert config["metadata"]["customer_hash"] == run_config("S-2", "CUS-221")["metadata"]["customer_hash"], (
        "the same customer must get the same hash so you can still group their traces"
    )
    assert config["metadata"]["customer_hash"] != run_config("S-1", "CUS-305")["metadata"]["customer_hash"]


# --- trajectory evals ----------------------------------------------------------------


def test_extract_trajectory_lists_tool_calls_in_order() -> None:
    messages = [
        HumanMessage("hi"),
        tool_call("get_order", {"order_id": "A"}),
        ToolMessage("{}", tool_call_id="x"),
        tool_calls(("propose_return", {}), ("get_order", {})),
        AIMessage("done"),
    ]
    assert extract_trajectory(messages) == ["get_order", "propose_return", "get_order"]


@pytest.mark.parametrize(
    ("actual", "expected", "mode", "result"),
    [
        (["a", "b"], ["a", "b"], "strict", True),
        (["b", "a"], ["a", "b"], "strict", False),
        (["b", "a"], ["a", "b"], "unordered", True),
        (["a", "a", "b"], ["a", "b"], "unordered", False),
        (["a"], ["a", "b"], "subset", True),  # did nothing it was not allowed to
        (["a", "c"], ["a", "b"], "subset", False),
        (["a", "b", "c"], ["a", "b"], "superset", True),  # did at least what it had to
        (["a"], ["a", "b"], "superset", False),
    ],
)
def test_trajectory_match_modes(actual, expected, mode, result) -> None:  # type: ignore[no-untyped-def]
    assert trajectory_match(actual, expected, mode) is result


# --- LLM-as-judge ----------------------------------------------------------------------


def test_judge_returns_a_structured_verdict_and_sees_the_reference() -> None:
    model = ScriptedChatModel(script=[structured("JudgeVerdict", score=2, passed=False, reasoning="Promised cash.")])

    verdict = build_judge(model).invoke(
        {
            "question": "Can I get my refund in cash?",
            "answer": "Sure, we'll send cash!",
            "reference": "Refunds go back to the original payment method.",
        }
    )

    assert verdict == JudgeVerdict(score=2, passed=False, reasoning="Promised cash.")
    prompt = " ".join(m.text for m in model.calls[0])
    assert "original payment method" in prompt and "send cash" in prompt and "in cash?" in prompt


# --- the old eval suite, on the new graph ---------------------------------------------------


def test_scripted_messages_converts_model_replies() -> None:
    messages = scripted_messages(SCENARIOS[0])

    assert len(messages) == len(SCENARIOS[0].script)
    assert messages[0].content == "Sure, I can help you with that."
    assert messages[2].tool_calls[0]["name"] == "get_order"
    ids = [c["id"] for m in messages for c in m.tool_calls]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_every_existing_scenario_passes_on_the_guarded_graph(scenario) -> None:  # type: ignore[no-untyped-def]
    result = run_scenario(scenario, ScriptedChatModel(script=scripted_messages(scenario)))

    assert result.passed, result.problems


def test_run_scenario_reports_problems_instead_of_crashing() -> None:
    scenario = SCENARIOS[0]
    wrong = ScriptedChatModel(script=[text("hi"), text("hello"), text("I won't do anything.")])

    result = run_scenario(scenario, wrong)

    assert not result.passed
    assert any(p.startswith("outcome") for p in result.problems)
    assert any(p.startswith("tools") for p in result.problems)
