"""Challenge 03: LCEL, structured output, retries and fallbacks.

Run: uv run pytest challenges/03_lcel_structured_output -v
"""

from _support.fakes import ScriptedChatModel, structured
from langchain_core.messages import HumanMessage, SystemMessage

from returns_agent.lc.intent import (
    HandoffIntent,
    build_handoff_detector,
    build_intent_classifier,
    build_intent_prompt,
    regex_intent,
)


def verdict(wants_human: bool, confidence: float = 0.9) -> object:
    return structured("HandoffIntent", wants_human=wants_human, confidence=confidence, reason="test")


def test_prompt_has_a_system_message_and_puts_the_customer_text_last() -> None:
    prompt = build_intent_prompt()

    assert prompt.input_variables == ["message"]
    messages = prompt.format_messages(message="I want a person")
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[-1], HumanMessage) and messages[-1].content == "I want a person"


def test_prompt_teaches_negation_with_an_example() -> None:
    system = str(build_intent_prompt().format_messages(message="x")[0].content).lower()
    assert "don't" in system or "do not" in system, "show the model a negated example: the regex gets these wrong"


def test_classifier_returns_a_pydantic_object_from_structured_output() -> None:
    model = ScriptedChatModel(script=[verdict(True, 0.95)])

    result = build_intent_classifier(model).invoke({"message": "get me a supervisor"})

    assert isinstance(result, HandoffIntent)
    assert result.wants_human is True and result.confidence == 0.95
    assert model.bound_tool_names == ["HandoffIntent"], "use model.with_structured_output(HandoffIntent)"
    assert model.calls[0][-1].content == "get me a supervisor"


def test_the_classifier_handles_the_negation_the_regex_gets_wrong() -> None:
    message = {"message": "I don't want a human, just refund me"}
    assert regex_intent(message).wants_human is True  # the known weakness of the regex

    detector = build_handoff_detector(ScriptedChatModel(script=[verdict(False)]))
    assert detector.invoke(message) is False


def test_low_confidence_does_not_hand_off() -> None:
    detector = build_handoff_detector(ScriptedChatModel(script=[verdict(True, 0.4)]))
    assert detector.invoke({"message": "hmm maybe a person?"}) is False


def test_threshold_is_configurable() -> None:
    detector = build_handoff_detector(ScriptedChatModel(script=[verdict(True, 0.4)]), threshold=0.3)
    assert detector.invoke({"message": "hmm maybe a person?"}) is True


def test_one_failed_model_call_is_retried() -> None:
    model = ScriptedChatModel(script=[TimeoutError("slow"), verdict(True)])

    assert build_handoff_detector(model).invoke({"message": "talk to a person"}) is True
    assert len(model.calls) == 2


def test_falls_back_to_the_regex_when_the_model_keeps_failing() -> None:
    failing = [TimeoutError("down")] * 6
    asks = build_handoff_detector(ScriptedChatModel(script=list(failing)))
    doesnt = build_handoff_detector(ScriptedChatModel(script=list(failing)))

    assert asks.invoke({"message": "let me speak to a real person"}) is True
    assert doesnt.invoke({"message": "where is my order?"}) is False


def test_batch_runs_many_messages() -> None:
    model = ScriptedChatModel(script=[verdict(False), verdict(False), verdict(False)])

    results = build_handoff_detector(model).batch(
        [{"message": "a"}, {"message": "b"}, {"message": "c"}], config={"max_concurrency": 2}
    )

    assert results == [False, False, False]
