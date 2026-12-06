import pytest

from returns_agent.handoff.detection import wants_human


@pytest.mark.parametrize(
    "text",
    [
        "I want to talk to a human",
        "Can I speak with someone please?",
        "get me a real person",
        "Connect me to your manager",
        "TRANSFER ME to support",
        "I need a representative",
        "Put me through to a live agent",
        "I want someone real i can talk to"
    ],
)
def test_detects_requests_for_a_person(text: str) -> None:
    assert wants_human(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "my order is a gift",
        "which human resources form do I need?",
        "I want to return the lamp from order ORD-2001",
        "the delivery person left it outside",
        "what is the refund window for electronics?",
    ],
)
def test_ignores_normal_messages(text: str) -> None:
    assert wants_human(text) is False


def test_known_limitation_negation_still_matches() -> None:
    # Documented weakness: regex does not understand "don't". We accept it,
    # because handing off wrongly is cheaper than ignoring a real request.
    assert wants_human("I don't want a human, just fix my refund") is True
