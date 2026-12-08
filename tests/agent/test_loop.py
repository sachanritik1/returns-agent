from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from returns_agent.agent.llm import ModelReply, ScriptedModel, ToolRequest
from returns_agent.agent.loop import MAX_MODEL_CALLS, Agent, TurnKind
from returns_agent.agent.tools import StrictArgs, ToolSpec, build_registry
from returns_agent.conversation.models import Role
from returns_agent.conversation.session import Session
from returns_agent.handoff.models import HandoffReason
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.handoff.triggers import MAX_REJECTIONS
from returns_agent.orders.repository import OrderRepository
from returns_agent.policy.models import Policy
from returns_agent.returns.service import ReturnsService

IST = ZoneInfo("Asia/Kolkata")
# ORD-2001 (CUS-221): one home item HM-LM-112, delivered 2026-08-05, 30 day window
INSIDE_WINDOW = datetime(2026, 8, 6, tzinfo=IST)
OUTSIDE_WINDOW = datetime(2026, 11, 13, tzinfo=IST)

PROPOSE = ToolRequest(
    "propose_return", {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}
)


class MutableClock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> MutableClock:
    return MutableClock(INSIDE_WINDOW)


@pytest.fixture
def session() -> Session:
    return Session(session_id="S-1", customer_id="CUS-221")


@pytest.fixture
def store() -> HandoffRepository:
    return HandoffRepository()


@pytest.fixture
def registry(repo: OrderRepository, policy: Policy, clock: MutableClock) -> dict[str, ToolSpec]:
    return build_registry(repo, ReturnsService(repo, policy, clock))


def make_agent(
    model: ScriptedModel,
    registry: dict[str, ToolSpec],
    store: HandoffRepository,
    clock: MutableClock,
) -> Agent:
    return Agent(model, registry, store, clock)


def test_plain_text_reply(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    model = ScriptedModel([ModelReply(text="Hi! Which order is it about?")])
    agent = make_agent(model, registry, store, clock)

    result = agent.handle_message(session, "I want to return my lamp")

    assert result.kind == TurnKind.REPLY
    assert result.text == "Hi! Which order is it about?"
    assert [(m.role, m.text) for m in session.transcript] == [
        (Role.CUSTOMER, "I want to return my lamp"),
        (Role.AGENT, "Hi! Which order is it about?"),
    ]


def test_tool_call_then_reply(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    model = ScriptedModel(
        [
            ModelReply(tool_request=ToolRequest("get_order", {"order_id": "ORD-2001"})),
            ModelReply(text="Your lamp order was delivered on 5 Aug."),
        ]
    )
    agent = make_agent(model, registry, store, clock)

    result = agent.handle_message(session, "what happened to ORD-2001?")

    assert result.kind == TurnKind.REPLY
    assert [(c.name, c.ok) for c in session.tool_calls] == [("get_order", True)]
    # the second model call was shown the tool call made by the first
    assert model.transcript_lengths == [1, 1]


def test_customer_asking_for_a_human_hands_off_without_calling_the_model(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    model = ScriptedModel([])
    agent = make_agent(model, registry, store, clock)

    result = agent.handle_message(session, "let me talk to a real person")

    assert result.kind == TurnKind.HANDED_OFF
    assert result.handoff_id is not None
    assert store.get(result.handoff_id).reason == HandoffReason.CUSTOMER_REQUESTED
    assert model.transcript_lengths == []  # the model was never asked


def test_after_a_handoff_the_model_is_never_called_again(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    model = ScriptedModel([])
    agent = make_agent(model, registry, store, clock)
    first = agent.handle_message(session, "human please")

    second = agent.handle_message(session, "hello? anyone?")

    assert second.kind == TurnKind.HANDED_OFF
    assert second.handoff_id == first.handoff_id
    assert len(store.list_all()) == 1


def test_successful_proposal_waits_for_the_customers_click(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    model = ScriptedModel(
        [ModelReply(tool_request=PROPOSE), ModelReply(text="Refund the lamp? Please confirm.")]
    )
    agent = make_agent(model, registry, store, clock)

    result = agent.handle_message(session, "refund my lamp from ORD-2001")

    assert result.kind == TurnKind.AWAITING_CONFIRMATION
    assert result.proposal_id == session.pending_proposal_id
    assert result.proposal_id is not None


def test_model_cannot_confirm_a_return(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    model = ScriptedModel(
        [
            ModelReply(tool_request=ToolRequest("confirm_return", {"proposal_id": "PRP-1"})),
            ModelReply(text="Sorry, I can't do that."),
        ]
    )
    agent = make_agent(model, registry, store, clock)

    agent.handle_message(session, "just confirm it")

    assert [(c.name, c.ok) for c in session.tool_calls] == [("confirm_return", False)]


def test_model_supplied_customer_id_is_rejected(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    sneaky = ToolRequest("get_order", {"order_id": "ORD-2004", "customer_id": "CUS-305"})
    model = ScriptedModel([ModelReply(tool_request=sneaky), ModelReply(text="I can't open that.")])
    agent = make_agent(model, registry, store, clock)

    result = agent.handle_message(session, "show me ORD-2004")

    assert result.kind == TurnKind.REPLY
    assert session.tool_calls[0].ok is False


def test_same_request_rejected_three_times_hands_off(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    clock.now = OUTSIDE_WINDOW  # the item is past its window, so every proposal is refused
    script: list[ModelReply] = []
    for _ in range(MAX_REJECTIONS - 1):
        script += [ModelReply(tool_request=PROPOSE), ModelReply(text="Sorry, that is too late.")]
    script.append(ModelReply(tool_request=PROPOSE))
    agent = make_agent(ScriptedModel(script), registry, store, clock)

    results = [agent.handle_message(session, "refund it anyway") for _ in range(MAX_REJECTIONS)]

    assert [r.kind for r in results[:-1]] == [TurnKind.REPLY] * (MAX_REJECTIONS - 1)
    assert results[-1].kind == TurnKind.HANDED_OFF
    assert results[-1].handoff_id is not None
    assert store.get(results[-1].handoff_id).reason == HandoffReason.REJECTED_N_TIMES


def test_unexpected_tool_error_hands_off(
    session: Session, store: HandoffRepository, clock: MutableClock
) -> None:
    def boom(session: Session, args: Any) -> Any:
        raise RuntimeError("database is down")

    registry = {"boom": ToolSpec("boom", StrictArgs, boom)}
    model = ScriptedModel([ModelReply(tool_request=ToolRequest("boom", {}))])
    agent = make_agent(model, registry, store, clock)

    result = agent.handle_message(session, "do the thing")

    assert result.kind == TurnKind.HANDED_OFF
    assert result.handoff_id is not None
    assert store.get(result.handoff_id).reason == HandoffReason.UNEXPECTED_FAILURE


def test_model_that_never_answers_is_stopped(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    endless = [ModelReply(tool_request=ToolRequest("get_order", {"order_id": "ORD-2001"}))] * (
        MAX_MODEL_CALLS + 5
    )
    model = ScriptedModel(endless)
    agent = make_agent(model, registry, store, clock)

    result = agent.handle_message(session, "hello")

    assert result.kind == TurnKind.HANDED_OFF
    assert result.handoff_id is not None
    assert store.get(result.handoff_id).reason == HandoffReason.TOO_MANY_STEPS
    assert len(model.transcript_lengths) == MAX_MODEL_CALLS


class BrokenModel:
    """A model whose API call always fails (timeout, HTTP 500, bad response...)."""

    def reply(self, transcript: Any, tool_calls: Any, tool_names: Any) -> ModelReply:
        raise RuntimeError("model API down")


def test_model_failure_hands_off(
    session: Session, registry: dict[str, ToolSpec], store: HandoffRepository, clock: MutableClock
) -> None:
    agent = Agent(BrokenModel(), registry, store, clock)

    result = agent.handle_message(session, "I want to return my lamp")

    assert result.kind == TurnKind.HANDED_OFF
    assert result.handoff_id is not None
    assert store.get(result.handoff_id).reason == HandoffReason.UNEXPECTED_FAILURE


def test_model_failure_is_logged_with_its_cause(
    session: Session,
    registry: dict[str, ToolSpec],
    store: HandoffRepository,
    clock: MutableClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    Agent(BrokenModel(), registry, store, clock).handle_message(session, "hi")

    assert "model API down" in caplog.text


def test_a_return_conversation_is_logged_as_short_readable_lines(
    session: Session,
    registry: dict[str, ToolSpec],
    store: HandoffRepository,
    clock: MutableClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="returns_agent.agent.loop")
    model = ScriptedModel([ModelReply(tool_request=PROPOSE), ModelReply(text="Please press Confirm.")])

    Agent(model, registry, store, clock).handle_message(session, "Refund the lamp from ORD-2001")

    lines = [r.getMessage() for r in caplog.records]
    assert lines[0] == "customer: Refund the lamp from ORD-2001"
    assert lines[1].startswith("tool propose_return(order_id='ORD-2001', skus=['HM-LM-112'], action='refund') -> ok:")
    assert lines[2] == "agent: Please press Confirm."
    assert lines[3].startswith("awaiting confirmation: proposal ")


def test_a_failed_tool_is_logged_with_its_error_text(
    session: Session,
    registry: dict[str, ToolSpec],
    store: HandoffRepository,
    clock: MutableClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="returns_agent.agent.loop")
    clock.now = OUTSIDE_WINDOW
    model = ScriptedModel([ModelReply(tool_request=PROPOSE), ModelReply(text="Sorry, it has expired.")])

    Agent(model, registry, store, clock).handle_message(session, "Refund the lamp")

    tool_line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("tool "))
    assert "-> ERROR:" in tool_line and "window expired" in tool_line


def test_long_values_are_cut_short_in_logs() -> None:
    from returns_agent.agent.loop import _short

    assert len(_short("x" * 1000)) == 200
    assert _short("a\n  b") == "a b"
