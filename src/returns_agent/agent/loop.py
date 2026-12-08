import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import ValidationError

from returns_agent.agent.llm import LanguageModel
from returns_agent.agent.tools import ToolSpec
from returns_agent.conversation.session import Session
from returns_agent.conversation.models import Role, ToolCall
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.handoff.models import HandoffReason
from returns_agent.handoff.triggers import check_handoff
from returns_agent.handoff.service import handoff_to_human
from returns_agent.agent.tools import ProposeReturnArgs, run_tool

logger = logging.getLogger(__name__)

MAX_MODEL_CALLS = 6  # per customer message


def _short(value: Any, limit: int = 200) -> str:
    """One-line, length-limited text for log lines."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _describe_tool_call(call: ToolCall) -> str:
    args = ", ".join(f"{key}={value!r}" for key, value in call.arguments.items())
    if call.ok:
        outcome = f"ok: {_short(call.result)}"
    else:
        error = call.result.get("error") if isinstance(call.result, dict) else call.result
        outcome = f"ERROR: {_short(error)}"
    return f"tool {call.name}({args}) -> {outcome}"


class TurnKind(str, Enum):
    REPLY = "reply"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    HANDED_OFF = "handed_off"


@dataclass(frozen=True)
class TurnResult:
    kind: TurnKind
    text: str | None = None
    proposal_id: str | None = None
    handoff_id: str | None = None


class Agent:
    def __init__(
        self,
        model: LanguageModel,
        registry: dict[str, ToolSpec],
        store: HandoffRepository,
        clock: Callable[[], datetime],
    ) -> None:
        self._model = model
        self._registry = registry
        self._store = store
        self._clock = clock

    def handle_message(self, session: Session, customer_text: str) -> TurnResult:
        if session.handed_off:
            return self._handed_off(session)

        session.add_message(Role.CUSTOMER, customer_text, self._clock())
        logger.info("customer: %s", _short(customer_text))
        reason = check_handoff(session)
        if reason is not None:
            return self._hand_off(session, reason)

        for _ in range(MAX_MODEL_CALLS):
            try:
                reply = self._model.reply(session.transcript, session.tool_calls, list(self._registry))
            except Exception as e:  # the model is a network call: any failure here is unexpected
                logger.error("model call failed, handing off: %s: %s", type(e).__name__, e)
                logger.debug("traceback", exc_info=True)
                return self._hand_off(session, HandoffReason.UNEXPECTED_FAILURE)

            if reply.text is not None:
                session.add_message(Role.AGENT, reply.text, self._clock())
                logger.info("agent: %s", _short(reply.text, limit=400))
                if session.pending_proposal_id is not None:
                    logger.info("awaiting confirmation: proposal %s", session.pending_proposal_id)
                    return TurnResult(
                        kind=TurnKind.AWAITING_CONFIRMATION,
                        text=reply.text,
                        proposal_id=session.pending_proposal_id,
                    )
                return TurnResult(kind=TurnKind.REPLY, text=reply.text)

            if reply.tool_request is not None:
                try:
                    tool_call = run_tool(self._registry, session, reply.tool_request)
                except Exception as e:
                    # not one of the normal "no" answers: a person should look at it
                    logger.error("tool %s crashed, handing off: %s: %s", reply.tool_request.name, type(e).__name__, e)
                    logger.debug("traceback", exc_info=True)
                    return self._hand_off(session, HandoffReason.UNEXPECTED_FAILURE)

                logger.info(_describe_tool_call(tool_call))
                session.add_tool_call(
                    name=tool_call.name,
                    arguments=tool_call.arguments,
                    ok=tool_call.ok,
                    result=tool_call.result,
                )
                if not tool_call.ok:
                    self._count_rejection(session, tool_call.name, tool_call.arguments)
                    reason = check_handoff(session)
                    if reason is not None:
                        return self._hand_off(session, reason)

        return self._hand_off(session, HandoffReason.TOO_MANY_STEPS)

    def _count_rejection(self, session: Session, tool_name: str, arguments: dict[str, Any]) -> None:
        """A failed proposal counts as one rejection of that exact request."""
        if tool_name != "propose_return":
            return
        try:
            args = ProposeReturnArgs.model_validate(arguments)
        except ValidationError:
            return  # malformed request: nothing to count it against
        session.record_rejection(args.order_id, args.skus, args.action)

    def _hand_off(self, session: Session, reason: HandoffReason) -> TurnResult:
        logger.info("handoff: %s", reason.value)
        handoff_to_human(session, reason, self._store, self._clock())
        return self._handed_off(session)

    def _handed_off(self, session: Session) -> TurnResult:
        return TurnResult(kind=TurnKind.HANDED_OFF, handoff_id=session.handoff_id)
