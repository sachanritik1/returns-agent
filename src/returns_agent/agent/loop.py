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
from returns_agent.conversation.models import Role
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.handoff.models import HandoffReason
from returns_agent.handoff.triggers import check_handoff
from returns_agent.handoff.service import handoff_to_human
from returns_agent.agent.tools import ProposeReturnArgs, run_tool

logger = logging.getLogger(__name__)

MAX_MODEL_CALLS = 6  # per customer message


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
        reason = check_handoff(session)
        if reason is not None:
            return self._hand_off(session, reason)

        for _ in range(MAX_MODEL_CALLS):
            try:
                reply = self._model.reply(session.transcript, session.tool_calls, list(self._registry))
            except Exception:  # the model is a network call: any failure here is unexpected
                logger.exception("model call failed, handing off")
                return self._hand_off(session, HandoffReason.UNEXPECTED_FAILURE)

            if reply.text is not None:
                session.add_message(Role.AGENT, reply.text, self._clock())
                if session.pending_proposal_id is not None:
                    return TurnResult(
                        kind=TurnKind.AWAITING_CONFIRMATION,
                        text=reply.text,
                        proposal_id=session.pending_proposal_id,
                    )
                return TurnResult(kind=TurnKind.REPLY, text=reply.text)

            if reply.tool_request is not None:
                try:
                    tool_call = run_tool(self._registry, session, reply.tool_request)
                except Exception:
                    # not one of the normal "no" answers: a person should look at it
                    logger.exception("tool %s crashed, handing off", reply.tool_request.name)
                    return self._hand_off(session, HandoffReason.UNEXPECTED_FAILURE)

                logger.info("tool %s ok=%s result=%s", tool_call.name, tool_call.ok, tool_call.result)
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
        logger.info("handing off to a human: %s", reason.value)
        handoff_to_human(session, reason, self._store, self._clock())
        return self._handed_off(session)

    def _handed_off(self, session: Session) -> TurnResult:
        return TurnResult(kind=TurnKind.HANDED_OFF, handoff_id=session.handoff_id)
