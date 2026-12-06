from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from returns_agent.agent.llm import LanguageModel
from returns_agent.agent.tools import ToolSpec
from returns_agent.conversation.session import Session
from returns_agent.conversation.models import Role
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.handoff.triggers import check_handoff
from returns_agent.handoff.service import handoff_to_human
from returns_agent.agent.tools import run_tool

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
        # TODO 1: already handed off? return HANDED_OFF with the existing id, no model call
        # TODO 2: save the customer message
        # TODO 3: reason = check_handoff(session); if there is one, hand off and return
        # TODO 4: repeat up to MAX_MODEL_CALLS times:
        #   reply = self._model.reply(session.transcript, session.tool_calls, list(self._registry))
        #   - text: save as agent message, return REPLY (or AWAITING_CONFIRMATION
        #     if propose_return succeeded during this run)
        #   - tool request: run_tool(...), save it with session.add_tool_call, loop again
        #   - unexpected error from a tool: hand off with UNEXPECTED_FAILURE
        # TODO 5: ran out of calls: hand off
        if session.handed_off:
            return TurnResult(
                handoff_id=session.handoff_id,
                kind=TurnKind.HANDED_OFF
            )

        session.add_message(role=Role.CUSTOMER, text=customer_text, at=self._clock())
        reason = check_handoff(session)
        if reason:
            handoff_to_human(session=session, reason=reason, store=self._store, now=self._clock())
            return TurnResult(
                handoff_id=session.handoff_id,
                kind=TurnKind.HANDED_OFF
            )

        for _ in range(MAX_MODEL_CALLS):
            reply = self._model.reply(session.transcript, session.tool_calls, list(self._registry))
            if reply.text:
                session.add_message(role=Role.AGENT, text=reply.text, at=self._clock())
                if session.pending_proposal_id is not None:
                    return TurnResult(kind=TurnKind.AWAITING_CONFIRMATION, text=reply.text,
                                    proposal_id=session.pending_proposal_id)
                return TurnResult(kind=TurnKind.REPLY, text=reply.text)
        
            if reply.tool_request:
                toolCall = run_tool(registry=self._registry, session=session, request=reply.tool_request)
                session.add_tool_call(name=reply.tool_request.name, arguments=reply.tool_request.arguments, ok=toolCall.ok, result=toolCall.result)

        
        return TurnResult(
                        handoff_id=session.handoff_id,
                        kind=TurnKind.HANDED_OFF
                    )