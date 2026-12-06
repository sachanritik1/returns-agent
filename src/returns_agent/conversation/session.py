from dataclasses import dataclass, field
from returns_agent.conversation.models import Message, Role, ToolCall
from datetime import datetime
from collections.abc import Sequence
from typing import Any
from returns_agent.returns.models import Action

def rejection_key(order_id: str, skus: Sequence[str], action: Action) -> str:
    return f"{order_id}|{','.join(sorted(set(skus)))}|{action}"

@dataclass
class Session:
    session_id: str
    customer_id: str
    transcript: list[Message] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    rejection_count: dict[str, int] = field(default_factory=dict)
    handoff_id: str | None = None
    pending_proposal_id: str | None = None
    proposal_at_message_count: int | None = None

    def add_message(self, role: Role, text: str, at: datetime) -> None:
        self.transcript.append(Message(role=role, text=text, at=at))

    def add_tool_call(self, name: str, arguments: dict[str, Any], ok: bool, result : Any = None)-> None:
        self.tool_calls.append(ToolCall(name=name, arguments=arguments, result=result, ok=ok))

    def record_rejection(self, order_id: str, skus: Sequence[str], action: Action) -> int:
        key = rejection_key(order_id=order_id, skus=skus, action=action)
        self.rejection_count[key] = self.rejection_count.get(key, 0) + 1
        return self.rejection_count[key]

    @property
    def handed_off(self) -> bool:
        return self.handoff_id is not None

    def mark_handed_off(self, handoff_id: str) -> None:
        self.handoff_id = handoff_id

    def set_pending_proposal(self, proposal_id: str)-> None:
        self.pending_proposal_id = proposal_id
        self.proposal_at_message_count = len(self.transcript)

    def clear_pending_proposal(self) -> None:
        self.proposal_at_message_count = None
        self.proposal_at_message_count = None

    def customer_replies_since_proposal(self) -> list[str]:
        if self.proposal_at_message_count is None:
            return []
        return [
            msg.text
            for msg in self.transcript[self.proposal_at_message_count:]
            if msg.role == Role.CUSTOMER
        ]
            
            
