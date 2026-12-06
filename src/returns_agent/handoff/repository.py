"""In-memory store where a human agent can pick up handoffs."""

from returns_agent.handoff.models import HandoffRecord
from uuid import uuid4


class HandoffNotFoundError(Exception):
    pass


class HandoffRepository:
    def __init__(self) -> None:
        self._records: dict[str, HandoffRecord] = {}

    def add(self, record: HandoffRecord) -> str:
        """Store the record and return its new handoff id (for example "HND-1a2b3c4d")."""
        handoff_id = f"HND-{uuid4().hex[:8]}"
        self._records[handoff_id] = record
        return handoff_id

    def get(self, handoff_id: str) -> HandoffRecord:
        """Return the record, or raise HandoffNotFoundError."""
        record = self._records.get(handoff_id)
        if record is None:
            raise HandoffNotFoundError(handoff_id)
        return record

    def list_all(self) -> list[HandoffRecord]:
        """All records, oldest first."""
        return list(self._records.values())
