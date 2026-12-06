"""In-memory store where a human agent can pick up handoffs."""

from returns_agent.handoff import HandoffRecord


class HandoffNotFoundError(Exception):
    pass


class HandoffRepository:
    def __init__(self) -> None:
        self._records: dict[str, HandoffRecord] = {}

    def add(self, record: HandoffRecord) -> str:
        """Store the record and return its new handoff id (for example "HND-1a2b3c4d")."""
        # TODO: make an id (see how returns.py makes "RET-...": uuid4().hex[:8]),
        # save it in self._records, return the id.
        raise NotImplementedError

    def get(self, handoff_id: str) -> HandoffRecord:
        """Return the record, or raise HandoffNotFoundError."""
        # TODO
        raise NotImplementedError

    def list_all(self) -> list[HandoffRecord]:
        """All records, oldest first."""
        # TODO
        raise NotImplementedError
