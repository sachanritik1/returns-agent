"""Per-run context: data the graph needs that must NOT come from the model.

Provided, not a challenge. Passed as `graph.invoke(..., context=AgentContext(...))` and read in
tools as `runtime.context.customer_id` (see challenge 02).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentContext:
    customer_id: str
