"""Small serializable query-plan model shared by SQL, RAG and conversation state."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class QueryPlan:
    original_question: str
    resolved_question: str
    route: str = "general"
    operation: str | None = None
    metric: str | None = None
    entity_type: str | None = None
    entity: str | None = None
    competition: str | None = None
    format: str | None = None
    season: str | None = None
    rank: int = 1
    limit: int = 1
    sort_direction: str = "desc"
    group_by: str | None = None
    retrieval_query: str | None = None
    retrieval_terms: list[str] = field(default_factory=list)
    clarification: str | None = None
    confidence: float = 0.0
    parser: str = "rules"
    context_used: bool = False
    filters: dict[str, Any] = field(default_factory=dict)
    # Records where each slot came from so a context merge can never hide an
    # explicit user constraint.  Existing persisted plans simply deserialize
    # with an empty mapping.
    slot_sources: dict[str, str] = field(default_factory=dict)
    # A small, serializable statement of why the plan is safe to execute. This
    # is returned to clients as part of answer provenance, not used as evidence.
    execution_mode: str = "deterministic"
    # The LLM-first path emits a constrained action, not an answer.  SQL is
    # persisted with the plan so its exact validated execution is auditable.
    tool_action: str | None = None
    planner_sql: str | None = None
    # Optional multi-source request split into independent, join-free queries.
    # Each result must expose dataset_id + match_id for keyed orchestration.
    planner_queries: list[dict[str, Any]] = field(default_factory=list)
    planner_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "QueryPlan":
        allowed = cls.__dataclass_fields__.keys()
        payload = {key: value[key] for key in allowed if key in value}
        # Older persisted LLM plans sometimes contain the literal string
        # "null" instead of JSON null. Treating it as a real entity/filter led
        # to replies containing only "null".
        for key in (
            "operation", "metric", "entity_type", "entity", "competition",
            "format", "season", "group_by", "retrieval_query", "clarification",
        ):
            if isinstance(payload.get(key), str) and payload[key].strip().casefold() in {
                "", "null", "none", "n/a", "unknown",
            }:
                payload[key] = None
        return cls(**payload)
