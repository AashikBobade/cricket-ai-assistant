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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "QueryPlan":
        allowed = cls.__dataclass_fields__.keys()
        payload = {key: value[key] for key in allowed if key in value}
        return cls(**payload)
