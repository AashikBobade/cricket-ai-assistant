from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    conversation_id: str
    question: str = Field(min_length=1, max_length=12_000)
    mode: Literal["quick", "deep"] = "quick"
    dataset_scope: str = "all"


class ConversationCreate(BaseModel):
    title: str = Field(default="New chat", max_length=100)
