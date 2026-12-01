import logging
from typing import Any

import httpx

from backend.config import settings

logger = logging.getLogger("cricket.llm")


class OllamaError(RuntimeError):
    pass


def _url(path: str) -> str:
    return f"{settings.ollama_base_url.rstrip('/')}{path}"


def chat(
    messages: list[dict[str, str]],
    *,
    json_mode: bool = False,
    temperature: float | None = None,
    think: bool = False,
    timeout_seconds: int | None = None,
    num_predict: int | None = None,
) -> str:
    payload: dict[str, Any] = {
        "model": settings.ollama_model,
        "messages": messages,
        "stream": False,
        "think": bool(think),
        "keep_alive": settings.llm_keep_alive,
        "options": {
            "temperature": settings.llm_temperature if temperature is None else temperature,
            "num_ctx": settings.llm_num_ctx,
            "num_predict": settings.llm_num_predict if num_predict is None else num_predict,
        },
    }
    if json_mode:
        payload["format"] = "json"

    try:
        with httpx.Client(timeout=timeout_seconds or settings.ollama_request_timeout) as client:
            response = client.post(_url("/api/chat"), json=payload)
            response.raise_for_status()
            data = response.json()
        message = data.get("message", {})
        content = str(message.get("content", "")).strip()
        logger.info(
            "OLLAMA_CHAT_COMPLETE model=%s prompt_tokens=%s eval_tokens=%s thinking=%s",
            settings.ollama_model,
            data.get("prompt_eval_count"),
            data.get("eval_count"),
            think,
        )
        if not content:
            raise OllamaError("Ollama returned an empty message.")
        return content
    except Exception as exc:
        logger.exception("OLLAMA_CHAT_FAILED model=%s", settings.ollama_model)
        raise OllamaError(str(exc)) from exc


def embed(texts: list[str], *, query: bool = False) -> list[list[float]]:
    if not texts:
        return []
    prefix = "search_query: " if query else "search_document: "
    inputs = [f"{prefix}{value}" for value in texts]
    try:
        with httpx.Client(timeout=settings.ollama_request_timeout) as client:
            response = client.post(
                _url("/api/embed"),
                json={
                    "model": settings.embedding_model,
                    "input": inputs,
                    "truncate": True,
                    "keep_alive": settings.embedding_keep_alive,
                },
            )
            response.raise_for_status()
            vectors = response.json().get("embeddings", [])
    except Exception as exc:
        logger.exception("OLLAMA_EMBED_FAILED model=%s", settings.embedding_model)
        raise OllamaError(str(exc)) from exc

    if len(vectors) != len(texts):
        raise OllamaError(f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}")
    if vectors and len(vectors[0]) != settings.embedding_dim:
        raise OllamaError(
            f"Embedding dimension mismatch: expected {settings.embedding_dim}, got {len(vectors[0])}"
        )
    return vectors


def health() -> dict[str, Any]:
    try:
        with httpx.Client(timeout=3) as client:
            response = client.get(_url("/api/tags"))
            response.raise_for_status()
        models = [item.get("name") for item in response.json().get("models", [])]
        return {"ok": True, "models": models}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
