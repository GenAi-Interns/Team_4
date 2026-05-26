"""Compatibility facade for the PolicyGPT LLM provider runtime."""

from backend.rag.rag_prompts import get_llm, llm_runtime_status

__all__ = ["get_llm", "llm_runtime_status"]
