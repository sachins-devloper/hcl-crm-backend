"""LLM factory helpers with an automatic OpenAI fallback.

Groq is the PRIMARY provider (mandated by the assignment). If a Groq call fails
for any reason (rate limit, auth error, decommissioned model, outage), LangChain's
`.with_fallbacks()` transparently retries the same request on OpenAI — but only if
an OPENAI_API_KEY is configured. Otherwise Groq is used alone.

Two distinct roles:
  * the *agent* model      -> orchestrates which tool to call (tool-calling)
  * the *extraction* model -> entity extraction / summarization inside tools
"""
from functools import lru_cache

from langchain_groq import ChatGroq

from ..config import settings


def _groq_agent() -> ChatGroq:
    return ChatGroq(model=settings.agent_model, api_key=settings.groq_api_key, temperature=0.1)


def _groq_extraction() -> ChatGroq:
    return ChatGroq(model=settings.extraction_model, api_key=settings.groq_api_key, temperature=0.0)


def _openai(temperature: float):
    """Return a ChatOpenAI instance, or None if no OpenAI key is configured."""
    if not settings.openai_api_key:
        return None
    from langchain_openai import ChatOpenAI  # imported lazily so the dep is optional

    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=temperature,
    )


@lru_cache
def get_extraction_llm():
    """Groq extraction model with an OpenAI fallback (plain invoke, no tools)."""
    groq = _groq_extraction()
    fallback = _openai(0.0)
    return groq.with_fallbacks([fallback]) if fallback is not None else groq


def build_agent_runnable(tools: tuple):
    """Groq agent model bound to `tools`, with an OpenAI fallback (also tool-bound).

    Fallbacks must wrap the *already tool-bound* runnables, so both providers get
    the same tool schema. `tools` is a tuple so this can be cached upstream.
    """
    groq = _groq_agent().bind_tools(list(tools))
    fallback = _openai(0.1)
    if fallback is None:
        return groq
    return groq.with_fallbacks([fallback.bind_tools(list(tools))])
