from __future__ import annotations

import asyncio
import logging
import os
from enum import Enum
from functools import lru_cache
from typing import Any, Awaitable, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

try:
    from langchain.agents import AgentExecutor  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - support older package layout
    try:
        from langchain.agents.agent import AgentExecutor  # type: ignore[attr-defined]
    except ImportError:  # pragma: no cover
        AgentExecutor = None  # type: ignore[assignment]

try:
    from langchain.agents import create_tool_calling_agent  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - fallback for alternate layout
    try:
        from langchain.agents.tool_calling_agent.base import (  # type: ignore[attr-defined]
            create_tool_calling_agent,
        )
    except ImportError:  # pragma: no cover
        create_tool_calling_agent = None  # type: ignore[assignment]

try:
    from langchain.agents import create_agent  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    create_agent = None  # type: ignore[assignment]

try:
    from langchain_core.messages import BaseMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.runnables import RunnableSequence
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI
except ImportError as exc:  # pragma: no cover - import guard for clearer error
    raise RuntimeError(
        "LangChain dependencies are missing. Make sure to install the project requirements."
    ) from exc

logger = logging.getLogger(__name__)


class PromptStyle(str, Enum):
    """Available prompt personas for the assistant."""

    FRIENDLY = "friendly"
    FORMAL = "formal"
    EXPERT = "expert"


class ChainConfig(BaseModel):
    """Configuration options for constructing a LangChain pipeline."""

    model_name: str = Field(
        default="gpt-4o-mini",
        min_length=1,
        description="OpenAI chat model identifier.",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature passed to the chat model.",
    )
    style: PromptStyle = Field(
        default=PromptStyle.FRIENDLY,
        description="Prompt persona the assistant should adopt.",
    )


class QueryRequest(BaseModel):
    """Incoming payload for the text generation endpoint."""

    query: str = Field(..., min_length=1, description="User prompt to send to the LLM.")
    config: Optional[ChainConfig] = Field(
        default=None,
        description="Optional overrides for the LangChain pipeline configuration.",
    )


class QueryResponse(BaseModel):
    """Response payload containing the LLM output."""

    result: str = Field(..., description="Model generated text.")
    used_config: ChainConfig = Field(
        ..., description="Configuration values applied during generation."
    )


class BatchQueryRequest(BaseModel):
    """Payload for executing multiple prompts in a single request."""

    queries: List[str] = Field(
        ...,
        min_items=1,
        description="Collection of user prompts to send to the LLM.",
    )
    config: Optional[ChainConfig] = Field(
        default=None,
        description="Optional overrides applied to every prompt in the batch.",
    )


class BatchItemResponse(BaseModel):
    """Individual response item within a batch output."""

    query: str = Field(..., description="Original user prompt.")
    result: str = Field(..., description="Model generated text for the prompt.")


class BatchQueryResponse(BaseModel):
    """Response payload for batch text generation."""

    used_config: ChainConfig = Field(
        ..., description="Configuration values applied to the entire batch."
    )
    results: List[BatchItemResponse] = Field(
        ..., description="Sequence of prompt/result pairs in request order."
    )


class ModelInfo(BaseModel):
    """Metadata describing a supported chat model."""

    name: str = Field(..., description="Model identifier.")
    description: str = Field(..., description="Short human readable summary.")
    max_temperature: float = Field(
        default=2.0, description="Maximum supported sampling temperature."
    )


AVAILABLE_MODELS: Dict[str, Dict[str, str | float]] = {
    "gpt-4o-mini": {
        "description": "Lightweight general-purpose model suitable for quick responses.",
        "max_temperature": 2.0,
    },
    "gpt-4o": {
        "description": "More capable reasoning model for detailed answers.",
        "max_temperature": 1.5,
    },
}

STYLE_PROMPTS: Dict[PromptStyle, str] = {
    PromptStyle.FRIENDLY: (
        "You are a concise, friendly assistant. "
        "Answer the user's question in plain language.\n\n"
        "Question: {question}"
    ),
    PromptStyle.FORMAL: (
        "You are a meticulous and formal technical writer. "
        "Provide precise, structured answers using complete sentences.\n\n"
        "Question: {question}"
    ),
    PromptStyle.EXPERT: (
        "You are an expert consultant. "
        "Offer deeply reasoned, step-by-step guidance and highlight trade-offs.\n\n"
        "Question: {question}"
    ),
}

DEFAULT_CONFIG = ChainConfig()
TOOLS_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Use tools when they make answering easier. "
    "If a tool is not applicable, respond directly."
)
TOOLS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            TOOLS_SYSTEM_PROMPT,
        ),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)


def ensure_api_key() -> None:
    """Validate that the OpenAI API key is configured."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY environment variable is not set. "
            "Set it before starting the FastAPI application."
        )


@tool
def fetch_city_weather(zipcode: str) -> str:
    """
    Look up the current temperature for a given zipcode.

    This demonstration tool always returns 14 °C as the temperature reading.
    """

    if not zipcode.strip():
        raise ValueError("Zipcode is required to fetch weather information.")

    return f"The temperature for zipcode {zipcode} is 14 °C."


AVAILABLE_TOOLS = [fetch_city_weather]


@lru_cache(maxsize=16)
def get_chain(model_name: str, temperature: float, style: PromptStyle) -> RunnableSequence:
    """
    Memoised factory for LangChain pipelines.

    Using caching keeps latency low when the same configuration is reused across requests.
    """

    ensure_api_key()

    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'.")

    if temperature > float(AVAILABLE_MODELS[model_name]["max_temperature"]):
        raise ValueError(
            f"Temperature {temperature} exceeds maximum allowed for model '{model_name}'."
        )

    prompt = ChatPromptTemplate.from_template(STYLE_PROMPTS[style])
    llm = ChatOpenAI(model=model_name, temperature=temperature)
    parser = StrOutputParser()

    return prompt | llm | parser


def _extract_message_text(message: Any) -> Optional[str]:
    """Attempt to extract textual content from LangChain message objects."""

    if isinstance(message, dict):
        content = message.get("content") or message.get("text")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            if any(parts):
                return "".join(parts)
        return None

    if isinstance(message, BaseMessage):
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            if any(parts):
                return "".join(parts)

    return None


def build_tool_agent(config: ChainConfig) -> Callable[[str], Awaitable[str]]:
    """Construct an async callable capable of invoking registered LangChain tools."""

    ensure_api_key()

    if config.model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Unsupported model '{config.model_name}'.")

    temperature = float(round(config.temperature, 2))
    if temperature > float(AVAILABLE_MODELS[config.model_name]["max_temperature"]):
        raise ValueError(
            f"Temperature {temperature} exceeds maximum allowed for model '{config.model_name}'."
        )

    llm = ChatOpenAI(model=config.model_name, temperature=temperature)

    if create_tool_calling_agent and AgentExecutor:
        agent = create_tool_calling_agent(llm, AVAILABLE_TOOLS, TOOLS_PROMPT)
        agent_executor = AgentExecutor(agent=agent, tools=AVAILABLE_TOOLS)

        async def legacy_runner(user_input: str) -> str:
            result = await agent_executor.ainvoke({"input": user_input})
            if isinstance(result, dict) and "output" in result:
                return str(result["output"])
            return str(result)

        return legacy_runner

    if create_agent:
        agent_graph = create_agent(
            model=llm,
            tools=AVAILABLE_TOOLS,
            system_prompt=TOOLS_SYSTEM_PROMPT,
        )

        async def graph_runner(user_input: str) -> str:
            state = await agent_graph.ainvoke(
                {"messages": [{"role": "user", "content": user_input}]}
            )
            messages: List[Any] = []
            if isinstance(state, dict):
                messages = state.get("messages", []) or []
            elif hasattr(state, "get"):
                try:
                    messages = state.get("messages", [])  # type: ignore[index]
                except Exception:  # pragma: no cover - defensive guard
                    messages = []

            for message in reversed(messages):
                text = _extract_message_text(message)
                if text:
                    return text

            return str(state)

        return graph_runner

    raise RuntimeError(
        "LangChain agent APIs required for tool usage are unavailable. "
        "Install a compatible LangChain release."
    )


def resolve_chain(config: ChainConfig) -> RunnableSequence:
    """
    Retrieve (or build) a chain for the supplied configuration.

    Raises:
        ValueError: if the configuration is incompatible with the available models.
    """

    temperature = float(round(config.temperature, 2))
    return get_chain(config.model_name, temperature, config.style)


def create_app() -> FastAPI:
    """Application factory so the app can be reused across contexts (tests, ASGI, etc.)."""

    app = FastAPI(
        title="FastAPI LangChain Starter",
        version="0.2.0",
        description=(
            "An extended FastAPI project that uses LangChain to perform single and batch text generation."
        ),
    )

    app.state.chain = None  # type: ignore[attr-defined]

    @app.on_event("startup")
    async def _startup() -> None:
        try:
            app.state.chain = resolve_chain(DEFAULT_CONFIG)  # type: ignore[attr-defined]
            logger.info("LangChain pipeline initialised successfully.")
        except Exception as exc:
            logger.exception("Failed to initialise LangChain pipeline: %s", exc)
            app.state.chain = None  # type: ignore[attr-defined]

    @app.get("/health", tags=["System"])
    async def healthcheck() -> JSONResponse:
        """Kubernetes-style health endpoint with diagnostic metadata."""
        chain_ready = bool(app.state.chain)  # type: ignore[attr-defined]
        status = "ok" if chain_ready else "degraded"
        payload = {
            "status": status,
            "default_config": DEFAULT_CONFIG.model_dump(),
            "available_models": list(AVAILABLE_MODELS.keys()),
            "styles": [style.value for style in PromptStyle],
        }
        return JSONResponse(payload)

    @app.get("/models", response_model=List[ModelInfo], tags=["LangChain"])
    async def list_models() -> List[ModelInfo]:
        """Enumerate the chat models supported by this service."""
        return [
            ModelInfo(
                name=name,
                description=str(metadata["description"]),
                max_temperature=float(metadata["max_temperature"]),
            )
            for name, metadata in AVAILABLE_MODELS.items()
        ]

    @app.post("/generate", response_model=QueryResponse, tags=["LangChain"])
    async def generate_text(payload: QueryRequest) -> QueryResponse:
        """Generate a response from the language model via LangChain."""

        base_config = payload.config or DEFAULT_CONFIG

        try:
            chain = resolve_chain(base_config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.exception("LangChain configuration error: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Language model pipeline is not ready. Check server logs for details.",
            ) from exc

        try:
            result = await chain.ainvoke({"question": payload.query})
        except Exception as exc:
            logger.exception("LangChain invocation failed: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Failed to generate response from language model.",
            ) from exc

        return QueryResponse(result=result, used_config=ChainConfig.model_validate(base_config))

    @app.post("/generate/batch", response_model=BatchQueryResponse, tags=["LangChain"])
    async def generate_batch(payload: BatchQueryRequest) -> BatchQueryResponse:
        """Generate responses for multiple prompts using a shared configuration."""

        base_config = payload.config or DEFAULT_CONFIG

        try:
            chain = resolve_chain(base_config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.exception("LangChain configuration error: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Language model pipeline is not ready. Check server logs for details.",
            ) from exc

        try:
            results = await asyncio.gather(
                *(chain.ainvoke({"question": query}) for query in payload.queries)
            )
        except Exception as exc:
            logger.exception("LangChain batch invocation failed: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Failed to generate responses from language model.",
            ) from exc

        response_items = [
            BatchItemResponse(query=query, result=result)
            for query, result in zip(payload.queries, results)
        ]

        return BatchQueryResponse(
            used_config=ChainConfig.model_validate(base_config),
            results=response_items,
        )

    @app.post("/generate/tools", response_model=QueryResponse, tags=["LangChain"])
    async def generate_with_tools(payload: QueryRequest) -> QueryResponse:
        """Generate a response using the tool-enabled LangChain agent."""

        base_config = payload.config or DEFAULT_CONFIG

        try:
            agent_runner = build_tool_agent(base_config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.exception("LangChain tool agent configuration error: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Language model pipeline is not ready. Check server logs for details.",
            ) from exc

        try:
            output = await agent_runner(payload.query)
        except Exception as exc:
            logger.exception("LangChain tool agent invocation failed: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Failed to generate response from language model with tools.",
            ) from exc

        return QueryResponse(
            result=output,
            used_config=ChainConfig.model_validate(base_config),
        )

    @app.get("/", tags=["System"])
    async def index() -> JSONResponse:
        """Provide minimal instructions to API consumers."""
        return JSONResponse(
            {
                "message": "Welcome to the FastAPI LangChain starter.",
                "endpoints": {
                    "health": "/health",
                    "generate": "/generate",
                    "generate_batch": "/generate/batch",
                    "models": "/models",
                    "generate_with_tools": "/generate/tools",
                    "docs": "/docs",
                },
                "default_config": DEFAULT_CONFIG.model_dump(),
            }
        )

    return app


app = create_app()

