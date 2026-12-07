"""The chat API: routes only, streaming answer_message as server-sent events (ADR 005).

Run with: uv run uvicorn backend.app:app --reload --port 8765
"""

import logging
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, get_args
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.sessions import SessionStore
from steel_slag_slm.config import PROJECT_ROOT, LlmGatewaySettings, load_llm_gateway_settings
from steel_slag_slm.data.knowledge_sources import page_papers
from steel_slag_slm.data.slag_catalogue import OXIDE_LABELS
from steel_slag_slm.llm.gateway import GatewayClient, connect
from steel_slag_slm.pipelines.answer_message import ChatSession, answer_message
from steel_slag_slm.pipelines.assistant_setup import ModelChoice, SourceReaders, build_assistant
from steel_slag_slm.rag.similar_slags import SlagProfile
from steel_slag_slm.schemas import (
    ChatEvent,
    KnowledgeStats,
    SourcePaperPage,
    SourceRowPage,
    SourceTable,
    SteelSlagType,
)

logger = logging.getLogger(__name__)

AnswerFn = Callable[[str, ChatSession, ModelChoice], Iterator[ChatEvent]]
PingFn = Callable[[str], bool]  # a model's gateway name -> whether it answers

MAX_PAPERS_PER_PAGE = 100
MAX_ROWS_PER_PAGE = 100
SERVER_ERROR_MESSAGE = "Something went wrong while answering. Please try again."
# no-transform/X-Accel-Buffering stop proxies from holding events back until the stream ends
SSE_HEADERS = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}
# The built chat UI (npm run build); served by the API when deployed, by Vite in development
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"


class ChatRequest(BaseModel):
    """One message the user sends in a chat, and the models picked for it."""

    session_id: UUID
    message: str
    reader_model: str | None = None  # None: llm_gateway.reader_model
    answer_model: str | None = None  # None: llm_gateway.answer_model
    thinking: bool = False
    # The chat's last question form, from its process trace; refills a session the server lost
    previous: dict[str, Any] | None = None


class ModelOption(BaseModel):
    """One model the pickers offer."""

    id: str  # the gateway's name for it
    label: str
    supports_thinking: bool


class ModelOptions(BaseModel):
    """Every model the pickers offer, and which one each job uses by default."""

    models: list[ModelOption]
    reader_default: str
    answer_default: str


class OxideOption(BaseModel):
    """One oxide the profile form offers: its catalogue column and the name shown."""

    column: str
    label: str


class ProfileOptions(BaseModel):
    """The choices the profile form offers, from the same lists the backend validates with."""

    slag_types: list[str]
    oxides: list[OxideOption]


def gateway_ping(gateway: LlmGatewaySettings) -> PingFn:
    """Ping models through the gateway, sharing one client (it makes no call until used)."""
    client = connect(gateway)
    return lambda model: GatewayClient(gateway, model, client).ping(gateway.health_check_timeout_s)


def check_models(gateway: LlmGatewaySettings, ping: PingFn) -> dict[str, bool]:
    """Ping every health-checked model at once; whether each one answered, by its name."""
    names = [name for name, model in gateway.models.items() if model.health_check]
    if not names:
        return {}
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        return dict(zip(names, pool.map(ping, names), strict=True))


def format_sse(event: ChatEvent) -> str:
    """Write one event in the server-sent events format."""
    return f"data: {event.model_dump_json()}\n\n"


def choose_models(chat_request: ChatRequest, gateway: LlmGatewaySettings) -> ModelChoice:
    """The request's models, with the config defaults for any it leaves out.

    Raises:
        HTTPException: 422 if it names a model the gateway config doesn't list.
    """
    choice = ModelChoice(
        reader_model=chat_request.reader_model or gateway.reader_model,
        answer_model=chat_request.answer_model or gateway.answer_model,
        thinking=chat_request.thinking,
    )
    for model in (choice.reader_model, choice.answer_model):
        if model not in gateway.models:
            raise HTTPException(422, f"Unknown model {model!r}; GET /models lists them.")
    return choice


def stream_answer(
    answer: AnswerFn, message: str, session: ChatSession, choice: ModelChoice
) -> Iterator[str]:
    """Stream the answer's events, ending with one "error" event if answering fails midway."""
    try:
        for event in answer(message, session, choice):
            yield format_sse(event)
    except Exception:
        # The stream must still end with "done" or "error" (ADR 005), so turn any failure into one
        logger.exception("Answering failed")
        yield format_sse(ChatEvent(type="error", text=SERVER_ERROR_MESSAGE))


def create_app(
    answer: AnswerFn | None = None,
    gateway: LlmGatewaySettings | None = None,
    stats: KnowledgeStats | None = None,
    sources: SourceReaders | None = None,
    frontend_dir: Path | None = None,
    ping: PingFn | None = None,
) -> FastAPI:
    """Build the API. Without an answer function (tests pass a fake), the real assistant is
    built at startup: the search index, models and BigQuery tools, once for every chat.
    Without gateway settings, they are read from base.yaml and .env. stats is what GET /stats
    reports and sources what GET /sources/* list; the real assistant brings its own.
    frontend_dir, if it exists, is served at / for every path the API routes don't take.
    ping says whether a model answers (GET /models/health); by default it asks the gateway."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.sessions = SessionStore()
        app.state.gateway = gateway or load_llm_gateway_settings()
        app.state.ping = ping or gateway_ping(app.state.gateway)
        app.state.stats = stats
        app.state.sources = sources
        if answer:
            app.state.answer = answer
        else:
            # Slow (about a minute): loads the index from Drive and the embedding models
            assistant = build_assistant()
            app.state.stats = assistant.stats
            app.state.sources = assistant.sources
            app.state.answer = lambda message, session, choice: answer_message(
                message, session, assistant, choice
            )
        yield

    app = FastAPI(title="Steel slag chat", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/profile/options")
    def profile_options() -> ProfileOptions:
        oxides = [OxideOption(column=col, label=label) for col, label in OXIDE_LABELS.items()]
        return ProfileOptions(slag_types=list(get_args(SteelSlagType)), oxides=oxides)

    @app.get("/models")
    def models(request: Request) -> ModelOptions:
        gateway: LlmGatewaySettings = request.app.state.gateway
        options = [
            ModelOption(id=name, label=model.label, supports_thinking=model.supports_thinking)
            for name, model in gateway.models.items()
        ]
        return ModelOptions(
            models=options,
            reader_default=gateway.reader_model,
            answer_default=gateway.answer_model,
        )

    # A plain function: FastAPI runs it in a thread, so the pings don't block chats
    @app.get("/models/health")
    def models_health(request: Request) -> dict[str, bool]:
        """Whether each health-checked model (llm_gateway.models[*].health_check) answers."""
        return check_models(request.app.state.gateway, request.app.state.ping)

    @app.get("/stats")
    def knowledge_stats(request: Request) -> KnowledgeStats:
        stats: KnowledgeStats | None = request.app.state.stats
        if stats is None:
            raise HTTPException(404, "No counts: the assistant was built without its index.")
        return stats

    def source_readers(request: Request) -> SourceReaders:
        readers: SourceReaders | None = request.app.state.sources
        if readers is None:
            raise HTTPException(404, "No sources: the assistant was built without its index.")
        return readers

    # Plain functions: FastAPI runs them in a thread, so the BigQuery reads don't block chats
    @app.get("/sources/tables")
    def source_tables(request: Request) -> list[SourceTable]:
        return source_readers(request).tables()

    @app.get("/sources/tables/{name}/rows")
    def source_table_rows(
        name: str,
        request: Request,
        offset: int = Query(0, ge=0),
        limit: int = Query(10, ge=1, le=MAX_ROWS_PER_PAGE),
    ) -> SourceRowPage:
        readers = source_readers(request)
        # Only the listed tables: the name never reaches BigQuery unless it is one of them
        table = next((table for table in readers.tables() if table.name == name), None)
        if table is None:
            raise HTTPException(404, f"No source table {name!r}; GET /sources/tables lists them.")
        return readers.rows(table.table_id, offset, limit)

    @app.get("/sources/papers")
    def source_papers(
        request: Request,
        q: str = "",
        offset: int = Query(0, ge=0),
        limit: int = Query(25, ge=1, le=MAX_PAPERS_PER_PAGE),
    ) -> SourcePaperPage:
        return page_papers(source_readers(request).papers(), q, offset, limit)

    @app.put("/session/{session_id}/profile", status_code=204)
    def put_profile(session_id: UUID, profile: SlagProfile, request: Request) -> Response:
        request.app.state.sessions.set_profile(session_id, profile)
        return Response(status_code=204)

    @app.post("/chat")
    def chat(chat_request: ChatRequest, request: Request) -> StreamingResponse:
        choice = choose_models(chat_request, request.app.state.gateway)  # before streaming starts
        sessions = request.app.state.sessions
        session = sessions.get_or_create(chat_request.session_id, chat_request.previous)
        # A plain generator: Starlette runs it in a thread, so blocking model calls are fine
        events = stream_answer(request.app.state.answer, chat_request.message, session, choice)
        return StreamingResponse(events, media_type="text/event-stream", headers=SSE_HEADERS)

    # Mounted last: routes match in order, so every API path above wins over the UI's files
    if frontend_dir is not None and frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

    return app


app = create_app(frontend_dir=FRONTEND_DIST_DIR)
