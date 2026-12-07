import json
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.app import SERVER_ERROR_MESSAGE, create_app
from steel_slag_slm.config import GatewayModel, LlmGatewaySettings
from steel_slag_slm.data.slag_catalogue import OXIDE_LABELS
from steel_slag_slm.pipelines.answer_message import BLANK_MESSAGE, ChatSession
from steel_slag_slm.pipelines.assistant_setup import ModelChoice, SourceReaders
from steel_slag_slm.schemas import (
    ChatEvent,
    Citation,
    KnowledgeStats,
    SourceColumn,
    SourcePaper,
    SourceRowPage,
    SourceTable,
)

GATEWAY = LlmGatewaySettings(
    base_url="http://gateway.test/v1",
    api_key="key",
    timeout_s=5,
    reader_model="gemini",
    answer_model="gemini",
    models={
        "gemini": GatewayModel(label="Gemini"),
        "qwen": GatewayModel(label="Qwen", thinking_request={"think": True}, health_check=True),
        "qwen-ft": GatewayModel(label="Qwen FT", health_check=True),
    },
)
CHOICES: list[ModelChoice] = []  # what each fake_answer call was given


def fake_answer(message: str, session: ChatSession, choice: ModelChoice) -> Iterator[ChatEvent]:
    """Stands in for the real assistant: fixed events in the contract's order."""
    CHOICES.append(choice)
    if not message.strip():
        yield ChatEvent(type="error", text=BLANK_MESSAGE)
        return
    yield ChatEvent(type="status", text="Searching…")
    slag = f"your {session.profile.steel_slag_type} slag" if session.profile else "steel slag"
    for token in (f"About {slag}: ", "it works [P1] ", "as tables show [S1]."):
        yield ChatEvent(type="token", text=token)
    citations = [Citation(label="P1", paper_id="W1"), Citation(label="S1", paper_id="W2")]
    yield ChatEvent(type="citations", citations=citations)
    yield ChatEvent(type="done")


STATS = KnowledgeStats(papers=963, passages=81234, tables=7)
TABLE = SourceTable(
    name="sheet_02_feedstock_chemistry",
    table_id="proj.extraction.sheet_02_feedstock_chemistry",
    sheet="2 Feedstock Chemistry",
    description=None,
    row_count=1,
    modified=None,
    columns=[SourceColumn(name="cao_pct", type="STRING", description="CaO. Unit: %.")],
)
PAPER = SourcePaper(
    paper_id="W1",
    title="Slag carbonation",
    authors=["A. Author"],
    keywords=["carbonation"],
    year=2005,
    doi=None,
    abstract=None,
    drive_link=None,
    added_at=None,
    passages=12,
)
PINGED: list[str] = []  # the models fake_ping was asked about


def fake_ping(model: str) -> bool:
    """Stands in for the gateway: the base Qwen answers, the fine-tuned one is down."""
    PINGED.append(model)
    return model == "qwen"


ROW_REQUESTS: list[tuple[str, int, int]] = []  # what each fake rows call was given


def fake_rows(table_id: str, offset: int, limit: int) -> SourceRowPage:
    ROW_REQUESTS.append((table_id, offset, limit))
    return SourceRowPage(rows=[["41.2"]], total=31, offset=offset)


SOURCES = SourceReaders(tables=lambda: [TABLE], papers=lambda: [PAPER], rows=fake_rows)


@pytest.fixture
def client() -> Iterator[TestClient]:
    CHOICES.clear()
    app = create_app(
        answer=fake_answer, gateway=GATEWAY, stats=STATS, sources=SOURCES, ping=fake_ping
    )
    with TestClient(app) as test_client:  # "with" runs startup
        yield test_client


def test_stats_report_the_papers_and_tables_searched(client: TestClient):
    assert client.get("/stats").json() == {"papers": 963, "passages": 81234, "tables": 7}


def test_sources_list_the_tables_and_papers_searched(client: TestClient):
    assert client.get("/sources/tables").json() == [TABLE.model_dump(mode="json")]
    page = client.get("/sources/papers", params={"q": "carbonation", "limit": 10}).json()
    assert page == {"papers": [PAPER.model_dump(mode="json")], "total": 1, "offset": 0}


def test_table_rows_page_through_a_listed_table(client: TestClient):
    ROW_REQUESTS.clear()
    page = client.get("/sources/tables/sheet_02_feedstock_chemistry/rows", params={"offset": 10})
    assert page.json() == {"rows": [["41.2"]], "total": 31, "offset": 10}
    assert ROW_REQUESTS == [(TABLE.table_id, 10, 10)]


def test_table_rows_refuse_tables_not_listed(client: TestClient):
    ROW_REQUESTS.clear()
    assert client.get("/sources/tables/papers/rows").status_code == 404
    assert ROW_REQUESTS == []


def test_source_papers_refuse_pages_too_large(client: TestClient):
    assert client.get("/sources/papers", params={"limit": 1000}).status_code == 422


def test_sources_are_missing_when_the_assistant_has_none():
    with TestClient(create_app(answer=fake_answer, gateway=GATEWAY)) as bare:
        assert bare.get("/sources/tables").status_code == 404
        assert bare.get("/sources/papers").status_code == 404


def test_stats_are_missing_when_the_assistant_has_none():
    with TestClient(create_app(answer=fake_answer, gateway=GATEWAY)) as bare:
        assert bare.get("/stats").status_code == 404


def _chat(
    client: TestClient, message: str, session_id: str | None = None, **models: object
) -> list[ChatEvent]:
    """Send one message, with any model fields, and parse the streamed events."""
    body = {"session_id": session_id or str(uuid4()), "message": message, **models}
    response = client.post("/chat", json=body)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    blocks = [block for block in response.text.split("\n\n") if block]
    assert all(block.startswith("data: ") for block in blocks)
    return [ChatEvent.model_validate(json.loads(block.removeprefix("data: "))) for block in blocks]


def test_health_reports_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_streams_events_in_contract_order(client: TestClient) -> None:
    events = _chat(client, "What is steel slag used for?")

    types = [event.type for event in events]
    first_token = types.index("token")
    assert set(types[:first_token]) == {"status"}
    assert types[-2:] == ["citations", "done"]
    assert set(types[first_token:-2]) == {"token"}
    answer = "".join(event.text for event in events if event.type == "token")
    assert "[P1]" in answer
    assert [citation.label for citation in events[-2].citations] == ["P1", "S1"]


def test_chat_answers_a_blank_message_with_one_error(client: TestClient) -> None:
    events = _chat(client, "   ")

    assert [event.type for event in events] == ["error"]


def test_chat_uses_the_profile_saved_for_the_session(client: TestClient) -> None:
    session_id = str(uuid4())
    profile = {"steel_slag_type": "EAF", "oxides": {"cao_pct": 30, "feo_pct": 25}}

    response = client.put(f"/session/{session_id}/profile", json=profile)
    events = _chat(client, "Can I use it in concrete?", session_id)

    assert response.status_code == 204
    assert "your EAF slag" in "".join(event.text for event in events if event.type == "token")


FORM = {"message_type": "question", "search_query": "BOF slag in concrete"}


def _echo_previous_client() -> TestClient:
    """A client whose answer is the search query of the session's previous form."""

    def echo_previous(
        message: str, session: ChatSession, choice: ModelChoice
    ) -> Iterator[ChatEvent]:
        yield ChatEvent(
            type="token", text=session.previous.search_query if session.previous else "none"
        )
        yield ChatEvent(type="done")

    return TestClient(
        create_app(answer=echo_previous, gateway=GATEWAY, stats=STATS, sources=SOURCES)
    )


def _answer(events: list[ChatEvent]) -> str:
    return "".join(event.text for event in events if event.type == "token")


def test_previous_form_refills_a_session_the_server_lost() -> None:
    with _echo_previous_client() as client:
        events = _chat(client, "and for EAF?", previous=FORM)

    assert _answer(events) == "BOF slag in concrete"


def test_previous_form_does_not_replace_the_session_s_own() -> None:
    session_id = str(uuid4())
    with _echo_previous_client() as client:
        _chat(client, "Strength of BOF concrete?", session_id, previous=FORM)
        events = _chat(client, "and for EAF?", session_id, previous={**FORM, "search_query": "old"})

    assert _answer(events) == "BOF slag in concrete"


def test_previous_form_that_does_not_read_is_ignored() -> None:
    with _echo_previous_client() as client:
        events = _chat(client, "and for EAF?", previous={"message_type": "not a type"})

    assert _answer(events) == "none"


def test_profile_options_list_every_slag_type_and_oxide(client: TestClient) -> None:
    options = client.get("/profile/options").json()

    assert "EAF" in options["slag_types"]
    assert {"column": "cao_pct", "label": "CaO"} in options["oxides"]
    assert len(options["oxides"]) == len(OXIDE_LABELS)


def test_profile_with_an_unknown_oxide_is_rejected(client: TestClient) -> None:
    profile = {"steel_slag_type": "EAF", "oxides": {"unobtainium_pct": 1}}

    response = client.put(f"/session/{uuid4()}/profile", json=profile)

    assert response.status_code == 422


def test_session_id_that_is_not_a_uuid_is_rejected(client: TestClient) -> None:
    chat = client.post("/chat", json={"session_id": "abc", "message": "hi"})
    profile = client.put("/session/abc/profile", json={"steel_slag_type": "EAF", "oxides": {}})

    assert chat.status_code == 422
    assert profile.status_code == 422


def test_failure_midway_ends_the_stream_with_an_error() -> None:
    def failing_answer(
        message: str, session: ChatSession, choice: ModelChoice
    ) -> Iterator[ChatEvent]:
        yield ChatEvent(type="token", text="Steel ")
        raise RuntimeError("gateway down")

    with TestClient(create_app(answer=failing_answer, gateway=GATEWAY)) as failing_client:
        events = _chat(failing_client, "hi")

    assert [event.type for event in events] == ["token", "error"]
    assert events[-1].text == SERVER_ERROR_MESSAGE


def test_models_lists_every_configured_model_and_the_defaults(client: TestClient) -> None:
    options = client.get("/models").json()

    assert options["models"] == [
        {"id": "gemini", "label": "Gemini", "supports_thinking": False},
        {"id": "qwen", "label": "Qwen", "supports_thinking": True},
        {"id": "qwen-ft", "label": "Qwen FT", "supports_thinking": False},
    ]
    assert (options["reader_default"], options["answer_default"]) == ("gemini", "gemini")


def test_models_health_pings_only_the_health_checked_models(client: TestClient) -> None:
    PINGED.clear()

    assert client.get("/models/health").json() == {"qwen": True, "qwen-ft": False}
    assert sorted(PINGED) == ["qwen", "qwen-ft"]


def test_chat_without_models_uses_the_config_defaults(client: TestClient) -> None:
    _chat(client, "hi")

    assert CHOICES == [ModelChoice("gemini", "gemini", thinking=False)]


def test_chat_passes_the_picked_models_and_thinking(client: TestClient) -> None:
    _chat(client, "hi", reader_model="gemini", answer_model="qwen", thinking=True)

    assert CHOICES == [ModelChoice("gemini", "qwen", thinking=True)]


def test_chat_with_an_unknown_model_is_rejected_before_streaming(client: TestClient) -> None:
    body = {"session_id": str(uuid4()), "message": "hi", "answer_model": "gpt-unknown"}

    response = client.post("/chat", json=body)

    assert response.status_code == 422
    assert "gpt-unknown" in response.json()["detail"]
    assert CHOICES == []


def test_app_serves_the_built_ui_without_hiding_api_routes(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><title>chat</title>")
    app = create_app(answer=fake_answer, gateway=GATEWAY, frontend_dir=tmp_path)
    with TestClient(app) as ui_client:
        page = ui_client.get("/")
        assert page.status_code == 200
        assert "<title>chat</title>" in page.text
        assert ui_client.get("/health").json() == {"status": "ok"}
        assert ui_client.get("/models").json()["reader_default"] == "gemini"


def test_app_without_a_built_ui_serves_only_the_api() -> None:
    with TestClient(create_app(answer=fake_answer, gateway=GATEWAY)) as api_client:
        assert api_client.get("/").status_code == 404
