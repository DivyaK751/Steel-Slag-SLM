"""In-memory chat sessions, keyed by the id the browser makes for each chat."""

import logging
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from steel_slag_slm.agents.question_form import QuestionForm
from steel_slag_slm.pipelines.answer_message import ChatSession
from steel_slag_slm.rag.similar_slags import SlagProfile

logger = logging.getLogger(__name__)


class SessionStore:
    """Hold every open chat's session; all are lost when the server restarts (ADR 005)."""

    def __init__(self) -> None:
        self._sessions: dict[UUID, ChatSession] = {}

    def get_or_create(
        self, session_id: UUID, previous: dict[str, Any] | None = None
    ) -> ChatSession:
        """Return the session for this id, starting an empty one the first time it is seen.

        previous is the last question's form as the browser kept it. It refills a session that
        has none (e.g. after a restart), so a follow-up still builds on it; a session's own form
        wins, and a form that no longer reads is dropped.
        """
        session = self._sessions.setdefault(session_id, ChatSession())
        if session.previous is None and previous:
            try:
                session.previous = QuestionForm.model_validate(previous)
            except ValidationError:
                logger.warning("Ignoring a previous question form that does not read")
        return session

    def set_profile(self, session_id: UUID, profile: SlagProfile) -> None:
        """Save the user's slag profile, replacing any earlier one."""
        self.get_or_create(session_id).profile = profile
