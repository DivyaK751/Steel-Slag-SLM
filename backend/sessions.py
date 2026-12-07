"""In-memory chat sessions, keyed by the id the browser makes for each chat."""

import logging
import threading
from collections import OrderedDict
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from steel_slag_slm.agents.question_form import QuestionForm
from steel_slag_slm.pipelines.answer_message import ChatSession
from steel_slag_slm.rag.similar_slags import SlagProfile

logger = logging.getLogger(__name__)

# Each session is a few KB; the cap stops a stream of new ids from filling the server's memory
MAX_SESSIONS = 10_000


class SessionStore:
    """Hold the open chats' sessions; all are lost when the server restarts (ADR 005).

    Past max_sessions, the least recently used session is dropped. A chat that comes back
    after that refills its last question from the browser (previous), like after a restart.
    """

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._sessions: OrderedDict[UUID, ChatSession] = OrderedDict()
        self._max_sessions = max_sessions
        self._lock = threading.Lock()  # chats are answered in parallel threads

    def get_or_create(
        self, session_id: UUID, previous: dict[str, Any] | None = None
    ) -> ChatSession:
        """Return the session for this id, starting an empty one the first time it is seen.

        previous is the last question's form as the browser kept it. It refills a session that
        has none (e.g. after a restart), so a follow-up still builds on it; a session's own form
        wins, and a form that no longer reads is dropped.
        """
        with self._lock:
            session = self._sessions.setdefault(session_id, ChatSession())
            self._sessions.move_to_end(session_id)
            if len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        if session.previous is None and previous:
            try:
                session.previous = QuestionForm.model_validate(previous)
            except ValidationError:
                logger.warning("Ignoring a previous question form that does not read")
        return session

    def set_profile(self, session_id: UUID, profile: SlagProfile) -> None:
        """Save the user's slag profile, replacing any earlier one."""
        self.get_or_create(session_id).profile = profile
