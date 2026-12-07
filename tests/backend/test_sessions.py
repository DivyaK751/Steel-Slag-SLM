from uuid import uuid4

from backend.sessions import SessionStore
from steel_slag_slm.rag.similar_slags import SlagProfile


def test_get_or_create_returns_the_same_session_for_the_same_id() -> None:
    store = SessionStore()
    session_id = uuid4()

    assert store.get_or_create(session_id) is store.get_or_create(session_id)
    assert store.get_or_create(session_id) is not store.get_or_create(uuid4())


def test_set_profile_replaces_the_earlier_profile() -> None:
    store = SessionStore()
    session_id = uuid4()
    store.set_profile(session_id, SlagProfile(steel_slag_type="EAF", oxides={"cao_pct": 30}))

    store.set_profile(session_id, SlagProfile(steel_slag_type="BOF", oxides={"cao_pct": 45}))

    profile = store.get_or_create(session_id).profile
    assert profile is not None
    assert profile.steel_slag_type == "BOF"


def test_store_drops_the_least_recently_used_session_past_its_limit() -> None:
    store = SessionStore(max_sessions=2)
    first, second, third = uuid4(), uuid4(), uuid4()
    first_session = store.get_or_create(first)
    second_session = store.get_or_create(second)
    store.get_or_create(first)  # used again, so second is now the oldest

    store.get_or_create(third)

    assert store.get_or_create(first) is first_session
    assert store.get_or_create(second) is not second_session
