"""
Session resolution helper.

Given a logged-in user and an optional client-supplied session_id, decides
whether to reuse an existing ChatSession or create a new one. Kept separate
from history/service.py so chat_service.py has one obvious entrypoint for
"which session am I writing to?" without duplicating that logic per caller.
"""

from auth.db import db
from history.models import ChatSession

TITLE_MAX_LENGTH = 60


def _make_title(first_message: str) -> str:
    first_message = (first_message or "").strip()
    if not first_message:
        return "New chat"
    if len(first_message) <= TITLE_MAX_LENGTH:
        return first_message
    return first_message[: TITLE_MAX_LENGTH - 1].rstrip() + "…"


def resolve_session(user_id: int, session_id: int = None, first_message: str = "") -> ChatSession:
    """
    Args:
        user_id: the authenticated user's id.
        session_id: an existing session id the client wants to continue.
                    Ignored (falls back to creating a new session) if it
                    doesn't exist or doesn't belong to this user.
        first_message: used as the auto-generated title when a new session
                        is created.

    Returns:
        The ChatSession to append messages to (already committed, has .id).
    """
    if session_id is not None:
        existing = ChatSession.query.filter_by(id=session_id, user_id=user_id).first()
        if existing is not None:
            return existing

    session_obj = ChatSession(user_id=user_id, title=_make_title(first_message))
    db.session.add(session_obj)
    db.session.commit()
    return session_obj
