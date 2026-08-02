"""
Chat history service.

The only module that reads/writes history.models (ChatSession, ChatMessage).
Callers (chat_service.py, chat_routes.py, the Gradio UI layer) go through
these functions instead of touching the ORM directly, so persistence
behavior stays in one place.

Reminder of the scope boundary (see history/models.py): SQLite here is for
exact transcript storage only — no embeddings, no long-term preference
memory (that's ChromaDB / mem0 respectively).
"""

import json

from auth.db import db
from history.models import ChatMessage, ChatSession
from logs.logger import get_logger

logger = get_logger(__name__)


def add_message(
    session_id: int,
    role: str,
    content: str,
    route_type: str = None,
    retrieved_topics: list = None,
) -> ChatMessage:
    """Append one message (user or assistant) to a session's transcript."""
    message = ChatMessage(
        session_id=session_id,
        role=role,
        content=content,
        route_type=route_type,
        retrieved_topics=json.dumps(retrieved_topics) if retrieved_topics else None,
    )
    db.session.add(message)
    db.session.commit()
    return message


def get_recent_messages(session_id: int, limit: int = None) -> list:
    """
    Returns the most recent messages for a session, oldest -> newest, as
    plain dicts ({"role": ..., "content": ...}) — the shape llm/prompts.py
    and the follow-up agent expect.
    """
    import config

    limit = limit or config.MAX_RECENT_HISTORY_MESSAGES

    messages = (
        ChatMessage.query.filter_by(session_id=session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(limit)
        .all()
    )
    messages.reverse()
    return [{"role": m.role, "content": m.content} for m in messages]


def list_sessions(user_id: int) -> list:
    """Returns a summary (no messages) of every chat session for a user,
    most recently updated first — used for the history panel."""
    sessions = (
        ChatSession.query.filter_by(user_id=user_id)
        .order_by(ChatSession.updated_at.desc())
        .all()
    )
    return [s.to_dict(include_messages=False) for s in sessions]


def get_full_session(session_id: int, user_id: int) -> dict:
    """Returns the full transcript of one session, or None if it doesn't
    exist or doesn't belong to this user."""
    session_obj = ChatSession.query.filter_by(id=session_id, user_id=user_id).first()
    if session_obj is None:
        return None
    return session_obj.to_dict(include_messages=True)


def delete_session(session_id: int, user_id: int) -> bool:
    """Deletes a session (and its messages, via cascade) if it belongs to
    this user. Returns True if something was deleted."""
    session_obj = ChatSession.query.filter_by(id=session_id, user_id=user_id).first()
    if session_obj is None:
        return False
    db.session.delete(session_obj)
    db.session.commit()
    return True
