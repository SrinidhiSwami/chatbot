"""
Chat history models.

SQLite here is used ONLY for exact transcript storage (raw messages,
timestamps, sessions). It must never store embeddings (that's ChromaDB)
or user preference/long-term memory (that's mem0).
"""

from datetime import datetime

from auth.db import db


class ChatSession(db.Model):
    __tablename__ = "chat_sessions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    title = db.Column(db.String(255), nullable=True)  # e.g. first user message, truncated
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(
        db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    messages = db.relationship(
        "ChatMessage",
        backref="chat_session",
        lazy=True,
        order_by="ChatMessage.created_at",
        cascade="all, delete-orphan",
    )

    def to_dict(self, include_messages: bool = False) -> dict:
        result = {
            "id": self.id,
            "user_id": self.user_id,
            "title": self.title,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }
        if include_messages:
            result["messages"] = [m.to_dict() for m in self.messages]
        return result


class ChatMessage(db.Model):
    __tablename__ = "chat_messages"

    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(
        db.Integer, db.ForeignKey("chat_sessions.id"), nullable=False, index=True
    )
    role = db.Column(db.String(20), nullable=False)  # "user" or "assistant"
    content = db.Column(db.Text, nullable=False)

    # Optional debugging/eval metadata about how this response was produced.
    route_type = db.Column(db.String(50), nullable=True)  # single/comparison/followup/reject
    retrieved_topics = db.Column(db.Text, nullable=True)  # JSON-encoded list

    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "role": self.role,
            "content": self.content,
            "route_type": self.route_type,
            "retrieved_topics": self.retrieved_topics,
            "created_at": self.created_at.isoformat(),
        }
