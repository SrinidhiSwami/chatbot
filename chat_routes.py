"""
Chat + session-history REST endpoints.

Routes:
    POST   /chat                 -> send a message, get a response
    GET    /sessions             -> list the logged-in user's chat sessions
    GET    /sessions/<id>        -> full transcript of one session
    DELETE /sessions/<id>        -> delete a session

Anonymous users can POST /chat (no persistence, no session panel per spec)
but cannot access /sessions endpoints.
"""

from flask import Blueprint, jsonify, request, session

from auth.models import User
from chat_service import handle_chat_message
from history import service as history_service

chat_bp = Blueprint("chat", __name__)


def _current_user():
    user_id = session.get("user_id")
    if user_id is None:
        return None
    return User.query.get(user_id)


@chat_bp.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()

    if not query:
        return jsonify({"error": "query is required."}), 400

    user = _current_user()
    session_id = data.get("session_id")
    anonymous_history = data.get("history") if user is None else None

    result = handle_chat_message(
        query=query,
        user=user,
        session_id=session_id,
        anonymous_history=anonymous_history,
    )
    return jsonify(result), 200


@chat_bp.route("/sessions", methods=["GET"])
def list_sessions():
    user = _current_user()
    if user is None:
        return jsonify({"error": "Login required."}), 401
    return jsonify({"sessions": history_service.list_sessions(user.id)}), 200


@chat_bp.route("/sessions/<int:session_id>", methods=["GET"])
def get_session_route(session_id):
    user = _current_user()
    if user is None:
        return jsonify({"error": "Login required."}), 401

    full_session = history_service.get_full_session(session_id, user.id)
    if full_session is None:
        return jsonify({"error": "Session not found."}), 404

    return jsonify({"session": full_session}), 200


@chat_bp.route("/sessions/<int:session_id>", methods=["DELETE"])
def delete_session_route(session_id):
    user = _current_user()
    if user is None:
        return jsonify({"error": "Login required."}), 401

    deleted = history_service.delete_session(session_id, user.id)
    if not deleted:
        return jsonify({"error": "Session not found."}), 404

    return jsonify({"message": "Session deleted."}), 200
