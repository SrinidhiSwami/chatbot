"""
Follow-up agent.

Handles queries like "can you explain that again?" or "what about the
space complexity?" that only make sense in light of recent conversation.

Strategy: reuse recent conversation history as context by default, and
only fall back to a fresh embedding-based retrieval if the follow-up
mentions a topic that wasn't part of the recent conversation (e.g. user
pivots to a new topic with a pronoun-only phrasing).
"""

from agents.intent_classifier import extract_topics,topics_in_recent_history
from logs.logger import get_logger

logger = get_logger(__name__)

def gather_followup_context(
    query: str,
    recent_messages: list,
    retriever,
    top_k: int = None,
) -> dict:
    """
    Args:
        query: the current follow-up question.
        recent_messages: recent conversation turns, oldest -> newest
                         (see history/service.py for how these are fetched;
                         bounded by config.MAX_RECENT_HISTORY_MESSAGES).
        retriever: a rag.retriever.Retriever instance.
        top_k: chunks to retrieve if a fresh lookup is needed.

    Returns:
        {
            "reused_topics": [...],       # topics inferred from history
            "additional_chunks": [...],   # only populated if a new topic
                                           # was mentioned in `query` itself
            "recent_messages": recent_messages,
        }
    """
    reused_topics = topics_in_recent_history(recent_messages)

    # Does the follow-up query itself introduce a topic not seen recently?
    query_topics = extract_topics(query)
    new_topics = [t for t in query_topics if t not in reused_topics]

    additional_chunks = []
    if new_topics:
        logger.info(
            "Follow-up query introduces new topic(s) not in recent history: %s",
            new_topics,
        )
        for topic in new_topics:
            additional_chunks.extend(
                retriever.retrieve(query=query, top_k=top_k, topic_filter=[topic])
            )
    else:
        logger.info(
            "Follow-up query reuses existing conversation context (topics=%s); "
            "skipping fresh retrieval.",
            reused_topics,
        )

    return {
        "reused_topics": reused_topics,
        "additional_chunks": additional_chunks,
        "recent_messages": recent_messages,
    }
