"""
Retrieval pipeline.

Query -> Embedding -> Similarity Search (top INITIAL_RETRIEVAL_K)
      -> Similarity Threshold Filter -> top TOP_K chunks

No keyword-based topic detection. Retrieval is purely embedding-based.
If nothing clears the similarity threshold, the caller gets an empty list
and is expected to respond that the knowledge base doesn't have sufficient
information, rather than hallucinating.
"""

import os
import sys

import chromadb
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from logs.logger import get_logger

logger = get_logger(__name__)


class Retriever:
    """
    Thin wrapper around a persistent ChromaDB collection + a shared
    sentence-transformers embedder. Instantiate once (e.g. as a module-level
    singleton) so the embedding model isn't reloaded per request.
    """

    def __init__(self):
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        self.client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
        self.collection = self.client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME
        )

    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        """
        ChromaDB's default distance metric is cosine distance (0 = identical,
        2 = opposite). Convert to a similarity score in roughly [0, 1] so
        SIMILARITY_THRESHOLD in config.py is intuitive to tune.
        """
        return 1 - (distance / 2)

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        initial_k: int = None,
        similarity_threshold: float = None,
        topic_filter: list = None,
        bypass_threshold_if_single_topic: bool = False,
    ) -> list:
        """
        Args:
            query: the user's natural-language question.
            top_k: final number of chunks to return (defaults to config.TOP_K).
            initial_k: candidate pool size before filtering
                       (defaults to config.INITIAL_RETRIEVAL_K).
            similarity_threshold: minimum similarity to keep a chunk
                                   (defaults to config.SIMILARITY_THRESHOLD).
            topic_filter: optional list of topic names to restrict the
                          search to (used by the comparison agent to pull
                          chunks for specific topics).

        Returns:
            A list of dicts, each:
                {
                    "text": "...",
                    "metadata": {...},
                    "similarity": 0.83
                }
            sorted by descending similarity. Empty if nothing clears the
            threshold.
        """
        top_k = top_k or config.TOP_K
        initial_k = initial_k or config.INITIAL_RETRIEVAL_K
        similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else config.SIMILARITY_THRESHOLD
        )

        # A confirmed single-topic lookup (router already matched the topic
        # name with high confidence) doesn't need per-chunk similarity
        # filtering — every section chunk for that topic is relevant, even if
        # its wording (e.g. TIME_COMPLEXITY) doesn't closely match the user's
        # phrasing. Thresholding here only causes false negatives.
        if bypass_threshold_if_single_topic and topic_filter and len(topic_filter) == 1:
            similarity_threshold = -1.0  # effectively disables the filter
            initial_k = max(initial_k, 10)  # make sure all sections fit in the pool

        query_embedding = self.embedder.encode([query]).tolist()

        where_clause = None
        if topic_filter:
            if len(topic_filter) == 1:
                where_clause = {"topic": topic_filter[0]}
            else:
                where_clause = {"topic": {"$in": topic_filter}}

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=initial_k,
            where=where_clause,
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        candidates = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            similarity = self._distance_to_similarity(dist)
            candidates.append({"text": doc, "metadata": meta, "similarity": similarity})

        # Similarity threshold filter
        filtered = [c for c in candidates if c["similarity"] >= similarity_threshold]

        logger.info(
            "Query=%r | candidates=%d | passed_threshold=%d | threshold=%.2f",
            query,
            len(candidates),
            len(filtered),
            similarity_threshold,
        )

        # Top-K after filtering (candidates already come back sorted by
        # distance/similarity from ChromaDB, but sort defensively)
        filtered.sort(key=lambda c: c["similarity"], reverse=True)
        return filtered[:top_k]

    def retrieve_topics(self, topics: list, top_k_per_topic: int = None) -> dict:
        """
        Convenience method for the comparison agent: retrieve top chunks
        per topic rather than pooled across all topics.

        Returns: {topic_name: [chunk, chunk, ...]}
        """
        top_k_per_topic = top_k_per_topic or config.TOP_K
        result = {}
        for topic in topics:
            result[topic] = self.retrieve(
                query=topic,
                top_k=top_k_per_topic,
                topic_filter=[topic],
            )
        return result


_retriever_singleton = None


def get_retriever() -> Retriever:
    """Module-level singleton accessor so the embedding model loads once."""
    global _retriever_singleton
    if _retriever_singleton is None:
        _retriever_singleton = Retriever()
    return _retriever_singleton
