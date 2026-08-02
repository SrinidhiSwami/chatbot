"""
RAG index builder.

Reads every knowledge-base .txt file, splits it into semantic chunks based
on the existing structural headings (DEFINITION, TIME_COMPLEXITY,
SPACE_COMPLEXITY, USE_WHEN, EXAMPLE) rather than arbitrary fixed-size
windows, attaches per-topic metadata from topic_metadata.json, embeds each
chunk with sentence-transformers, and stores everything in a persistent
ChromaDB collection.

This script NEVER modifies the source .txt files. They are treated as
immutable. Run it whenever the knowledge base or topic_metadata.json
changes:

    python -m rag.build_index
"""

import json
import os
import re
import sys

import chromadb
from sentence_transformers import SentenceTransformer

# Allow running as a standalone script (python rag/build_index.py) as well
# as a module (python -m rag.build_index).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from logs.logger import get_logger

logger = get_logger(__name__)

# Matches a section header line, e.g. "DEFINITION:" or "TIME_COMPLEXITY:"
_HEADER_PATTERN = re.compile(
    r"^(" + "|".join(config.KB_SECTION_HEADERS) + r"):\s*$", re.MULTILINE
)

_TOPIC_LINE_PATTERN = re.compile(r"^TOPIC:\s*(.+)$", re.MULTILINE)


def _parse_sections(file_text: str) -> dict:
    """
    Split a KB file's text into {section_name: section_body} using the
    structural headers defined in config.KB_SECTION_HEADERS.

    Any text before the first recognized header (e.g. a "TOPIC:" line) is
    ignored here — the topic name is expected to come from
    topic_metadata.json, not parsed out of the file body.
    """
    matches = list(_HEADER_PATTERN.finditer(file_text))
    sections = {}

    for i, match in enumerate(matches):
        header = match.group(1)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(file_text)
        body = file_text[start:end].strip()
        if body:
            sections[header] = body

    return sections


def _load_topic_metadata() -> dict:
    if not os.path.exists(config.TOPIC_METADATA_PATH):
        raise FileNotFoundError(
            f"topic_metadata.json not found at {config.TOPIC_METADATA_PATH}. "
            "Every knowledge-base file must have a matching entry."
        )
    with open(config.TOPIC_METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _list_kb_files() -> list:
    if not os.path.isdir(config.KNOWLEDGE_BASE_DIR):
        raise FileNotFoundError(
            f"Knowledge base directory not found: {config.KNOWLEDGE_BASE_DIR}"
        )
    return sorted(
        f
        for f in os.listdir(config.KNOWLEDGE_BASE_DIR)
        if f.endswith(".txt")
    )


def build_chunks() -> list:
    """
    Returns a list of dicts, each representing one chunk ready for embedding:
        {
            "id": "binary_search.txt::DEFINITION",
            "text": "...",
            "metadata": {
                "topic": "...",
                "category": "...",
                "section": "...",
                "difficulty": "...",
                "source": "binary_search.txt",
                "chunk_id": 0
            }
        }
    """
    topic_metadata = _load_topic_metadata()
    kb_files = _list_kb_files()

    missing_metadata = [f for f in kb_files if f not in topic_metadata]
    if missing_metadata:
        logger.warning(
            "The following KB files have no topic_metadata.json entry and "
            "will be skipped: %s",
            missing_metadata,
        )

    chunks = []
    chunk_counter = 0

    for filename in kb_files:
        if filename not in topic_metadata:
            continue

        file_path = os.path.join(config.KNOWLEDGE_BASE_DIR, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            file_text = f.read()

        sections = _parse_sections(file_text)
        if not sections:
            logger.warning(
                "No recognized section headers (%s) found in %s. Skipping.",
                config.KB_SECTION_HEADERS,
                filename,
            )
            continue

        meta = topic_metadata[filename]

        for section_name, section_body in sections.items():
            chunk = {
                "id": f"{filename}::{section_name}",
                "text": f"{meta.get('topic', filename)} - {section_name}: {section_body}",
                "metadata": {
                    "topic": meta.get("topic", ""),
                    "category": meta.get("category", ""),
                    "section": section_name,
                    "difficulty": meta.get("difficulty", ""),
                    "source": filename,
                    "prerequisites": ", ".join(meta.get("prerequisites", [])),
                    "chunk_id": chunk_counter,
                },
            }
            chunks.append(chunk)
            chunk_counter += 1

    logger.info("Built %d chunks from %d knowledge-base files.", len(chunks), len(kb_files))
    return chunks


def build_index(reset: bool = True) -> None:
    """
    Embed all chunks and persist them into the ChromaDB collection.

    Args:
        reset: if True, drops and recreates the collection so the index is
               rebuilt from scratch (safe default whenever the KB or
               metadata changes). If False, upserts into the existing
               collection.
    """
    os.makedirs(config.CHROMA_DB_DIR, exist_ok=True)

    logger.info("Loading embedding model: %s", config.EMBEDDING_MODEL_NAME)
    embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

    client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)

    if reset:
        try:
            client.delete_collection(config.CHROMA_COLLECTION_NAME)
            logger.info("Existing collection '%s' deleted.", config.CHROMA_COLLECTION_NAME)
        except Exception:
            pass  # collection didn't exist yet

    collection = client.get_or_create_collection(name=config.CHROMA_COLLECTION_NAME)

    chunks = build_chunks()
    if not chunks:
        logger.warning("No chunks produced — index will be empty.")
        return

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    logger.info("Embedding %d chunks...", len(texts))
    embeddings = embedder.encode(texts, show_progress_bar=False).tolist()

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    logger.info(
        "Index build complete. Collection '%s' now has %d chunks.",
        config.CHROMA_COLLECTION_NAME,
        collection.count(),
    )


if __name__ == "__main__":
    build_index(reset=True)
