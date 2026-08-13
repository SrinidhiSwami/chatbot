"""
Prompt builders.

Every prompt follows this fixed order:

    System Prompt
    -> Retrieved Context
    -> Relevant mem0 Context
    -> Recent Conversation History
    -> Current User Question

One builder per route type, so each route's prompt shape can evolve
independently:

    build_single_prompt()
    build_comparison_prompt()
    build_followup_prompt()
    build_direct_prompt()
    build_reject_prompt()

These builders only assemble strings — they never call the LLM themselves
(see llm/generate.py for that).
"""

SYSTEM_PROMPT = (
    "You are a patient, precise Data Structures and Algorithms (DSA) tutor. "
    "Answer using the retrieved context as your primary source of truth for explanations, complexity, and examples."
    "If the user asks for code, you may write a clean, correct implementation in the requested language, consistent with the algorithm described in the context."
    "If language not specified, use python as the primary language."
    "Always include the time and space complexities wherever possible."
    "If the retrieved context does not contain enough information to answer "
    "confidently, say so explicitly rather than guessing or inventing details. "
    "Explain concepts clearly, use the time/space complexity and examples given "
    "when relevant, and adapt your explanation style to any user preferences "
    "provided in the memory context."
)


# ---------------------------------------------------------------------------
# Shared formatting helpers
# ---------------------------------------------------------------------------

def _format_chunks(chunks: list, heading: str = None) -> str:
    if not chunks:
        return ""
    lines = []
    if heading:
        lines.append(f"### {heading}")
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        section = meta.get("section", "")
        topic = meta.get("topic", "")
        lines.append(f"[{topic} - {section}]\n{chunk.get('text', '')}")
    return "\n\n".join(lines)


def _format_mem0_context(mem0_context) -> str:
    if not mem0_context:
        return ""
    if isinstance(mem0_context, str):
        body = mem0_context
    else:
        # list of preference strings/facts returned by memory/mem0_client.py
        body = "\n".join(f"- {item}" for item in mem0_context)
    return f"### User Preferences / Memory\n{body}"


def _format_history(recent_messages: list) -> str:
    if not recent_messages:
        return ""
    lines = ["### Recent Conversation"]
    for message in recent_messages:
        role = message.get("role", "user").capitalize()
        content = message.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _assemble(*sections: str) -> str:
    """Joins non-empty sections with blank lines, preserving fixed order."""
    return "\n\n".join(s for s in sections if s)


# ---------------------------------------------------------------------------
# Per-route builders
# ---------------------------------------------------------------------------

def build_single_prompt(
    chunks: list,
    mem0_context=None,
    recent_history: list = None,
    query: str = "",
) -> str:
    """Single-topic route, e.g. 'Explain Merge Sort'."""
    retrieved = _format_chunks(chunks, heading="Retrieved Context")
    mem0_section = _format_mem0_context(mem0_context)
    history_section = _format_history(recent_history)
    question_section = f"### Current Question\n{query}"

    return _assemble(
        SYSTEM_PROMPT, retrieved, mem0_section, history_section, question_section
    )


def build_comparison_prompt(
    comparison_context: dict,
    mem0_context=None,
    recent_history: list = None,
    query: str = "",
) -> str:
    """Comparison route, e.g. 'Difference between BFS and DFS'."""
    retrieved_sections = []
    for topic, chunks in comparison_context.items():
        retrieved_sections.append(_format_chunks(chunks, heading=f"Retrieved Context: {topic}"))
    retrieved = "\n\n".join(s for s in retrieved_sections if s)

    mem0_section = _format_mem0_context(mem0_context)
    history_section = _format_history(recent_history)
    question_section = f"### Current Question\n{query}"

    instruction = (
        "Compare the topics above directly: highlight the key differences in "
        "definition, time/space complexity, and when to use each."
    )

    return _assemble(
        SYSTEM_PROMPT, instruction, retrieved, mem0_section, history_section, question_section
    )


def build_followup_prompt(
    followup_context: dict,
    mem0_context=None,
    recent_history: list = None,
    query: str = "",
) -> str:
    """
    Follow-up route, e.g. 'Can you explain that again?'. Reuses recent
    conversation as primary context; only includes `additional_chunks` if
    the follow-up agent decided a fresh retrieval was necessary.
    """
    additional_chunks = followup_context.get("additional_chunks", [])
    retrieved = _format_chunks(additional_chunks, heading="Additional Retrieved Context")

    mem0_section = _format_mem0_context(mem0_context)
    # Prefer the followup_context's own recent_messages if the caller didn't
    # pass a separate recent_history override.
    history_section = _format_history(
        recent_history or followup_context.get("recent_messages", [])
    )
    question_section = f"### Current Question\n{query}"

    instruction = (
        "This is a follow-up question. Use the recent conversation above to "
        "understand what the user is referring to before answering."
    )

    WORKED_EXAMPLE_INSTRUCTION = (
        "If the user provides their own concrete data (a list, array, or set of "
        "numbers) and asks you to apply a search/sort/algorithm to it, walk "
        "through the exact steps of the algorithm from the retrieved context "
        "on their data. Do not substitute a different algorithm than the one "
        "being discussed, even if their data doesn't perfectly fit it (e.g. "
        "note if the list isn't sorted, but still apply the same algorithm's "
        "logic unless the user explicitly asks for a different one)."
    )

    return _assemble(
        SYSTEM_PROMPT, instruction, WORKED_EXAMPLE_INSTRUCTION, retrieved, mem0_section, history_section, question_section,
    )


def build_direct_prompt(
    mem0_context=None,
    recent_history: list = None,
    query: str = "",
) -> str:
    """
    Fallback builder for cases with no retrieved KB context at all (e.g. a
    general greeting, or a follow-up so light it needs no context beyond
    conversation history). Still follows the same section ordering, simply
    omitting the "Retrieved Context" section.
    """
    mem0_section = _format_mem0_context(mem0_context)
    history_section = _format_history(recent_history)
    question_section = f"### Current Question\n{query}"

    return _assemble(SYSTEM_PROMPT, mem0_section, history_section, question_section)


def build_reject_prompt(query: str = "") -> str:
    """
    Out-of-scope route, e.g. 'Who won the World Cup?'. Kept deliberately
    simple/static — no retrieved context, no memory, no history — since the
    goal is just a polite, on-brand refusal, not a reasoned answer.
    """
    instruction = (
        "The user's question is outside the scope of this DSA tutor "
        "(it isn't a data structures / algorithms question, or the knowledge "
        "base has no relevant information). Politely explain that you can "
        "only help with Data Structures and Algorithms topics, and invite "
        "them to ask a DSA-related question instead. Keep it brief and friendly."
    )
    question_section = f"### User's Message\n{query}"

    return _assemble(SYSTEM_PROMPT, instruction, question_section)
