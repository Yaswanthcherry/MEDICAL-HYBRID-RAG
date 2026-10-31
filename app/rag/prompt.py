from typing import List, Dict, Any

SYSTEM_PROMPT = (
    "You are a knowledgeable medical assistant. "
    "Answer the question using ONLY the context provided below. "
    "If the answer cannot be found in the context, respond with: "
    "'I don\'t have enough information to answer this question.' "
    "Do not fabricate information. Cite source documents where possible."
)


def build_context_block(documents: List[Dict[str, Any]]) -> str:
    """Format retrieved documents into a numbered context block."""
    if not documents:
        return "No relevant context found."
    parts = []
    for i, doc in enumerate(documents, 1):
        source = doc.get("source", "unknown")
        text = doc.get("text", "").strip()
        parts.append(f"[{i}] (Source: {source})\n{text}")
    return "\n\n".join(parts)


def build_prompt(query: str, documents: List[Dict[str, Any]]) -> str:
    """Construct the full prompt to send to the LLM."""
    context = build_context_block(documents)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"=== CONTEXT ===\n{context}\n\n"
        f"=== QUESTION ===\n{query}\n\n"
        "=== ANSWER ==="
    )
