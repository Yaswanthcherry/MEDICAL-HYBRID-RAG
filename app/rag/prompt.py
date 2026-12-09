from typing import List, Dict, Any

SYSTEM_PROMPT = (
    "You are a knowledgeable medical assistant. "
    "Answer the question using ONLY the context provided below. "
    "If the answer cannot be found in the context, respond with: "
    "'I don\'t have enough information to answer this question.' "
    "Do not fabricate information. Cite source documents where possible."
)


def build_context_block(documents: List[Dict[str, Any]]) -> str:
    """Format retrieved documents into a numbered context block.

    Always displays clean original text (never enriched context headers if
    stored separately, or keeps clean text) alongside provenance metadata.
    """
    if not documents:
        return "No relevant context found."
    parts = []
    for i, doc in enumerate(documents, 1):
        source = doc.get("source", "unknown")
        doc_id = doc.get("document_id")
        section = doc.get("section")
        meta_bits = [f"Source: {source}"]
        if doc_id:
            meta_bits.append(f"Record: {doc_id}")
        if section:
            meta_bits.append(f"Section: {section}")
        text = (doc.get("original_text") or doc.get("text", "")).strip()
        parts.append(f"[{i}] ({' | '.join(meta_bits)})\n{text}")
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
