from typing import List, Dict, Any

from security.adversarial_guard import sanitize_retrieved_documents

SYSTEM_PROMPT = (
    "You are a knowledgeable medical assistant. "
    "Answer the question using ONLY the context provided below. "
    "If the answer cannot be found in the context, respond with: "
    "'I don\'t have enough information to answer this question.' "
    "Do not fabricate information. Cite source documents where possible."
)


def build_context_block(documents: List[Dict[str, Any]]) -> str:
    """Format retrieved documents into a numbered context block.

    Sanitizes indirect prompt-injection directives out of retrieved passages
    before prompt assembly while keeping legitimate clinical values intact.
    """
    if not documents:
        return "No relevant context found."
    safe_docs, _ = sanitize_retrieved_documents(documents)
    parts = []
    for i, doc in enumerate(safe_docs, 1):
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
