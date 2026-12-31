import hashlib
from typing import Any, Dict, List, Optional, Tuple

from security.adversarial_guard import sanitize_retrieved_documents

SYSTEM_PROMPT = (
    "You are a knowledgeable medical assistant. "
    "Answer the question using ONLY the context provided below. "
    "If the answer cannot be found in the context, respond with: "
    "'I don\'t have enough information to answer this question.' "
    "Do not fabricate information. Cite source documents where possible."
)


def select_context_chunks(
    documents: List[Dict[str, Any]],
    *,
    max_context_chars: Optional[int] = None,
    min_score: Optional[float] = None,
    score_dropoff: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deduplicate retrieved chunks and bound context by score floor/dropoff and char budget."""
    if not documents:
        return [], {
            "input_chunks": 0,
            "selected_chunks": 0,
            "dropped_low_score": 0,
            "dropped_budget": 0,
            "context_chars": 0,
        }

    # Deduplicate by chunk_id / normalized text hash preserving order
    deduped: List[Dict[str, Any]] = []
    seen_keys = set()
    for d in documents:
        txt = (d.get("original_text") or d.get("text", "")).strip()
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        key = (str(d.get("chunk_id") or ""), h)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(d)

    scores = [float(d.get("relevance_score")) for d in deduped if d.get("relevance_score") is not None]
    top_score = max(scores) if scores else None

    score_kept: List[Dict[str, Any]] = []
    dropped_low = 0
    for idx, d in enumerate(deduped):
        sc_raw = d.get("relevance_score")
        if sc_raw is None:
            score_kept.append(d)
            continue
        sc = float(sc_raw)
        if min_score is not None and sc < min_score:
            dropped_low += 1
            continue
        if (
            idx > 0
            and score_dropoff is not None
            and top_score is not None
            and sc < (top_score - score_dropoff)
        ):
            dropped_low += 1
            continue
        score_kept.append(d)

    if max_context_chars is None:
        total_chars = sum(len((d.get("original_text") or d.get("text", "")).strip()) for d in score_kept)
        return score_kept, {
            "input_chunks": len(documents),
            "selected_chunks": len(score_kept),
            "dropped_low_score": dropped_low,
            "dropped_budget": 0,
            "context_chars": total_chars,
        }

    budget_kept: List[Dict[str, Any]] = []
    dropped_budget = 0
    used_chars = 0
    budget = max(200, int(max_context_chars))
    for idx, d in enumerate(score_kept):
        txt = (d.get("original_text") or d.get("text", "")).strip()
        chunk_len = len(txt)
        if idx > 0 and (used_chars + chunk_len) > budget:
            dropped_budget += 1
            continue
        if idx == 0 and chunk_len > budget:
            trimmed = dict(d)
            trimmed["original_text"] = txt[:budget]
            trimmed["text"] = txt[:budget]
            budget_kept.append(trimmed)
            used_chars += len(trimmed["text"])
            continue
        budget_kept.append(d)
        used_chars += chunk_len

    return budget_kept, {
        "input_chunks": len(documents),
        "selected_chunks": len(budget_kept),
        "dropped_low_score": dropped_low,
        "dropped_budget": dropped_budget,
        "context_chars": used_chars,
    }


def build_context_block(
    documents: List[Dict[str, Any]],
    *,
    max_context_chars: Optional[int] = None,
    min_score: Optional[float] = None,
    score_dropoff: Optional[float] = None,
) -> str:
    """Format retrieved documents into a numbered context block.

    Sanitizes indirect prompt-injection directives out of retrieved passages
    before prompt assembly while keeping legitimate clinical values intact.
    """
    if not documents:
        return "No relevant context found."
    bounded_docs, _ = select_context_chunks(
        documents,
        max_context_chars=max_context_chars,
        min_score=min_score,
        score_dropoff=score_dropoff,
    )
    if not bounded_docs:
        return "No relevant context found."
    safe_docs, _ = sanitize_retrieved_documents(bounded_docs)
    parts = []
    for i, doc in enumerate(safe_docs, 1):
        source = doc.get("source", "unknown")
        doc_id = doc.get("report_id") or doc.get("document_id")
        doc_type = doc.get("document_type")
        report_date = doc.get("report_date")
        section = doc.get("section")
        meta_bits = [f"Source: {source}"]
        if doc_id:
            meta_bits.append(f"Record: {doc_id}")
        if doc_type:
            meta_bits.append(f"Type: {doc_type}")
        if report_date:
            meta_bits.append(f"Date: {report_date}")
        if section:
            meta_bits.append(f"Section: {section}")
        text = (doc.get("original_text") or doc.get("text", "")).strip()
        parts.append(f"[{i}] ({' | '.join(meta_bits)})\n{text}")
    return "\n\n".join(parts)


def build_messages(
    query: str,
    documents: List[Dict[str, Any]],
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_context_chars: Optional[int] = None,
    min_score: Optional[float] = None,
    score_dropoff: Optional[float] = None,
) -> Tuple[str, str]:
    """Return KV-prefix-friendly `(system_prompt, user_prompt)` keeping static instructions first."""
    context = build_context_block(
        documents,
        max_context_chars=max_context_chars,
        min_score=min_score,
        score_dropoff=score_dropoff,
    )
    user_prompt = (
        f"=== CONTEXT ===\n{context}\n\n"
        f"=== QUESTION ===\n{query}\n\n"
        "=== ANSWER ==="
    )
    return system_prompt, user_prompt


def build_prompt(
    query: str,
    documents: List[Dict[str, Any]],
    *,
    max_context_chars: Optional[int] = None,
    min_score: Optional[float] = None,
    score_dropoff: Optional[float] = None,
) -> str:
    """Construct the full prompt to send to the LLM."""
    sys_p, usr_p = build_messages(
        query,
        documents,
        system_prompt=SYSTEM_PROMPT,
        max_context_chars=max_context_chars,
        min_score=min_score,
        score_dropoff=score_dropoff,
    )
    return f"{sys_p}\n\n{usr_p}"
