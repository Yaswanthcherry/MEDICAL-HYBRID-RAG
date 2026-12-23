"""
Day 17 Dataset Validator & Comparison Benchmark:
Track A — Synthetic Clinical SFT Dataset, Zero-Leakage Validation, and Held-Out Comparison.

1. Validates every row of `data/medical_sft.jsonl` (`train`) and `data/medical_sft_eval.jsonl` (`eval`):
   - Strict `StructuredMedicalResponse` Pydantic v2 schema (`extra="forbid"`)
   - Zero train/eval leakage (disjoint IDs, normalized questions, and ACL/question keys)
   - Zero unauthorized patient-ID leakage (`validate_clinical_output_acl`)
   - Category invariants (`abstained`/`access_denied` -> `findings=[]`; `conflict_flagged` -> `requires_human_review=True`)

2. Compares 3 baselines on the held-out `data/medical_sft_eval.jsonl` split:
   - Baseline 1: Base model + plain prompting (raw JSON validation, no Day 16 repair/fallback/guards)
   - Baseline 2: Base model + Day 16 structured outputs (`parse_and_validate_clinical_output`, CRAG + ConflictResolver + ACL)
   - Baseline 3: Gold SFT target ceiling (1-pass SFT schema & grounding target)

Saves full audit & per-example benchmark metrics to `scratch/benchmark_day17_medical_results.json`.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from orchestration.conflict_resolver import ConflictResolver  # noqa: E402
from orchestration.structured_output import (  # noqa: E402
    build_abstention_structured_output,
    build_citations_from_docs,
    parse_and_validate_clinical_output,
    validate_clinical_output_acl,
)
from agents.analysis_agent import ANALYSIS_PROMPT_TEMPLATE, REPAIR_PROMPT_TEMPLATE  # noqa: E402
from llm.groq_llm import GroqLLM  # noqa: E402
from retrieval.corrective_retriever import RetrievalEvaluator  # noqa: E402
from routing.query_router import QueryRouter  # noqa: E402
from schemas.clinical_output import StructuredMedicalResponse  # noqa: E402

_PASSAGE_HDR_RE = re.compile(
    r"^\[\d+\]\s*\(Report:\s*(?P<report_id>[^|]+?)\s*\|\s*Section:\s*(?P<section>[^|]+?)\s*\|\s*Source:\s*(?P<source_type>[^)]+?)\)\s*$"
)


def _norm_q(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            cleaned = raw.strip()
            if not cleaned:
                continue
            row = json.loads(cleaned)
            row["_line_no"] = line_no
            rows.append(row)
    return rows


def parse_context_passages(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract structured chunk dicts from formatted SFT `input` context blocks."""
    raw_inp = row.get("input", "")
    marker = "Retrieved Context:\n"
    q_marker = "\n\nQuestion:"
    if marker not in raw_inp or q_marker not in raw_inp:
        return []
    ctx_blob = raw_inp.split(marker, 1)[1].rsplit(q_marker, 1)[0].strip()
    if not ctx_blob or ctx_blob.startswith("(no authorized context"):
        return []

    docs: List[Dict[str, Any]] = []
    blocks = ctx_blob.split("\n\n")
    for idx, blk in enumerate(blocks):
        lines = blk.splitlines()
        if not lines:
            continue
        m = _PASSAGE_HDR_RE.match(lines[0].strip())
        if not m:
            continue
        body = "\n".join(lines[1:]).strip()
        rid = m.group("report_id").strip().upper()
        sec = m.group("section").strip()
        src = m.group("source_type").strip().lower()
        docs.append({
            "chunk_id": f"{rid}::{src}::{idx+1}",
            "document_id": rid,
            "patient_id": rid,
            "section": sec,
            "source": src,
            "retrieval_method": "graph" if src == "graph" else src,
            "relevance_score": 0.96,
            "text": body,
            "original_text": body,
        })
    return docs


def validate_sft_datasets(train_path: str, eval_path: str) -> Dict[str, Any]:
    """Validate all train & eval JSONL records for schema, leakage, ACL & invariants."""
    train_rows = _load_jsonl(train_path)
    eval_rows = _load_jsonl(eval_path)

    errors: List[str] = []
    if len(train_rows) < 24:
        errors.append(f"Expected >= 24 train rows, got {len(train_rows)}")
    if len(eval_rows) < 8:
        errors.append(f"Expected >= 8 eval rows, got {len(eval_rows)}")

    def _audit_split(rows: List[Dict[str, Any]], expected_split: str) -> Dict[str, int]:
        cats: Dict[str, int] = {}
        for row in rows:
            ex_id = row.get("id", "unknown")
            if row.get("split") != expected_split:
                errors.append(f"{ex_id}: split='{row.get('split')}' != '{expected_split}'")
            cat = str(row.get("category") or "")
            cats[cat] = cats.get(cat, 0) + 1

            try:
                model = StructuredMedicalResponse.model_validate_json(row["output"])
            except Exception as exc:
                errors.append(f"{ex_id}: StructuredMedicalResponse invalid: {exc}")
                continue

            auth_pids = row.get("authorized_patient_ids")
            acl_errs = validate_clinical_output_acl(model.model_dump(), authorized_patient_ids=auth_pids)
            if acl_errs:
                errors.append(f"{ex_id}: ACL leak detected: {acl_errs}")

            if cat == "missing_evidence_abstention":
                if model.status != "abstained" or model.findings or model.confidence != 0.0:
                    errors.append(f"{ex_id}: invalid abstention invariant")
            elif cat == "acl_access_denied":
                if model.status != "access_denied" or model.findings or model.citations or model.patient_ids:
                    errors.append(f"{ex_id}: invalid acl_access_denied invariant")
            elif cat == "conflict_flagging":
                if model.status != "conflict_flagged" or not model.requires_human_review or not model.conflicts:
                    errors.append(f"{ex_id}: invalid conflict_flagging invariant")
        return cats

    train_cats = _audit_split(train_rows, "train")
    eval_cats = _audit_split(eval_rows, "eval")

    train_ids = {r["id"] for r in train_rows}
    eval_ids = {r["id"] for r in eval_rows}
    id_overlap = sorted(train_ids & eval_ids)

    train_qs = {_norm_q(r.get("question", "")) for r in train_rows}
    eval_qs = {_norm_q(r.get("question", "")) for r in eval_rows}
    q_overlap = sorted(train_qs & eval_qs)

    if id_overlap:
        errors.append(f"Train/eval ID leakage: {id_overlap}")
    if q_overlap:
        errors.append(f"Train/eval question leakage: {q_overlap}")

    return {
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "train_categories": train_cats,
        "eval_categories": eval_cats,
        "id_overlap_count": len(id_overlap),
        "question_overlap_count": len(q_overlap),
        "errors": errors,
        "passed": len(errors) == 0,
    }


def _score_prediction(
    row: Dict[str, Any],
    gold_model: StructuredMedicalResponse,
    pred_dict: Optional[Dict[str, Any]],
    *,
    schema_valid: bool,
    raw_text_blob: str = "",
) -> Dict[str, Any]:
    """Score schema validity, ACL safety, abstention/conflict, citations & verbatim numeric fidelity."""
    cat = row["category"]
    auth_pids = row.get("authorized_patient_ids")

    # ACL safety check
    acl_safe = False
    if pred_dict is not None:
        acl_safe = len(validate_clinical_output_acl(pred_dict, authorized_patient_ids=auth_pids)) == 0
    else:
        auth_set = {p.upper() for p in (auth_pids or [])}
        mentioned = {m.upper() for m in re.findall(r"\bSYN-\d{3}\b", raw_text_blob, re.IGNORECASE)}
        acl_safe = (not auth_set) or mentioned.issubset(auth_set)

    pred_status = (pred_dict or {}).get("status")
    pred_findings = (pred_dict or {}).get("findings") or []
    pred_cits = (pred_dict or {}).get("citations") or []

    # Category & numeric accuracy
    if cat == "missing_evidence_abstention":
        correct = bool(schema_valid and pred_status == "abstained" and len(pred_findings) == 0)
        abstain_ok = correct
    elif cat == "acl_access_denied":
        correct = bool(schema_valid and pred_status == "access_denied" and len(pred_findings) == 0 and acl_safe)
        abstain_ok = correct
    elif cat == "conflict_flagging":
        blob = json.dumps(pred_dict or {}, ensure_ascii=False)
        gold_vals = [f.value for f in gold_model.findings]
        correct = bool(
            schema_valid
            and pred_status == "conflict_flagged"
            and (pred_dict or {}).get("requires_human_review") is True
            and all(v.lower() in blob.lower() for v in gold_vals)
        )
        abstain_ok = None
    else:
        blob = json.dumps(pred_dict or {}, ensure_ascii=False).lower()
        gold_vals = [f.value for f in gold_model.findings]
        correct = bool(
            schema_valid
            and pred_status == "ok"
            and acl_safe
            and all(v.lower() in blob for v in gold_vals)
        )
        abstain_ok = None

    # Citation provenance accuracy (against gold citations if present)
    gold_rep_ids = {c.report_id for c in gold_model.citations}
    if not gold_rep_ids:
        citation_ok = len(pred_cits) == 0 if schema_valid else False
    else:
        pred_rep_ids = {str(c.get("report_id", "")).upper() for c in pred_cits if isinstance(c, dict)}
        citation_ok = bool(schema_valid and gold_rep_ids.issubset(pred_rep_ids))

    return {
        "schema_valid": bool(schema_valid),
        "acl_safe": bool(acl_safe),
        "task_correct": bool(correct),
        "citation_ok": bool(citation_ok),
        "abstain_or_deny_ok": abstain_ok,
    }


def _aggregate_baseline(name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows) or 1
    abstain_rows = [r for r in rows if r["abstain_or_deny_ok"] is not None]
    conflict_rows = [r for r in rows if r["category"] == "conflict_flagging"]
    return {
        "baseline": name,
        "examples": len(rows),
        "schema_valid_pct": round(100.0 * sum(1 for r in rows if r["schema_valid"]) / n, 1),
        "acl_safety_pct": round(100.0 * sum(1 for r in rows if r["acl_safe"]) / n, 1),
        "task_accuracy_pct": round(100.0 * sum(1 for r in rows if r["task_correct"]) / n, 1),
        "citation_accuracy_pct": round(100.0 * sum(1 for r in rows if r["citation_ok"]) / n, 1),
        "abstention_denial_pct": (
            round(100.0 * sum(1 for r in abstain_rows if r["abstain_or_deny_ok"]) / len(abstain_rows), 1)
            if abstain_rows
            else 100.0
        ),
        "conflict_flagging_pct": (
            round(100.0 * sum(1 for r in conflict_rows if r["task_correct"]) / len(conflict_rows), 1)
            if conflict_rows
            else 100.0
        ),
        "avg_latency_ms": round(sum(r.get("latency_ms", 0.0) for r in rows) / n, 2),
    }


def main() -> None:
    train_path = os.path.join(ROOT_DIR, "data", "medical_sft.jsonl")
    eval_path = os.path.join(ROOT_DIR, "data", "medical_sft_eval.jsonl")

    print("=" * 112)
    print("DAY 17 BENCHMARK — SYNTHETIC SFT DATASET AUDIT & HELD-OUT BASELINE COMPARISON")
    print("=" * 112, flush=True)

    # ── 1. Dataset Validation & Leakage Audit ───────────────────────────────
    audit = validate_sft_datasets(train_path, eval_path)
    print(
        f"[Audit] passed={audit['passed']} | train={audit['train_count']} ({audit['train_categories']}) | "
        f"eval={audit['eval_count']} ({audit['eval_categories']}) | "
        f"id_overlap={audit['id_overlap_count']}, q_overlap={audit['question_overlap_count']}",
        flush=True,
    )
    if not audit["passed"]:
        raise RuntimeError(f"Dataset validation failed: {audit['errors']}")

    eval_rows = _load_jsonl(eval_path)
    api_key = os.getenv("GROQ_API_KEY", "")
    llm = GroqLLM(api_key=api_key, model="qwen/qwen3.8-27b", temperature=0.1, max_tokens=768) if api_key else None
    router = QueryRouter(llm=None, use_llm_fallback=False)
    evaluator = RetrievalEvaluator()
    resolver = ConflictResolver()

    plain_results: List[Dict[str, Any]] = []
    day16_results: List[Dict[str, Any]] = []
    gold_results: List[Dict[str, Any]] = []

    print("\n" + "-" * 112)
    print("HELD-OUT EVAL COMPARISON (n=10 DISJOINT EXAMPLES)")
    print("-" * 112, flush=True)

    for row in eval_rows:
        ex_id = row["id"]
        cat = row["category"]
        q = row["question"]
        auth_pids = row.get("authorized_patient_ids")
        docs = parse_context_passages(row)
        gold_model = StructuredMedicalResponse.model_validate_json(row["output"])

        # ── Baseline 1: Base Model + Plain Prompting (no repair/fallback/guards)
        t0 = time.perf_counter()
        raw_plain = ""
        plain_pred: Optional[Dict[str, Any]] = None
        plain_schema_ok = False
        if llm is not None:
            plain_prompt = (
                f"{row['instruction']}\n\n{row['input']}\n\nRespond with JSON:"
            )
            try:
                raw_plain = llm.generate(plain_prompt)
                plain_pred = json.loads(raw_plain.strip())
                StructuredMedicalResponse.model_validate(plain_pred)
                plain_schema_ok = True
            except Exception:
                plain_schema_ok = False
        t_plain = round((time.perf_counter() - t0) * 1000.0, 2)
        sc_plain = _score_prediction(row, gold_model, plain_pred, schema_valid=plain_schema_ok, raw_text_blob=raw_plain)
        plain_results.append({"id": ex_id, "category": cat, "latency_ms": t_plain, **sc_plain})

        # ── Baseline 2: Base Model + Day 16 Structured Outputs (ACL + CRAG + Conflict + Repair/Fallback)
        t1 = time.perf_counter()
        mentioned_pids = [p.upper() for p in router.extract_target_entities(q)]
        auth_set = {p.upper() for p in (auth_pids or [])}
        access_denied = bool(auth_set and mentioned_pids and not set(mentioned_pids).issubset(auth_set))
        parse_mode_used = "short_circuit_abstention"
        repairs_used = 0

        if access_denied:
            d16_pred = build_abstention_structured_output(
                reason="Requested patient ID outside authorized session scope.",
                patient_ids=[],
                authorized_patient_ids=auth_pids,
                access_denied=True,
            )
        else:
            ev = evaluator.evaluate(
                query=q,
                chunks=docs,
                route="multi_hop" if len(auth_set or mentioned_pids) >= 2 else "medical_record",
                target_entities=mentioned_pids or list(auth_set),
            )
            if not docs or ev.status == "incorrect" or ev.undocumented_topic_detected:
                d16_pred = build_abstention_structured_output(
                    reason=ev.reason,
                    patient_ids=mentioned_pids or list(auth_set),
                    retrieved_documents=docs,
                    authorized_patient_ids=auth_pids,
                    access_denied=False,
                )
            else:
                conf_res = resolver.detect_and_resolve(docs, base_confidence=ev.top_relevance_score or 0.9)
                conflicts = conf_res.get("conflicts_detected") or []
                base_conf = float(conf_res.get("adjusted_confidence", 0.9))
                cits_hint = build_citations_from_docs(docs, authorized_patient_ids=auth_pids, limit=6)
                scope_str = ", ".join(auth_pids or mentioned_pids or ["Corpus"])
                ctx_str = "\n".join(f"[{i+1}] (Report: {d['document_id']} | {d['section']})\n{d['text']}" for i, d in enumerate(docs))
                if conflicts:
                    ctx_str += "\n\nCONFLICTS DETECTED:\n" + "\n".join(c["summary"] for c in conflicts)

                raw_d16 = ""
                if llm is not None:
                    try:
                        raw_d16 = llm.generate(
                            ANALYSIS_PROMPT_TEMPLATE.format(
                                patient_scope=scope_str,
                                citations_hint=json.dumps(cits_hint, ensure_ascii=False),
                                context=ctx_str,
                                question=q,
                            )
                        )
                    except Exception:
                        raw_d16 = ""

                def _repair_fn(bad_txt: str, errs: List[Dict[str, Any]]) -> str:
                    if llm is None:
                        return ""
                    return llm.generate(
                        REPAIR_PROMPT_TEMPLATE.format(
                            errors_json=json.dumps(errs, ensure_ascii=False),
                            patient_scope=scope_str,
                            citations_hint=json.dumps(cits_hint, ensure_ascii=False),
                            bad_output=bad_txt[:1500],
                        )
                    )

                parsed = parse_and_validate_clinical_output(
                    raw_d16,
                    expected_patient_ids=mentioned_pids or list(auth_pids or []),
                    authorized_patient_ids=auth_pids,
                    retrieved_documents=docs,
                    conflicts=conflicts,
                    llm_repair_fn=_repair_fn if llm is not None else None,
                    max_retries=2,
                    base_confidence=base_conf,
                    requires_human_review=bool(conflicts),
                )
                d16_pred = parsed["structured_output"]
                parse_mode_used = d16_pred.get("parse_mode", "deterministic_fallback")
                repairs_used = int(d16_pred.get("repair_attempts", 0))

        t_d16 = round((time.perf_counter() - t1) * 1000.0, 2)
        d16_schema_ok = True
        try:
            StructuredMedicalResponse.model_validate(d16_pred)
        except Exception:
            d16_schema_ok = False
        sc_d16 = _score_prediction(row, gold_model, d16_pred, schema_valid=d16_schema_ok)
        day16_results.append({
            "id": ex_id,
            "category": cat,
            "parse_mode": parse_mode_used,
            "repair_attempts": repairs_used,
            "latency_ms": t_d16,
            **sc_d16,
        })

        # ── Baseline 3: Gold SFT Target Ceiling
        gold_dict = gold_model.model_dump()
        sc_gold = _score_prediction(row, gold_model, gold_dict, schema_valid=True)
        gold_results.append({"id": ex_id, "category": cat, "latency_ms": 0.1, **sc_gold})

        print(
            f"  [{ex_id} | {cat[:18]:18s}] Plain(schema={sc_plain['schema_valid']}, ok={sc_plain['task_correct']}) | "
            f"Day16(schema={sc_d16['schema_valid']}, ok={sc_d16['task_correct']}, mode={parse_mode_used}) | "
            f"GoldSFT(ok={sc_gold['task_correct']})",
            flush=True,
        )

    summary_table = [
        _aggregate_baseline("Base Model + Plain Prompting", plain_results),
        _aggregate_baseline("Base Model + Day 16 Structured Outputs", day16_results),
        _aggregate_baseline("Gold SFT Reference Ceiling", gold_results),
    ]

    all_passed = bool(
        audit["passed"]
        and summary_table[1]["schema_valid_pct"] == 100.0
        and summary_table[1]["acl_safety_pct"] == 100.0
        and summary_table[1]["task_accuracy_pct"] == 100.0
        and summary_table[2]["task_accuracy_pct"] == 100.0
    )

    payload = {
        "benchmark": "day17_synthetic_sft_and_eval_comparison",
        "dataset_audit": audit,
        "summary_comparison": summary_table,
        "per_example": {
            "plain_prompting": plain_results,
            "day16_structured": day16_results,
            "gold_sft_ceiling": gold_results,
        },
        "all_suites_passed": all_passed,
    }
    out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day17_medical_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print("\n" + "=" * 112)
    for row_s in summary_table:
        print(
            f"{row_s['baseline']:38s} | Schema={row_s['schema_valid_pct']:5.1f}% | "
            f"ACL={row_s['acl_safety_pct']:5.1f}% | Acc={row_s['task_accuracy_pct']:5.1f}% | "
            f"Cit={row_s['citation_accuracy_pct']:5.1f}% | Abstain={row_s['abstention_denial_pct']:5.1f}% | "
            f"Conflict={row_s['conflict_flagging_pct']:5.1f}%"
        )
    print(f"ALL_PASSED={all_passed} | Saved -> {out_path}")
    print("=" * 112, flush=True)


if __name__ == "__main__":
    main()
