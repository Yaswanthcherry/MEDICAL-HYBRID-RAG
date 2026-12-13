"""
GraphRAG & Hybrid Graph Retriever (Day 9).

Detects relationship, ranking, comparison, and entity-centric medical queries,
runs targeted parameterized Cypher queries against Neo4j (or seamlessly falls
back to `scratch/medical_graph_snapshot.json` when Neo4j is unreachable), and
fuses Knowledge Graph triples with Hybrid Vector + BM25 + Reranker passages.
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from .build_graph import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_SNAPSHOT_PATH,
    build_medical_graph,
    load_graph_snapshot,
)
from .neo4j_connection import Neo4jConnection

_RECORD_ID_RE = re.compile(r"\bSYN-\d{3}\b", flags=re.IGNORECASE)

_PATIENT_NAME_ALIASES: Tuple[Tuple[str, str], ...] = (
    (r"\baarav(?:\s+mehta)?\b", "SYN-001"),
    (r"\bnila(?:\s+raman)?\b", "SYN-002"),
    (r"\bdev(?:\s+iyer)?\b", "SYN-003"),
)

_TEST_QUERY_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\bhba1c\b|\ba1c\b", "HbA1c"),
    (r"\blvef\b|\bejection\s+fraction\b|\bheart\s+pumping\b", "Echocardiogram"),
    (r"\bfasting\s+(?:plasma\s+)?glucose\b|\bglucose\b|\bsugar\b", "Fasting plasma glucose"),
    (r"\btotal\s+cholesterol\b", "Total cholesterol"),
    (r"\bldl\b", "LDL cholesterol"),
    (r"\bhdl\b", "HDL cholesterol"),
    (r"\btriglycerides\b", "Triglycerides"),
    (r"\bcholesterol\b|\blipid\b", "cholesterol"),
    (r"\bcreatinine\b|\bkidney\b|\brenal\b", "Creatinine"),
    (r"\begfr\b", "eGFR"),
    (r"\btroponin\b", "troponin"),
    (r"\bblood\s+pressure\b|\bbp\b", "Blood pressure"),
    (r"\boxygen\s+saturation\b|\bspo2\b|\boxygen\b", "Oxygen saturation"),
    (r"\bcrp\b|\binflammation\b", "CRP"),
    (r"\bwhite\s+blood\b|\bwbc\b", "White blood cell count"),
    (r"\bneutrophils\b", "Neutrophils"),
    (r"\bhemoglobin\b", "Hemoglobin"),
    (r"\bplatelets\b", "Platelets"),
    (r"\bbmi\b", "BMI"),
    (r"\bpulse\b|\bheart\s+rate\b", "Pulse"),
    (r"\btemperature\b", "Temperature"),
    (r"\becg\b|\bekg\b", "12-lead ECG"),
    (r"\bchest\s+x-ray\b|\bx-ray\b", "Chest X-ray"),
)

_HIGHEST_CUES = ("highest", "maximum", "max", "most elevated", "largest", "greatest", "top")
_LOWEST_CUES = ("lowest", "minimum", "min", "smallest", "least")
_COMPARISON_CUES = (
    "compare", "comparison", "versus", " vs ", "vs.", "difference",
    "between", "across", "all patients", "all three", "both patients",
)
_ORGANISM_CUES = ("organism", "bacteria", "sputum", "culture", "haemophilus", "isolated", "susceptible", "microbiology")
_MEDICATION_CUES = ("medication", "medications", "drug", "drugs", "takes", "taking", "prescribed", "atorvastatin", "amoxicillin", "paracetamol")
_FINDING_CUES = ("finding", "findings", "diagnosis", "diagnosed", "impression", "assessment", "pneumonia", "angina", "diabetes", "hypertension")
_ABSENT_TRAP_TERMS = ("angiography", "smoking", "allergy", "stress test", "ct chest", "diabetes diagnosis")


class GraphRetriever:
    """Executes parameterized Neo4j Cypher (or offline JSON snapshot) graph traversals."""

    def __init__(
        self,
        conn: Optional[Neo4jConnection] = None,
        snapshot_path: str = DEFAULT_SNAPSHOT_PATH,
        corpus_path: str = DEFAULT_CORPUS_PATH,
    ):
        self.conn = conn or Neo4jConnection()
        self.snapshot_path = snapshot_path
        self.corpus_path = corpus_path
        self._snapshot_cache: Optional[Dict[str, Any]] = None

    def get_snapshot(self, force_reload: bool = False) -> Dict[str, Any]:
        if self._snapshot_cache is None or force_reload:
            snap = load_graph_snapshot(self.snapshot_path)
            if snap is None:
                res = build_medical_graph(
                    corpus_path=self.corpus_path,
                    snapshot_path=self.snapshot_path,
                    conn=self.conn,
                )
                snap = res["graph_data"]
            self._snapshot_cache = snap
        return self._snapshot_cache

    def status(self) -> Dict[str, Any]:
        conn_stat = self.conn.test_connection()
        snap = self.get_snapshot()
        return {
            **conn_stat,
            "stats": snap.get("stats", {}),
            "snapshot_path": self.snapshot_path,
        }

    @staticmethod
    def extract_entities(query: str) -> List[str]:
        found: List[str] = []
        seen = set()
        for m in _RECORD_ID_RE.findall(query or ""):
            pid = m.upper()
            if pid not in seen:
                seen.add(pid)
                found.append(pid)
        low = (query or "").lower()
        for pat, pid in _PATIENT_NAME_ALIASES:
            if re.search(pat, low) and pid not in seen:
                seen.add(pid)
                found.append(pid)
        return found

    def analyze_query(self, query: str) -> Dict[str, Any]:
        """Identify graph traversal intent, entities, test targets, and sort direction."""
        q_low = (query or "").lower()
        entities = self.extract_entities(query)

        test_terms: List[str] = []
        for pat, canonical in _TEST_QUERY_PATTERNS:
            if re.search(pat, q_low) and canonical not in test_terms:
                test_terms.append(canonical)

        is_highest = any(c in q_low for c in _HIGHEST_CUES)
        is_lowest = any(c in q_low for c in _LOWEST_CUES)
        is_ranking = is_highest or is_lowest or ("which patient" in q_low) or ("who has" in q_low)
        is_comparison = len(entities) >= 2 or any(c in q_low for c in _COMPARISON_CUES)
        is_organism = any(c in q_low for c in _ORGANISM_CUES)
        is_medication = any(c in q_low for c in _MEDICATION_CUES)
        is_finding = any(c in q_low for c in _FINDING_CUES)
        mentions_trap = any(t in q_low for t in _ABSENT_TRAP_TERMS)

        should_use_graph = bool(
            entities or is_ranking or is_comparison or is_organism or is_medication or is_finding or test_terms
        )

        return {
            "should_use_graph": should_use_graph,
            "entities": entities,
            "test_terms": test_terms,
            "is_ranking": is_ranking,
            "rank_order": "ASC" if is_lowest else "DESC",
            "is_comparison": is_comparison,
            "is_organism": is_organism,
            "is_medication": is_medication,
            "is_finding": is_finding,
            "mentions_trap": mentions_trap,
        }

    # ── Cypher & Snapshot Query Helpers ───────────────────────────────────────

    def _query_tests(self, entities: List[str], test_terms: List[str], use_neo4j: bool) -> Tuple[List[Dict[str, Any]], str]:
        cypher = (
            "MATCH (p:Patient)-[:HAS_REPORT]->(r:Report)-[:CONTAINS_TEST]->(t:Test) "
            "WHERE ($entities_empty OR p.id IN $entities) "
            "AND ($terms_empty OR ANY(term IN $terms WHERE toLower(t.name) CONTAINS toLower(term))) "
            "RETURN p.id AS patient_id, p.name AS patient_name, r.type AS report_type, "
            "t.name AS name, t.value AS value, t.numeric_value AS numeric_value, "
            "t.unit AS unit, t.reference_range AS reference_range, t.flag AS flag "
            "ORDER BY p.id ASC, t.name ASC"
        )
        if use_neo4j:
            rows = self.conn.run_cypher(
                cypher,
                {
                    "entities": entities,
                    "entities_empty": len(entities) == 0,
                    "terms": test_terms,
                    "terms_empty": len(test_terms) == 0,
                },
            )
            return rows, cypher

        snap = self.get_snapshot()
        patient_map = {p["id"]: p for p in snap["nodes"]["Patient"]}
        report_map = {r["patient_id"]: r for r in snap["nodes"]["Report"]}
        rows = []
        for t in snap["nodes"]["Test"]:
            pid = t["patient_id"]
            if entities and pid not in entities:
                continue
            if test_terms and not any(term.lower() in t["name"].lower() for term in test_terms):
                continue
            rows.append({
                "patient_id": pid,
                "patient_name": patient_map.get(pid, {}).get("name", pid),
                "report_type": report_map.get(pid, {}).get("type", "Report"),
                "name": t["name"],
                "value": t["value"],
                "numeric_value": t.get("numeric_value"),
                "unit": t.get("unit", ""),
                "reference_range": t.get("reference_range", ""),
                "flag": t.get("flag", ""),
            })
        return rows, cypher

    def _query_organisms(self, entities: List[str], use_neo4j: bool) -> Tuple[List[Dict[str, Any]], str]:
        cypher = (
            "MATCH (p:Patient)-[:HAS_REPORT]->(r:Report)-[:IDENTIFIES]->(o:Organism) "
            "WHERE ($entities_empty OR p.id IN $entities) "
            "RETURN p.id AS patient_id, p.name AS patient_name, r.type AS report_type, "
            "o.name AS organism, o.specimen AS specimen, o.susceptibility AS susceptibility"
        )
        if use_neo4j:
            rows = self.conn.run_cypher(cypher, {"entities": entities, "entities_empty": len(entities) == 0})
            return rows, cypher

        snap = self.get_snapshot()
        patient_map = {p["id"]: p for p in snap["nodes"]["Patient"]}
        report_map = {r["patient_id"]: r for r in snap["nodes"]["Report"]}
        rows = []
        for o in snap["nodes"]["Organism"]:
            pid = o["patient_id"]
            if entities and pid not in entities:
                continue
            rows.append({
                "patient_id": pid,
                "patient_name": patient_map.get(pid, {}).get("name", pid),
                "report_type": report_map.get(pid, {}).get("type", "Report"),
                "organism": o["name"],
                "specimen": o.get("specimen", ""),
                "susceptibility": o.get("susceptibility", ""),
            })
        return rows, cypher

    def _query_medications(self, entities: List[str], use_neo4j: bool) -> Tuple[List[Dict[str, Any]], str]:
        cypher = (
            "MATCH (p:Patient)-[:TAKES]->(m:Medication) "
            "WHERE ($entities_empty OR p.id IN $entities) "
            "RETURN p.id AS patient_id, p.name AS patient_name, m.name AS medication, "
            "m.dosage AS dosage, m.status AS status"
        )
        if use_neo4j:
            rows = self.conn.run_cypher(cypher, {"entities": entities, "entities_empty": len(entities) == 0})
            return rows, cypher

        snap = self.get_snapshot()
        patient_map = {p["id"]: p for p in snap["nodes"]["Patient"]}
        rows = []
        for m in snap["nodes"]["Medication"]:
            pid = m["patient_id"]
            if entities and pid not in entities:
                continue
            rows.append({
                "patient_id": pid,
                "patient_name": patient_map.get(pid, {}).get("name", pid),
                "medication": m["name"],
                "dosage": m.get("dosage", ""),
                "status": m.get("status", ""),
            })
        return rows, cypher

    def _query_findings(
        self,
        entities: List[str],
        keywords: List[str],
        use_neo4j: bool,
    ) -> Tuple[List[Dict[str, Any]], str]:
        cypher = (
            "MATCH (p:Patient)-[:HAS_REPORT]->(r:Report)-[:HAS_FINDING]->(f:Finding) "
            "WHERE ($entities_empty OR p.id IN $entities) "
            "AND ($kw_empty OR ANY(kw IN $keywords WHERE toLower(f.description) CONTAINS toLower(kw))) "
            "RETURN p.id AS patient_id, p.name AS patient_name, r.type AS report_type, "
            "f.section AS section, f.description AS description"
        )
        if use_neo4j:
            rows = self.conn.run_cypher(
                cypher,
                {
                    "entities": entities,
                    "entities_empty": len(entities) == 0,
                    "keywords": keywords,
                    "kw_empty": len(keywords) == 0,
                },
            )
            return rows, cypher

        snap = self.get_snapshot()
        patient_map = {p["id"]: p for p in snap["nodes"]["Patient"]}
        report_map = {r["patient_id"]: r for r in snap["nodes"]["Report"]}
        rows = []
        for f in snap["nodes"]["Finding"]:
            pid = f["patient_id"]
            if entities and pid not in entities:
                continue
            if keywords and not any(kw.lower() in f["description"].lower() for kw in keywords):
                continue
            rows.append({
                "patient_id": pid,
                "patient_name": patient_map.get(pid, {}).get("name", pid),
                "report_type": report_map.get(pid, {}).get("type", "Report"),
                "section": f.get("section", ""),
                "description": f["description"],
            })
        return rows, cypher

    def retrieve(self, query: str) -> Dict[str, Any]:
        """Execute graph traversal for *query* and return structured facts + chunk docs."""
        t0 = time.perf_counter()
        intent = self.analyze_query(query)
        use_neo4j = self.conn.is_available()
        backend = "neo4j" if use_neo4j else "json_snapshot"

        if not intent["should_use_graph"]:
            return {
                "triggered": False,
                "backend": backend,
                "intent": intent,
                "triples": [],
                "facts": [],
                "cypher_queries": [],
                "graph_documents": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        entities: List[str] = intent["entities"]
        test_terms: List[str] = intent["test_terms"]
        triples: List[Dict[str, Any]] = []
        facts: List[str] = []
        cyphers: List[str] = []

        # 1. Ranking / numeric Test query (skip dumping unrelated tests when query strictly targets medications, organisms, findings, or absent traps)
        run_tests_query = bool(
            test_terms
            or (intent["is_comparison"] and not intent["is_medication"] and not intent["is_organism"] and not intent["is_finding"])
            or (entities and not intent["is_organism"] and not intent["is_medication"] and not intent["is_finding"] and not intent["mentions_trap"])
        )
        if run_tests_query:
            t_rows, t_cypher = self._query_tests(entities, test_terms, use_neo4j)
            cyphers.append(t_cypher)

            # Sort numerically when ranking across patients
            if intent["is_ranking"]:
                reverse_sort = intent["rank_order"] == "DESC"
                numeric_rows = [r for r in t_rows if r.get("numeric_value") is not None]
                numeric_rows.sort(key=lambda r: float(r["numeric_value"]), reverse=reverse_sort)
                t_rows = numeric_rows + [r for r in t_rows if r.get("numeric_value") is None]
                if numeric_rows:
                    winner = numeric_rows[0]
                    rank_word = "highest" if reverse_sort else "lowest"
                    facts.append(
                        f"[Graph Ranking] {winner['patient_id']} ({winner['patient_name']}) has the {rank_word} "
                        f"documented {winner['name']} at {winner['value']}"
                        + (f" (Reference: {winner['reference_range']})" if winner.get("reference_range") else "")
                        + f" among {len(numeric_rows)} patient record(s) with {winner['name']} recorded."
                    )

            # Interleave rows round-robin across patients when not ranking so comparisons cover all patients evenly
            if not intent["is_ranking"]:
                by_pid: Dict[str, List[Dict[str, Any]]] = {}
                for row in t_rows:
                    by_pid.setdefault(row["patient_id"], []).append(row)
                balanced: List[Dict[str, Any]] = []
                max_len = max((len(v) for v in by_pid.values()), default=0)
                for idx_r in range(max_len):
                    for pid in by_pid:
                        if idx_r < len(by_pid[pid]):
                            balanced.append(by_pid[pid][idx_r])
                selected_rows = balanced[:30]
            else:
                selected_rows = t_rows[:18]

            for r in selected_rows:
                ref_part = f" | Ref: {r['reference_range']}" if r.get("reference_range") else ""
                flag_part = f" | Flag: {r['flag']}" if r.get("flag") else ""
                fact = (
                    f"({r['patient_id']} [{r['patient_name']}])-[:HAS_REPORT]->({r['report_type']})"
                    f"-[:CONTAINS_TEST]->({r['name']}: {r['value']}{ref_part}{flag_part})"
                )
                facts.append(fact)
                triples.append({
                    "subject": f"Patient:{r['patient_id']}",
                    "predicate": f"HAS_TEST::{r['name']}",
                    "object": r["value"],
                    "patient_id": r["patient_id"],
                })

        # 2. Organism lookup
        if intent["is_organism"]:
            o_rows, o_cypher = self._query_organisms(entities, use_neo4j)
            cyphers.append(o_cypher)
            for r in o_rows:
                susc = f" (susceptible to {r['susceptibility']})" if r.get("susceptibility") else ""
                fact = (
                    f"({r['patient_id']} [{r['patient_name']}])-[:HAS_REPORT]->({r['report_type']})"
                    f"-[:IDENTIFIES]->(Organism: {r['organism']}{susc}, specimen: {r['specimen']})"
                )
                facts.append(fact)
                triples.append({
                    "subject": f"Report:{r['patient_id']}",
                    "predicate": "IDENTIFIES",
                    "object": r["organism"],
                    "patient_id": r["patient_id"],
                })

        # 3. Medication lookup
        if intent["is_medication"] or intent["is_comparison"]:
            m_rows, m_cypher = self._query_medications(entities, use_neo4j)
            cyphers.append(m_cypher)
            for r in m_rows:
                fact = (
                    f"({r['patient_id']} [{r['patient_name']}])-[:TAKES]->"
                    f"(Medication: {r['medication']} — {r['dosage']})"
                )
                facts.append(fact)
                triples.append({
                    "subject": f"Patient:{r['patient_id']}",
                    "predicate": "TAKES",
                    "object": f"{r['medication']} ({r['dosage']})",
                    "patient_id": r["patient_id"],
                })

        # 4. Findings / Diagnosis lookup (and verify missing/unverified nodes explicitly!)
        if intent["is_finding"] or intent["mentions_trap"] or not facts:
            f_keywords = []
            q_low = (query or "").lower()
            for kw in ("diabetes", "hypertension", "angina", "pneumonia", "ecg", "echocardiogram", "x-ray", "angiography", "smoking", "lipidaemia", "dyslipidaemia"):
                if kw in q_low:
                    f_keywords.append(kw)
            f_rows, f_cypher = self._query_findings(entities, f_keywords, use_neo4j)
            cyphers.append(f_cypher)
            for r in f_rows[:10]:
                fact = (
                    f"({r['patient_id']} [{r['patient_name']}])-[:HAS_REPORT]->({r['report_type']})"
                    f"-[:HAS_FINDING]->({r['section']}: {r['description']})"
                )
                facts.append(fact)
                triples.append({
                    "subject": f"Report:{r['patient_id']}",
                    "predicate": "HAS_FINDING",
                    "object": r["description"],
                    "patient_id": r["patient_id"],
                })

            # Explicit graph verification note when queried unverified diagnosis/test is absent from KG
            if f_keywords and not f_rows:
                scope = ", ".join(entities) if entities else "corpus"
                facts.append(
                    f"[Knowledge Graph Verification] No confirmed Finding, Test, or Diagnosis node matching "
                    f"{f_keywords} exists for {scope}."
                )

        graph_documents: List[Dict[str, Any]] = []
        if facts:
            dedup_facts = list(dict.fromkeys(facts))
            graph_text = "Verified Knowledge Graph Relationships & Entities:\n" + "\n".join(
                f"- {line}" for line in dedup_facts
            )
            doc_id_label = ",".join(entities) if entities else "GRAPH-CORPUS"
            graph_documents.append({
                "chunk_id": f"graph::{doc_id_label}",
                "document_id": doc_id_label,
                "source": f"KnowledgeGraph ({backend})",
                "section": "Structured Graph Relationships",
                "text": graph_text,
                "original_text": graph_text,
                "retrieval_method": "graph",
                "relevance_score": 0.98,
                "graph_triples": triples,
            })
            facts = dedup_facts

        return {
            "triggered": bool(facts),
            "backend": backend,
            "intent": intent,
            "triples": triples,
            "facts": facts,
            "cypher_queries": list(dict.fromkeys(cyphers)),
            "graph_documents": graph_documents,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


class HybridGraphRetriever:
    """Combines GraphRetriever structured triples with Hybrid Vector + BM25 + Reranker chunks."""

    def __init__(self, graph_retriever: GraphRetriever):
        self.graph_retriever = graph_retriever

    def merge_results(
        self,
        query: str,
        vector_chunks: List[Dict[str, Any]],
        max_total_chunks: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run GraphRetriever and merge graph evidence with retrieved passage chunks."""
        graph_res = self.graph_retriever.retrieve(query)
        graph_docs = graph_res.get("graph_documents", [])

        # Prepend structured Knowledge Graph summary chunk when facts are found so LLM
        # gets exact relationship/ranking visibility alongside grounded prose passages.
        combined = list(graph_docs) + list(vector_chunks or [])
        if max_total_chunks is not None and max_total_chunks > 0:
            # Ensure at least the graph chunk + top vector passages remain
            combined = combined[: max(max_total_chunks, len(graph_docs) + min(len(vector_chunks or []), 3))]

        meta = {
            "graph_triggered": graph_res["triggered"],
            "graph_backend": graph_res["backend"],
            "graph_facts": graph_res["facts"],
            "graph_triples": graph_res["triples"],
            "graph_cypher_count": len(graph_res["cypher_queries"]),
            "graph_cypher_queries": graph_res["cypher_queries"],
            "graph_ms": graph_res["latency_ms"],
        }
        return combined, meta
