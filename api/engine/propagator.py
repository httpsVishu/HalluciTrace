"""
propagator.py
-------------
Detects propagation of hallucinated claims across agent steps.

Similarity engine:
  WITH OpenAI client  — text-embedding-3-small, batch call, cosine via numpy
  WITHOUT OpenAI      — SequenceMatcher ratio (lexical fallback)

Threshold rationale:
  Cosine sim (text-embedding-3-small):
    >= 0.82  same claim, different phrasing  → propagation detected
    >= 0.92  near-verbatim repetition        → amplification

  SequenceMatcher ratio (no key fallback):
    Tops out ~0.65 for paraphrases, ~0.85 for near-identical strings
    so thresholds are lowered to 0.52 / 0.70 respectively
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

import numpy as np

from verifier import VerificationResult

# Module-level constants — cosine similarity (used when client available)
_PROPAGATION_THRESHOLD   = 0.82
_AMPLIFICATION_THRESHOLD = 0.92

# Lexical fallback constants (used when no client / embeddings unavailable)
_LEX_PROPAGATION_THRESHOLD   = 0.52
_LEX_AMPLIFICATION_THRESHOLD = 0.70


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class PropagationEdge:
    source_claim_id:   str
    source_step_id:    int
    source_claim_text: str
    source_status:     str
    target_claim_id:   str
    target_step_id:    int
    target_claim_text: str
    target_status:     str
    similarity:        float
    edge_type:         str   # propagated | amplified | corrected | unknown_spread

    def to_dict(self) -> dict:
        return {
            "source_claim_id":  self.source_claim_id,
            "source_step":      self.source_step_id,
            "source_claim":     self.source_claim_text,
            "source_status":    self.source_status,
            "target_claim_id":  self.target_claim_id,
            "target_step":      self.target_step_id,
            "target_claim":     self.target_claim_text,
            "target_status":    self.target_status,
            "similarity":       round(self.similarity, 4),
            "edge_type":        self.edge_type,
        }


@dataclass
class BlastRadius:
    root_claim_id:       str
    root_step_id:        int
    root_claim_text:     str
    total_propagations:  int
    affected_steps:      list[int]
    contaminated_claims: int
    corrected_claims:    int

    def to_dict(self) -> dict:
        return {
            "root_claim_id":       self.root_claim_id,
            "root_step":           self.root_step_id,
            "root_claim":          self.root_claim_text,
            "total_propagations":  self.total_propagations,
            "affected_steps":      sorted(set(self.affected_steps)),
            "contaminated_claims": self.contaminated_claims,
            "corrected_claims":    self.corrected_claims,
        }


@dataclass
class PropagationSummary:
    total_edges:           int
    root_hallucinations:   int
    affected_steps:        list[int]
    origin_steps:          list[int]
    correction_events:     int
    unknown_spread_events: int
    blast_radii:           list[BlastRadius]
    message:               str

    def to_dict(self) -> dict:
        return {
            "total_edges":           self.total_edges,
            "root_hallucinations":   self.root_hallucinations,
            "affected_steps":        self.affected_steps,
            "origin_steps":          self.origin_steps,
            "correction_events":     self.correction_events,
            "unknown_spread_events": self.unknown_spread_events,
            "blast_radii":           [b.to_dict() for b in self.blast_radii],
            "message":               self.message,
        }


# ---------------------------------------------------------------------------
# Embedding helper
# ---------------------------------------------------------------------------

def _embed_batch(texts: list[str], client) -> Optional[np.ndarray]:
    """
    Embed texts via OpenAI text-embedding-3-small in a single batch call.
    Returns L2-normalised (N, D) float32 array, or None on failure.
    Normalised so dot product == cosine similarity.
    """
    try:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=texts,
        )
        vecs  = np.array([d.embedding for d in response.data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms
    except Exception as e:
        print(f"[propagator] embedding call failed: {e}")
        return None


def _lexical_sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


# ---------------------------------------------------------------------------
# Edge classification
# ---------------------------------------------------------------------------

def _classify(
    sim: float,
    src: VerificationResult,
    tgt: VerificationResult,
    amp_threshold: float,
) -> str:
    """
    Classify the relationship between a source hallucination and a
    downstream claim that appears semantically similar to it.

    corrected     — hallucination followed by a verified-true claim on same topic
    amplified     — hallucination repeated with very high fidelity (built upon)
    unknown_spread — hallucination seeds an unverifiable downstream claim
    propagated    — standard forward propagation of a false claim
    """
    src_bad = src.status in ("false", "unknown")

    if src_bad and tgt.status == "true":
        return "corrected"

    if src_bad and tgt.status in ("false", "unknown"):
        if sim >= amp_threshold:
            return "amplified"
        if tgt.status == "unknown":
            return "unknown_spread"
        return "propagated"

    return "propagated"


# ---------------------------------------------------------------------------
# Core pipeline functions
# ---------------------------------------------------------------------------

def build_propagation_edges(
    results: list[VerificationResult],
    client=None,
) -> list[PropagationEdge]:
    """
    Build directed propagation edges from hallucinated claims to any
    semantically similar claim in a later step.

    Source nodes: claims with status "false" or "unknown"
    Target nodes: any later-step claim above the similarity threshold
    """
    if not results:
        return []

    sources = [r for r in results if r.status in ("false", "unknown")]
    if not sources:
        return []

    # Pick thresholds based on whether we have embeddings or must use lexical sim
    # SequenceMatcher tops out ~0.65 for paraphrases so thresholds are much lower
    prop_threshold = _PROPAGATION_THRESHOLD   if client else _LEX_PROPAGATION_THRESHOLD
    amp_threshold  = _AMPLIFICATION_THRESHOLD if client else _LEX_AMPLIFICATION_THRESHOLD

    # Attempt embedding — two batch calls (all claims + source claims only)
    all_emb = src_emb = None
    if client:
        all_texts    = [r.claim_text for r in results]
        source_texts = [r.claim_text for r in sources]
        all_emb = _embed_batch(all_texts,    client)
        src_emb = _embed_batch(source_texts, client)

    use_emb = all_emb is not None and src_emb is not None

    # If embedding call failed despite having a client, fall back silently
    if not use_emb:
        prop_threshold = _LEX_PROPAGATION_THRESHOLD
        amp_threshold  = _LEX_AMPLIFICATION_THRESHOLD

    edges: list[PropagationEdge] = []

    for si, src in enumerate(sources):
        for ti, tgt in enumerate(results):
            # Only look forward in time
            if tgt.step_id <= src.step_id:
                continue

            # Never match a claim against itself
            if tgt.claim_id == src.claim_id:
                continue

            # Compute similarity
            if use_emb:
                sim = float(src_emb[si] @ all_emb[ti])
            else:
                sim = _lexical_sim(src.claim_text, tgt.claim_text)

            if sim < prop_threshold:
                continue

            edges.append(PropagationEdge(
                source_claim_id=src.claim_id,
                source_step_id=src.step_id,
                source_claim_text=src.claim_text,
                source_status=src.status,
                target_claim_id=tgt.claim_id,
                target_step_id=tgt.step_id,
                target_claim_text=tgt.claim_text,
                target_status=tgt.status,
                similarity=sim,
                edge_type=_classify(sim, src, tgt, amp_threshold),
            ))

    return edges


def compute_blast_radii(
    results: list[VerificationResult],
    edges: list[PropagationEdge],
) -> list[BlastRadius]:
    """
    For each root hallucination (a bad claim with no incoming propagation edge),
    BFS-traverse all descendants and compute contamination count.
    """
    bad_sources  = [r for r in results if r.status in ("false", "unknown")]
    targeted_ids = {e.target_claim_id for e in edges}

    # Root = bad claim that is never the TARGET of another propagation edge
    roots = [r for r in bad_sources if r.claim_id not in targeted_ids]

    blast_radii: list[BlastRadius] = []

    for root in roots:
        outgoing = [e for e in edges if e.source_claim_id == root.claim_id]
        if not outgoing:
            continue

        visited: set[str]   = set()
        queue               = list(outgoing)
        contaminated        = 0
        corrected           = 0
        affected_steps: list[int] = []

        while queue:
            edge = queue.pop(0)
            if edge.target_claim_id in visited:
                continue
            visited.add(edge.target_claim_id)
            affected_steps.append(edge.target_step_id)

            if edge.edge_type == "corrected":
                corrected += 1
            else:
                contaminated += 1

            # Recurse into descendants
            queue.extend([
                e for e in edges
                if e.source_claim_id == edge.target_claim_id
                and e.target_claim_id not in visited
            ])

        blast_radii.append(BlastRadius(
            root_claim_id=root.claim_id,
            root_step_id=root.step_id,
            root_claim_text=root.claim_text,
            total_propagations=len(visited),
            affected_steps=affected_steps,
            contaminated_claims=contaminated,
            corrected_claims=corrected,
        ))

    # Sort by impact — most contaminations first
    blast_radii.sort(key=lambda b: b.contaminated_claims, reverse=True)
    return blast_radii


def summarize_propagation(
    results: list[VerificationResult],
    edges: list[PropagationEdge],
) -> PropagationSummary:
    blast_radii = compute_blast_radii(results, edges)

    if not edges:
        return PropagationSummary(
            total_edges=0,
            root_hallucinations=0,
            affected_steps=[],
            origin_steps=[],
            correction_events=0,
            unknown_spread_events=0,
            blast_radii=[],
            message="No hallucination propagation detected.",
        )

    origin_steps  = sorted(set(e.source_step_id for e in edges))
    affected_steps = sorted(set(e.target_step_id for e in edges))

    return PropagationSummary(
        total_edges=len(edges),
        root_hallucinations=len(blast_radii),
        affected_steps=affected_steps,
        origin_steps=origin_steps,
        correction_events=sum(1 for e in edges if e.edge_type == "corrected"),
        unknown_spread_events=sum(1 for e in edges if e.edge_type == "unknown_spread"),
        blast_radii=blast_radii,
        message=(
            f"{len(edges)} propagation edge(s) from "
            f"step(s) {origin_steps} into step(s) {affected_steps}."
        ),
    )