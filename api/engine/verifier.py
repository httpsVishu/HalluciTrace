"""
verifier.py
-----------
Verifies claims against a reference knowledge base.

Similarity engine:
  WITH OpenAI client  — text-embedding-3-small, batch encoded, cosine sim
  WITHOUT OpenAI      — SequenceMatcher ratio (lexical, less accurate)

Threshold rationale (text-embedding-3-small cosine):
  >= 0.78  same claim, different phrasing  → use reference status
  <  0.78  different claim                 → "unknown"
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

import numpy as np

from extractor import Claim

_SEM_THRESHOLD = 0.78
_LEX_THRESHOLD = 0.60


@dataclass
class VerificationResult:
    claim_id: str
    step_id: int
    claim_text: str
    status: str                    # "true" | "false" | "unknown"
    matched_reference: Optional[str]
    similarity_score: float
    explanation: str
    extraction_source: str

    def to_dict(self) -> dict:
        return {
            "claim_id":          self.claim_id,
            "step_id":           self.step_id,
            "claim":             self.claim_text,
            "status":            self.status,
            "matched_reference": self.matched_reference,
            "similarity_score":  round(self.similarity_score, 4),
            "explanation":       self.explanation,
            "extraction_source": self.extraction_source,
        }


# ---------------------------------------------------------------------------
# Embedding helper — OpenAI batch call
# ---------------------------------------------------------------------------

def _openai_embed(texts: list[str], client) -> np.ndarray:
    """
    Embed a list of texts using text-embedding-3-small.
    Returns shape (N, D) float32, L2-normalised so dot product = cosine sim.
    Single API call for the entire batch.
    """
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    # response.data is sorted by index
    vecs = np.array([d.embedding for d in response.data], dtype=np.float32)
    # L2 normalise
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


# ---------------------------------------------------------------------------
# Verifier class
# ---------------------------------------------------------------------------

class Verifier:
    def __init__(self, reference_claims: list[dict], client=None):
        self._refs   = reference_claims
        self._client = client
        self._ref_emb: Optional[np.ndarray] = None

        if client and reference_claims:
            try:
                ref_texts      = [r["claim"] for r in reference_claims]
                self._ref_emb  = _openai_embed(ref_texts, client)
            except Exception as e:
                print(f"[verifier] embedding failed, using lexical fallback: {e}")

    def verify(self, claim: Claim) -> VerificationResult:
        if not self._refs:
            return self._unknown(claim, "No reference knowledge base provided.")

        if self._ref_emb is not None and self._client:
            return self._semantic(claim)
        return self._lexical(claim)

    def _semantic(self, claim: Claim) -> VerificationResult:
        try:
            emb  = _openai_embed([claim.text], self._client)[0]
            sims = self._ref_emb @ emb          # dot product = cosine (normalised)
            idx  = int(np.argmax(sims))
            score = float(sims[idx])
            ref   = self._refs[idx]

            if score >= _SEM_THRESHOLD:
                return VerificationResult(
                    claim_id=claim.claim_id, step_id=claim.step_id,
                    claim_text=claim.text, status=ref["status"],
                    matched_reference=ref["claim"],
                    similarity_score=score,
                    explanation=ref.get("explanation", ""),
                    extraction_source=claim.source,
                )
            return self._unknown(
                claim,
                f"Best semantic match {score:.3f} below threshold {_SEM_THRESHOLD}.",
                score,
            )
        except Exception as e:
            # If the embedding call fails mid-run, fall back gracefully
            print(f"[verifier] semantic verify failed for claim {claim.claim_id}: {e}")
            return self._lexical(claim)

    def _lexical(self, claim: Claim) -> VerificationResult:
        best_score, best_ref = 0.0, None
        for ref in self._refs:
            score = SequenceMatcher(
                None, claim.text.lower(), ref["claim"].lower()
            ).ratio()
            if score > best_score:
                best_score, best_ref = score, ref

        if best_ref and best_score >= _LEX_THRESHOLD:
            return VerificationResult(
                claim_id=claim.claim_id, step_id=claim.step_id,
                claim_text=claim.text, status=best_ref["status"],
                matched_reference=best_ref["claim"],
                similarity_score=best_score,
                explanation=best_ref.get("explanation", "") + " [lexical match]",
                extraction_source=claim.source,
            )
        return self._unknown(claim, "No reference match found.", best_score)

    def _unknown(self, claim: Claim, explanation: str, score: float = 0.0) -> VerificationResult:
        return VerificationResult(
            claim_id=claim.claim_id, step_id=claim.step_id,
            claim_text=claim.text, status="unknown",
            matched_reference=None, similarity_score=score,
            explanation=explanation,
            extraction_source=claim.source,
        )


def build_verifier(reference_claims: list[dict], client=None) -> Verifier:
    return Verifier(reference_claims, client)


def verify_all(claims: list[Claim], verifier: Verifier) -> list[VerificationResult]:
    return [verifier.verify(c) for c in claims]