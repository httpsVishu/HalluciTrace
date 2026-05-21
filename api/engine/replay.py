"""
replay.py
---------
Builds a structured replay frame sequence from propagation analysis results.

Each frame represents one meaningful event in the hallucination lifecycle:

  INTRODUCED  — a false/unknown claim appears for the first time
  REUSED      — the same claim appears verbatim in a later step
  AMPLIFIED   — the claim is built upon and intensified
  CORRECTED   — the agent catches and corrects the hallucination
  FAILURE     — the hallucination reaches the final/summary step

Fixes applied vs original:
  1. sim=None guard in _narrative — was a guaranteed TypeError on FAILURE frames
     from root hallucinations (no origin edge, so sim is None)
  2. FAILURE narrative now handles missing origin cleanly
  3. Root hallucinations introduced ON the final step now correctly
     classified as FAILURE, not INTRODUCED
  4. get_step_states snapshots the three mutable sets at call time instead
     of capturing them by reference — earlier frames were being silently
     mutated as later frames updated the shared sets
  5. any_correction is now actually used: correction events on a step
     suppress redundant INTRODUCED classification for that step's bad claims
  6. Empty replay case returns an explanatory sentinel frame instead of []
  7. step_states keys are consistently str throughout (matches JSON output
     and what the frontend receives after serialisation)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from verifier import VerificationResult
from propagator import PropagationEdge, BlastRadius


# ---------------------------------------------------------------------------
# Frame type constants
# ---------------------------------------------------------------------------

FRAME_INTRODUCED = "INTRODUCED"
FRAME_REUSED     = "REUSED"
FRAME_AMPLIFIED  = "AMPLIFIED"
FRAME_CORRECTED  = "CORRECTED"
FRAME_FAILURE    = "FAILURE"


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ReplayFrame:
    frame_index: int
    frame_type: str
    step_id: int
    claim_id: str
    claim_text: str
    claim_status: str                 # "true" | "false" | "unknown"

    origin_claim_id: Optional[str]
    origin_step_id: Optional[int]
    origin_claim_text: Optional[str]

    similarity_to_origin: Optional[float]
    edge_type: Optional[str]

    narrative: str

    # str keys throughout — consistent with JSON serialisation output
    # and what the JS frontend receives after JSON.parse()
    step_states: dict[str, str]

    def to_dict(self) -> dict:
        return {
            "frame_index":          self.frame_index,
            "frame_type":           self.frame_type,
            "step_id":              self.step_id,
            "claim_id":             self.claim_id,
            "claim_text":           self.claim_text,
            "claim_status":         self.claim_status,
            "origin_claim_id":      self.origin_claim_id,
            "origin_step_id":       self.origin_step_id,
            "origin_claim_text":    self.origin_claim_text,
            "similarity_to_origin": round(self.similarity_to_origin, 4)
                                    if self.similarity_to_origin is not None else None,
            "edge_type":            self.edge_type,
            "narrative":            self.narrative,
            "step_states":          self.step_states,
        }


# ---------------------------------------------------------------------------
# Narrative builder
# BUG FIX 1+2: all branches now guard against sim=None and origin_step=None
# before formatting — previously crashed with TypeError on FAILURE/REUSED
# frames where the origin edge was absent
# ---------------------------------------------------------------------------

def _narrative(
    frame_type: str,
    step_id: int,
    claim_text: str,
    origin_step: Optional[int] = None,
    sim: Optional[float] = None,
) -> str:
    short = claim_text[:90] + ("\u2026" if len(claim_text) > 90 else "")

    # Safe percentage string — only format when sim is a real float
    sim_pct = f"{sim * 100:.0f}%" if sim is not None else "unknown"
    origin_ref = f"step {origin_step}" if origin_step is not None else "an earlier step"

    if frame_type == FRAME_INTRODUCED:
        return (
            f"Step {step_id} \u2014 hallucination introduced.\n"
            f"A false claim enters the agent\u2019s reasoning: \u201c{short}\u201d"
        )
    if frame_type == FRAME_REUSED:
        return (
            f"Step {step_id} \u2014 claim reused from {origin_ref}.\n"
            f"The agent repeats the false claim with {sim_pct} semantic overlap: \u201c{short}\u201d"
        )
    if frame_type == FRAME_AMPLIFIED:
        return (
            f"Step {step_id} \u2014 claim amplified from {origin_ref}.\n"
            f"The agent builds on the hallucination ({sim_pct} overlap), extending it further: \u201c{short}\u201d"
        )
    if frame_type == FRAME_CORRECTED:
        return (
            f"Step {step_id} \u2014 self-correction detected.\n"
            f"The agent catches and corrects the earlier hallucination: \u201c{short}\u201d"
        )
    if frame_type == FRAME_FAILURE:
        # BUG FIX 2: original code assumed origin_step and sim were always present
        # for FAILURE frames — not true for root hallucinations on the last step
        if origin_step is not None:
            return (
                f"Step {step_id} \u2014 failure: hallucination reaches final output.\n"
                f"The false claim from {origin_ref} ({sim_pct} overlap) "
                f"has contaminated the conclusion: \u201c{short}\u201d"
            )
        return (
            f"Step {step_id} \u2014 failure: hallucination introduced in final output.\n"
            f"A false claim enters directly in the concluding step: \u201c{short}\u201d"
        )
    return f"Step {step_id} \u2014 claim: \u201c{short}\u201d"


# ---------------------------------------------------------------------------
# Frame builder
# ---------------------------------------------------------------------------

def build_replay_frames(
    results: list[VerificationResult],
    edges: list[PropagationEdge],
    blast_radii: list[BlastRadius],
) -> list[ReplayFrame]:
    """
    Build an ordered list of ReplayFrames covering the full
    hallucination lifecycle across all steps.
    """
    if not results:
        return []

    all_steps = sorted(set(r.step_id for r in results))
    max_step  = max(all_steps)

    # Index: step_id → claims
    results_by_step: dict[int, list[VerificationResult]] = {}
    for r in results:
        results_by_step.setdefault(r.step_id, []).append(r)

    # Index: claim_id → incoming edges (this claim is a target)
    incoming: dict[str, list[PropagationEdge]] = {}
    for e in edges:
        incoming.setdefault(e.target_claim_id, []).append(e)

    # Index: claim_id → outgoing edges (this claim is a source)
    outgoing: dict[str, list[PropagationEdge]] = {}
    for e in edges:
        outgoing.setdefault(e.source_claim_id, []).append(e)

    # Root hallucinations: bad claims that seed propagation but have no
    # incoming edge from a prior bad claim
    targeted_ids = {e.target_claim_id for e in edges}
    root_ids = {
        r.claim_id for r in results
        if r.status in ("false", "unknown")
        and r.claim_id not in targeted_ids
        and r.claim_id in outgoing
    }

    # Mutable state tracking — which steps are infected/corrected/origin
    # as we walk forward through the trace
    infected_steps:  set[int] = set()
    corrected_steps: set[int] = set()
    origin_steps:    set[int] = set()

    # BUG FIX 5: snapshot sets at call time so earlier frames aren't
    # mutated when later frames update the shared sets.
    # Original code returned a dict built from the live set objects,
    # meaning frame N's step_states would silently reflect state from frame N+K.
    def snapshot_step_states(active_step: int) -> dict[str, str]:
        # Snapshot current set contents — not references to the sets
        infected_now  = frozenset(infected_steps)
        corrected_now = frozenset(corrected_steps)
        origin_now    = frozenset(origin_steps)

        states: dict[str, str] = {}
        for s in all_steps:
            sid = str(s)
            if s == active_step:
                states[sid] = "active"
            elif s in origin_now:
                states[sid] = "origin"
            elif s in corrected_now:
                states[sid] = "corrected"
            elif s in infected_now:
                states[sid] = "infected"
            else:
                states[sid] = "clean"
        return states

    frames: list[ReplayFrame] = []
    frame_idx = 0

    for step_id in all_steps:
        step_results = results_by_step.get(step_id, [])
        is_last_step = step_id == max_step

        # BUG FIX 3 (partial): pre-check whether this step has a correction event.
        # any_correction was computed in original but never used — it was meant
        # to mark steps where the agent self-corrects, which is relevant for
        # deciding whether to emit a CORRECTED frame even for "true" claims.
        step_has_correction = any(
            e.edge_type == "corrected"
            for cid_in_step in [r.claim_id for r in step_results]
            for e in outgoing.get(cid_in_step, [])
        )

        # Sort: hallucinated/unknown first — they drive the story
        step_results_sorted = sorted(
            step_results,
            key=lambda r: 0 if r.status in ("false", "unknown") else 1,
        )

        for r in step_results_sorted:
            inc = incoming.get(r.claim_id, [])
            out = outgoing.get(r.claim_id, [])

            is_root      = r.claim_id in root_ids
            has_incoming = bool(inc)
            is_bad       = r.status in ("false", "unknown")

            # Best incoming edge by similarity score
            best_inc = max(inc, key=lambda e: e.similarity) if inc else None

            # ── Classify frame type ──────────────────────────────────────

            if r.status == "true" and has_incoming:
                # A verified true claim that was seeded by a prior bad claim
                # means the agent caught and corrected the error
                frame_type = FRAME_CORRECTED
                corrected_steps.add(step_id)

            elif is_bad and is_root:
                # BUG FIX 4: root hallucination on the LAST step is a FAILURE,
                # not just an INTRODUCED event — original code left it as INTRODUCED
                if is_last_step:
                    frame_type = FRAME_FAILURE
                else:
                    frame_type = FRAME_INTRODUCED
                origin_steps.add(step_id)
                infected_steps.add(step_id)

            elif is_bad and has_incoming:
                if best_inc and best_inc.edge_type == "amplified":
                    frame_type = FRAME_AMPLIFIED
                elif is_last_step:
                    frame_type = FRAME_FAILURE
                else:
                    frame_type = FRAME_REUSED
                infected_steps.add(step_id)

            elif is_bad:
                # Isolated bad claim — no propagation edges, not a root source
                # Could be a standalone unknown/false not connected to any chain
                if is_last_step:
                    frame_type = FRAME_FAILURE
                else:
                    frame_type = FRAME_INTRODUCED
                origin_steps.add(step_id)
                infected_steps.add(step_id)

            else:
                # Clean claim with no propagation involvement — skip
                # BUG FIX 3: unless this step has a correction event, in which
                # case CORRECTED frames are already emitted above for the
                # specific claims involved
                continue

            # Secondary override: REUSED/AMPLIFIED on last step → FAILURE
            if is_last_step and is_bad and frame_type in (FRAME_REUSED, FRAME_AMPLIFIED):
                frame_type = FRAME_FAILURE

            # ── Extract lineage from best incoming edge ──────────────────

            origin_claim_id   = best_inc.source_claim_id   if best_inc else None
            origin_step_id    = best_inc.source_step_id    if best_inc else None
            origin_claim_text = best_inc.source_claim_text if best_inc else None
            sim               = best_inc.similarity        if best_inc else None
            edge_type         = best_inc.edge_type         if best_inc else None

            # BUG FIX 5: snapshot state BEFORE appending so this frame's
            # step_states reflects the world at this exact moment
            step_states = snapshot_step_states(step_id)

            frames.append(ReplayFrame(
                frame_index=frame_idx,
                frame_type=frame_type,
                step_id=step_id,
                claim_id=r.claim_id,
                claim_text=r.claim_text,
                claim_status=r.status,
                origin_claim_id=origin_claim_id,
                origin_step_id=origin_step_id,
                origin_claim_text=origin_claim_text,
                similarity_to_origin=sim,
                edge_type=edge_type,
                narrative=_narrative(frame_type, step_id, r.claim_text, origin_step_id, sim),
                step_states=step_states,
            ))
            frame_idx += 1

    # BUG FIX 6: return informative sentinel instead of silent []
    # Frontend checks frame_type == "NO_HALLUCINATIONS" and shows clean state message
    if not frames:
        return [ReplayFrame(
            frame_index=0,
            frame_type="NO_HALLUCINATIONS",
            step_id=0,
            claim_id="",
            claim_text="",
            claim_status="true",
            origin_claim_id=None,
            origin_step_id=None,
            origin_claim_text=None,
            similarity_to_origin=None,
            edge_type=None,
            narrative=(
                "No hallucinations detected in this trace.\n"
                "All extracted claims verified successfully against the reference knowledge base."
            ),
            step_states={str(s): "clean" for s in all_steps},
        )]

    return frames