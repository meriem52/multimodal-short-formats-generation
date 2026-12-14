"""
 Stage 6: Label-Free Temporal Boundary Refinement

Refines highlight segments (from S5PH2) by expanding or contracting them based on
embedding coherence, producing semantically consistent video boundaries.

Key idea:
    Extend a segment while adjacent embeddings remain coherent with the
    current window representation.
Public API
----------
    refined = refine_boundaries(
        reranked_results,       # output of semantic_rerank()
        unified,                # [N, D] full-video embeddings
        times,                  # [N, 2] segment start/end in seconds
        coherence_threshold=0.75,
        target_duration_s=5.0,
        max_duration_s=30.0,
    )

    Output:
    - Highlights with refined temporal boundaries (refined_times)

    The result is a list of (start_s, end_s) pairs that are still grounded in
    the original segment grid (sub-second precision is limited by the 1-second
    stride of the upstream segmentation), but which respect semantic content
    boundaries rather than fixed 2-second windows.

Each entry in `refined` is the corresponding result dict from reranked_results
with an added "refined_times" key: [start_s, end_s] as a list.
"""



from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional


# Core expansion logic

def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two 1-D tensors."""
    return float(
        F.normalize(a.unsqueeze(0), dim=-1) @
        F.normalize(b.unsqueeze(0), dim=-1).T
    )


def _expand_window(
    unified_norm: torch.Tensor,        # [N, D]  L2-normalised
    start_seg: int,
    end_seg: int,
    times: np.ndarray,                 # [N, 2]
    coherence_threshold: float,
    target_duration_s: float,
    max_duration_s: float,
) -> tuple[int, int]:
    """
    Greedy bidirectional expansion from [start_seg, end_seg].

    Expansion stops when:
      (a) the candidate segment's cosine similarity to the current
          window mean falls below `coherence_threshold` (scene boundary), or
      (b) adding the segment would exceed `target_duration_s`, or
      (c) video boundary is reached.

    After expansion, if the window exceeds `max_duration_s`, the lower-scoring
    edge (measured by proximity to window mean) is trimmed.

    Returns updated (start_seg, end_seg).
    """
    N = unified_norm.shape[0]

    def _window_mean(s: int, e: int) -> torch.Tensor:
        return F.normalize(
            unified_norm[s:e + 1].mean(dim=0, keepdim=True), dim=-1
        ).squeeze(0)

    def _duration(s: int, e: int) -> float:
        return float(times[e][1] - times[s][0])

    changed = True
    while changed:
        changed = False

        win_mean = _window_mean(start_seg, end_seg)
        dur      = _duration(start_seg, end_seg)

        # Try expanding left
        if start_seg > 0:
            candidate = unified_norm[start_seg - 1]
            sim       = _cosine_sim(candidate, win_mean)
            new_dur   = float(times[end_seg][1] - times[start_seg - 1][0])

            if sim >= coherence_threshold and new_dur <= target_duration_s:
                start_seg -= 1
                changed    = True
                continue  # re-evaluate win_mean with updated window

        # Try expanding right
        if end_seg < N - 1:
            candidate = unified_norm[end_seg + 1]
            sim       = _cosine_sim(candidate, win_mean)
            new_dur   = float(times[end_seg + 1][1] - times[start_seg][0])

            if sim >= coherence_threshold and new_dur <= target_duration_s:
                end_seg += 1
                changed  = True

    # Hard cap: trim from the less coherent edge
    while _duration(start_seg, end_seg) > max_duration_s:
        if start_seg >= end_seg:
            break
        win_mean  = _window_mean(start_seg, end_seg)
        sim_left  = _cosine_sim(unified_norm[start_seg],  win_mean)
        sim_right = _cosine_sim(unified_norm[end_seg],    win_mean)
        if sim_left <= sim_right:
            start_seg += 1
        else:
            end_seg   -= 1

    return start_seg, end_seg


# Public API

def refine_boundaries(
    reranked_results:     list[dict],
    unified:              torch.Tensor,    # [N, D]
    times:                np.ndarray,      # [N, 2]
    coherence_threshold:  float = 0.75,
    target_duration_s:    float = 5.0,
    max_duration_s:       float = 5.0,
    verbose:              bool  = False,
) -> list[dict]:
    """
    Refine temporal boundaries of highlight candidates.

    Each candidate's segment window is expanded outward (coherence-guided)
    until a scene boundary is detected or the target duration is reached,
    then capped at max_duration_s.

    Parameters
    ----------
    reranked_results     : output list from semantic_rerank()
    unified              : full-video fused embeddings [N, D]
    times                : segment time boundaries [N, 2] in seconds
    coherence_threshold  : minimum cosine sim to continue expansion (0-1).
                           Lower  → more aggressive expansion.
                           Higher → tighter, scene-bounded clips.
                           Recommended range: 0.65-0.85
    target_duration_s    : soft expansion target in seconds (default 5 s)
    max_duration_s       : hard upper cap in seconds (default 5 s)
    verbose              : print per-candidate boundary changes

    Returns
    -------
    list[dict] — same as reranked_results but each dict gains:
        "refined_times"    : [start_s, end_s]  (float seconds)
        "refined_duration" : float seconds
    """
    unified_norm = F.normalize(unified, dim=-1)
    N            = unified_norm.shape[0]

    refined: list[dict] = []

    for r in reranked_results:
        members   = r.get("member_seg_idx") or [int(r.get("seg_idx", 0))]
        start_seg = int(members[0])
        end_seg   = int(members[-1])

        # Clamp to valid range
        start_seg = max(0, min(start_seg, N - 1))
        end_seg   = max(start_seg, min(end_seg, N - 1))

        orig_start_s = float(times[start_seg][0])
        orig_end_s   = float(times[end_seg][1])

        new_start_seg, new_end_seg = _expand_window(
            unified_norm,
            start_seg,
            end_seg,
            times,
            coherence_threshold,
            target_duration_s,
            max_duration_s,
        )

        new_start_s = float(times[new_start_seg][0])
        new_end_s   = float(times[new_end_seg][1])
        duration    = new_end_s - new_start_s

        if verbose:
            print(
                f"  Rank {r['rank']:2d} | "
                f"orig [{orig_start_s:.1f}–{orig_end_s:.1f}s] → "
                f"refined [{new_start_s:.1f}–{new_end_s:.1f}s]  "
                f"({duration:.1f}s)"
            )

        item = dict(r)
        item["refined_times"]    = [new_start_s, new_end_s]
        item["refined_duration"] = duration
        refined.append(item)

    return refined


def deduplicate_refined(
    refined: list[dict],
    min_gap_s: float = 1.0,
) -> list[dict]:
    """
    Remove refined highlights whose time spans heavily overlap.

    After boundary expansion, two candidates may now cover the same interval.
    This function keeps the higher-ranked candidate and removes any lower-ranked
    one whose refined interval overlaps by more than (1 - min_gap_s / duration).

    Parameters
    ----------
    refined    : output of refine_boundaries(), sorted by rerank_score desc
    min_gap_s  : minimum gap in seconds between retained highlight midpoints

    Returns
    -------
    Filtered list preserving rank order.
    """
    kept: list[dict] = []

    for item in refined:
        s, e   = item["refined_times"]
        mid    = (s + e) / 2.0
        too_close = False

        for prev in kept:
            ps, pe = prev["refined_times"]
            p_mid  = (ps + pe) / 2.0

            # IoU-based overlap check
            overlap = max(0.0, min(e, pe) - max(s, ps))
            union   = max(e, pe) - min(s, ps)
            iou     = overlap / (union + 1e-8)

            if iou > 0.5 or abs(mid - p_mid) < min_gap_s:
                too_close = True
                break

        if not too_close:
            kept.append(item)

    return kept
