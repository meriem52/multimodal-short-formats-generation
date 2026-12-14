"""
Stage 5, Phase 2: Semantic Reranking

Operates on already-filtered candidates from filtering.py (Stage 5 Ph1).

Two scoring paths
  Path A  (query-free, always active):
    1. Self-attention over K candidates → attended embeddings + global token
    2. Semantic centrality   = dot(candidate, global_token)  / √d
    3. Semantic diversity    = 1 - max_sim to any other candidate
    4. Narrative flow        = directional change in time-sorted embedding arc

  Path B  (user query, optional):
    5. Query relevance       = cosine_sim(candidate, ImageBind_text(query))

Final score
  rerank_score = w_geo · geo + w_centrality · centrality
               + w_diversity · diversity + w_narrative · narrative
               + w_query · query_rel     (w_query = 0 if no query)

Public API: semantic_rerank
"""


from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# Helpers

def _norm01(x: torch.Tensor) -> torch.Tensor:
    """Min-max scale tensor to [0, 1]."""
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


# Self-attention block  (BiCMF-inspired, unsupervised)

class CandidateSelfAttention(nn.Module):
    """
    Self-attention over K candidate embeddings with a learned global token.

      - Operates on L2-normalized unified embeddings directly
      - K is preferably small (5-20), so the cost is negligible

    Architecture
    
    Input sequence: [global_token | cand_0 | cand_1 | … | cand_{K-1}]
                     shape [1, K+1, D]

    1. Multi-head self-attention (residual + LayerNorm)
    2. Position-wise FFN: Linear(D→2D) → GELU → Linear(2D→D) (residual + LayerNorm)

    Output
    attended   : [K, D]   attended candidate representations
    global_emb : [D]      attended global summary token
    """

    def __init__(self, dim: int = 512, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

        # Learnable global summary token — VideoLights global_rep_token analogue
        self.global_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier init → approximately uniform attention at startup."""
        nn.init.xavier_uniform_(self.attn.in_proj_weight)
        nn.init.zeros_(self.attn.in_proj_bias)
        nn.init.xavier_uniform_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        for layer in self.ffn:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, cand_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        cand_emb : [K, D]  L2-normalized candidate embeddings

        Returns
        attended   : [K, D]
        global_emb : [D]
        """
        # Prepend global token → [1, K+1, D]
        x = torch.cat([self.global_token, cand_emb.unsqueeze(0)], dim=1)

        # Residual self-attention
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)

        # Residual FFN
        x = self.norm2(x + self.ffn(x))

        global_emb = x[0, 0]   # [D]
        attended   = x[0, 1:]  # [K, D]
        return attended, global_emb


# Individual scoring signals

def _semantic_centrality(
    attended: torch.Tensor,
    global_emb: torch.Tensor,
) -> torch.Tensor:
    """
    How similar is each attended candidate to the global summary token?

    Analogous to VideoLights: dot(vid_mem, memory_global) / √d
    but applied to our attended embeddings rather than their trained memory.

    Returns [K] scores in [0, 1].
    """
    g = F.normalize(global_emb.unsqueeze(0), dim=-1)   # [1, D]
    a = F.normalize(attended, dim=-1)                   # [K, D]
    raw = (a * g).sum(dim=-1) / (attended.shape[-1] ** 0.5)
    return _norm01(raw)


def _semantic_diversity(attended: torch.Tensor) -> torch.Tensor:
    """
    Reward candidates that are maximally dissimilar to all other candidates.
    Penalises redundant highlights covering the same scene.

    Returns [K] scores in [0, 1].
    """
    K = attended.shape[0]
    if K == 1:
        return torch.ones(1, device=attended.device)

    a = F.normalize(attended, dim=-1)
    sim = a @ a.T                         # [K, K]
    sim.fill_diagonal_(-1.0)              # exclude self-similarity
    return _norm01(1.0 - sim.max(dim=1).values)


def _narrative_flow(
    attended: torch.Tensor,
    start_times: list[float],
) -> torch.Tensor:
    """
    Reward candidates that mark a sharp directional change in the semantic arc.

    A turning point is detected when the embedding direction before and after
    a candidate diverges (low cosine between the incoming and outgoing
    difference vectors). This surfaces climax moments and scene transitions.

    Returns [K] scores in [0, 1].
    """
    K = attended.shape[0]
    if K == 1:
        return torch.ones(1, device=attended.device)

    time_order = np.argsort(start_times)
    emb_sorted = attended[time_order]
    narrative  = torch.zeros(K, device=attended.device)

    for rank, orig_idx in enumerate(time_order):
        prev = max(rank - 1, 0)
        nxt  = min(rank + 1, K - 1)

        v_in  = F.normalize(
            (emb_sorted[rank] - emb_sorted[prev]).unsqueeze(0), dim=-1
        ).squeeze(0)
        v_out = F.normalize(
            (emb_sorted[nxt] - emb_sorted[rank]).unsqueeze(0), dim=-1
        ).squeeze(0)
        narrative[orig_idx] = 1.0 - (v_in * v_out).sum()

    return _norm01(narrative)


def _query_relevance(
    attended: torch.Tensor,
    query_emb: torch.Tensor,
) -> torch.Tensor:
    """
    Cosine similarity between each attended candidate and the user query.

    query_emb should be a [D] tensor from ImageBind's text encoder,
    already L2-normalized.

    Returns [K] scores in [0, 1].
    """
    a = F.normalize(attended, dim=-1)
    q = F.normalize(query_emb.unsqueeze(0), dim=-1)
    return _norm01((a * q).sum(dim=-1))


# Public API

def semantic_rerank(
    results:      list[dict],
    unified:      torch.Tensor,
    query_emb:    Optional[torch.Tensor] = None,
    w_geo:        float = 0.40,
    w_centrality: float = 0.20,
    w_diversity:  float = 0.15,
    w_narrative:  float = 0.10,
    w_query:      float = 0.15,
    attn_dim:     int   = 512,
    n_heads:      int   = 4,
    device:       str   = "cpu",
) -> tuple[list[dict], dict]:
    """
    Semantic reranking of filtered highlight candidates (Stage 5, Phase 2).

    Parameters
    ----------
    results      : list[dict] from get_highlights_by_window (Stage 5 Ph1)
    unified      : full-video fused embeddings [N, D]
    query_emb    : optional [D] user-query embedding from ImageBind text encoder.
                   When None, w_query is folded into w_geo automatically.
    w_geo        : weight for base geometric score (from Stage 5 Ph1)
    w_centrality : weight for semantic centrality signal
    w_diversity  : weight for semantic diversity signal
    w_narrative  : weight for narrative flow signal
    w_query      : weight for query relevance (0 when query_emb is None)
    attn_dim     : embedding dimension — must match unified.shape[-1]
    n_heads      : attention heads for CandidateSelfAttention
    device       : 'cpu' or 'cuda'

    Returns
    -------
    reranked_results : list[dict] sorted by rerank_score descending.
                       Each dict from results gains keys:
                           geo_score_norm, centrality, diversity,
                           narrative, query_relevance, rerank_score
    details          : dict with component score tensors and attended embeddings
    """
    if not results:
        empty = torch.tensor([])
        return [], {k: empty for k in [
            "centrality", "diversity", "narrative",
            "query_relevance", "rerank_score",
        ]}

    # Redistribute query weight when no query is provided
    if query_emb is None:
        w_geo   = w_geo + w_query
        w_query = 0.0

    w_sum = w_geo + w_centrality + w_diversity + w_narrative + w_query
    if abs(w_sum - 1.0) > 1e-4:
        raise ValueError(
            f"Weights must sum to 1.0, got {w_sum:.4f} "
            f"({w_geo}, {w_centrality}, {w_diversity}, {w_narrative}, {w_query})"
        )

    unified_norm = F.normalize(unified, dim=-1).to(device)

    # Build per-candidate embeddings (mean over member segments)
    cand_embs   : list[torch.Tensor] = []
    geo_scores  : list[float]        = []
    start_times : list[float]        = []

    for r in results:
        members = r.get("member_seg_idx") or [int(r.get("seg_idx", 0))]
        emb = F.normalize(unified_norm[members].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
        cand_embs.append(emb)
        geo_scores.append(float(r["geo_score"]))
        start_times.append(float(r["times"][0]))

    cand_emb   = torch.stack(cand_embs).to(device)
    base_geo_t = _norm01(torch.tensor(geo_scores, dtype=torch.float32, device=device))

    # Self-attention pass over candidates
    attn_block = CandidateSelfAttention(dim=attn_dim, n_heads=n_heads).to(device).eval()

    with torch.no_grad():
        attended, global_emb = attn_block(cand_emb)   # [K, D], [D]

    # Compute scoring signals
    centrality = _semantic_centrality(attended, global_emb)
    diversity  = _semantic_diversity(attended)
    narrative  = _narrative_flow(attended, start_times)

    if query_emb is not None:
        q_emb     = F.normalize(query_emb.to(device), dim=-1)
        query_rel = _query_relevance(attended, q_emb)
    else:
        query_rel = torch.zeros(len(results), device=device)

    rerank_score = (
        w_geo        * base_geo_t  +
        w_centrality * centrality  +
        w_diversity  * diversity   +
        w_narrative  * narrative   +
        w_query      * query_rel
    )

    order = rerank_score.argsort(descending=True).tolist()
    reranked: list[dict] = []
    for new_rank, idx in enumerate(order, start=1):
        item = dict(results[idx])
        item["rank"]            = new_rank
        item["geo_score_norm"]  = float(base_geo_t[idx])
        item["centrality"]      = float(centrality[idx])
        item["diversity"]       = float(diversity[idx])
        item["narrative"]       = float(narrative[idx])
        item["query_relevance"] = float(query_rel[idx]) if query_emb is not None else None
        item["rerank_score"]    = float(rerank_score[idx])
        reranked.append(item)

    details = {
        "centrality":      centrality,
        "diversity":       diversity,
        "narrative":       narrative,
        "query_relevance": query_rel,
        "rerank_score":    rerank_score,
        "order":           order,
        "attended_emb":    attended,
        "global_emb":      global_emb,
    }

    return reranked, details
