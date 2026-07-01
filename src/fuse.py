"""
fuse.py — Hybrid fusion of dense (BGE cosine) and sparse (BM25S) scores.

Uses Convex Combination (CC) by default (α=0.65 dense, 0.35 sparse).
Supports RRF as an ablation via --fusion rrf.

Why α=0.65:
    Per Bruch, Gai & Ingber (TOIS 2023, arXiv:2210.11934), CC outperforms RRF
    in-domain and out-of-domain with α ≈ 0.6-0.7 favouring the dense retriever
    for semantic matching tasks. 0.65 is the middle of that range.

Usage:
    python src/fuse.py --embeddings artifacts/embeddings.npz \
        --bm25 artifacts/bm25_index/ --jd data/jd.json \
        --out artifacts/fused_scores.parquet
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Normalisation helpers ─────────────────────────────────────────────────────

def minmax_norm(scores: np.ndarray) -> np.ndarray:
    """Min-max normalise scores to [0, 1]. Safe for constant arrays."""
    s_min, s_max = scores.min(), scores.max()
    if s_max == s_min:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - s_min) / (s_max - s_min)).astype(np.float32)


# ── Fusion methods ────────────────────────────────────────────────────────────

def convex_combination(
    dense_norm: np.ndarray,
    sparse_norm: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Convex combination: fused = alpha * dense + (1-alpha) * sparse
    Both inputs should already be min-max normalised to [0,1].
    """
    return (alpha * dense_norm + (1.0 - alpha) * sparse_norm).astype(np.float32)


def reciprocal_rank_fusion(
    dense_scores: np.ndarray,
    sparse_scores: np.ndarray,
    k: int = 60,
) -> np.ndarray:
    """
    Reciprocal Rank Fusion (ablation only).
    rrf = 1/(k + rank_dense) + 1/(k + rank_sparse)
    Ranks are 1-indexed (rank 1 = best score).
    """
    n = len(dense_scores)
    # argsort gives indices from lowest to highest; rank 1 = index at position n-1
    dense_ranks = n - dense_scores.argsort().argsort()   # rank 1 = highest score
    sparse_ranks = n - sparse_scores.argsort().argsort()
    rrf_scores = (1.0 / (k + dense_ranks) + 1.0 / (k + sparse_ranks)).astype(np.float32)
    return rrf_scores


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Hybrid score fusion: dense + sparse → fused scores.")
    parser.add_argument("--embeddings", required=True, help="artifacts/embeddings.npz")
    parser.add_argument("--bm25", required=True, help="artifacts/bm25_index/ directory")
    parser.add_argument("--jd", required=True, help="data/jd.json (metadata only)")
    parser.add_argument("--out", required=True, help="artifacts/fused_scores.parquet")
    parser.add_argument("--alpha", type=float, default=0.65,
                        help="Weight on dense score (0.0=sparse-only, 1.0=dense-only). Default=0.65")
    parser.add_argument("--top-k", type=int, default=1000,
                        help="Number of top candidates to pass to reranker. Default=1000")
    parser.add_argument("--fusion", choices=["cc", "rrf"], default="cc",
                        help="Fusion method: cc (convex combination) or rrf. Default=cc")
    args = parser.parse_args()

    t_start = time.time()
    log.info(f"Fusion method: {args.fusion}  |  alpha={args.alpha}  |  top-k={args.top_k}")

    # ── Load embeddings ───────────────────────────────────────────────────────
    log.info(f"Loading embeddings: {args.embeddings}")
    emb_data = np.load(args.embeddings, allow_pickle=True)
    cand_emb = emb_data["candidate_embeddings"]        # (N, 384) float32
    jd_emb = emb_data["jd_embedding"]                 # (384,) float32
    emb_ids = emb_data["candidate_ids"].tolist()       # list of str
    n = len(emb_ids)
    log.info(f"Embeddings loaded: {cand_emb.shape}")

    # ── Compute dense scores (dot product = cosine because L2-normalized) ─────
    log.info("Computing dense cosine scores...")
    dense_scores = (cand_emb @ jd_emb).astype(np.float32)  # (N,)
    log.info(f"Dense scores — max: {dense_scores.max():.4f}, mean: {dense_scores.mean():.4f}")

    # ── Load BM25 scores ──────────────────────────────────────────────────────
    bm25_dir = Path(args.bm25)
    bm25_scores_raw = np.load(str(bm25_dir / "bm25_scores.npy"))
    bm25_ids = np.load(str(bm25_dir / "candidate_ids.npy"), allow_pickle=True).tolist()
    log.info(f"BM25 scores loaded: {len(bm25_scores_raw):,} entries")

    # ── Align BM25 scores to embedding order (by candidate_id) ───────────────
    # Build lookup: candidate_id → bm25 score
    bm25_id_to_score = dict(zip(bm25_ids, bm25_scores_raw.astype(np.float32)))

    # Check overlap
    emb_set = set(emb_ids)
    bm25_set = set(bm25_ids)
    missing_in_bm25 = emb_set - bm25_set
    missing_in_emb = bm25_set - emb_set
    if missing_in_bm25:
        log.warning(f"{len(missing_in_bm25)} candidates in embeddings but not in BM25 — will use score 0.0")
    if missing_in_emb:
        log.warning(f"{len(missing_in_emb)} candidates in BM25 but not in embeddings — ignoring")

    # Aligned BM25 scores (same order as emb_ids)
    bm25_scores = np.array(
        [bm25_id_to_score.get(cid, 0.0) for cid in emb_ids],
        dtype=np.float32,
    )
    log.info(f"BM25 scores aligned — nonzero: {(bm25_scores > 0).sum():,}/{n:,}")

    # ── Normalise ─────────────────────────────────────────────────────────────
    dense_norm = minmax_norm(dense_scores)
    sparse_norm = minmax_norm(bm25_scores)

    # ── Fuse ──────────────────────────────────────────────────────────────────
    if args.fusion == "cc":
        fused_scores = convex_combination(dense_norm, sparse_norm, alpha=args.alpha)
        log.info(f"CC fusion: {args.alpha:.2f}*dense + {1-args.alpha:.2f}*sparse")
    else:
        fused_scores = reciprocal_rank_fusion(dense_scores, bm25_scores)
        log.info("RRF fusion (ablation mode)")

    # ── Rank ──────────────────────────────────────────────────────────────────
    # argsort descending → fusion_rank (1-indexed)
    sorted_indices = np.argsort(fused_scores)[::-1]
    fusion_rank = np.empty(n, dtype=np.int32)
    fusion_rank[sorted_indices] = np.arange(1, n + 1, dtype=np.int32)

    in_top_k = fusion_rank <= args.top_k

    # ── Diagnostics ───────────────────────────────────────────────────────────
    rho, p_val = spearmanr(dense_scores, bm25_scores)
    log.info(f"Spearman correlation (dense vs BM25): rho={rho:.4f}  p={p_val:.4g}")
    log.info(f"Fused scores — max: {fused_scores.max():.4f}, mean: {fused_scores.mean():.4f}")
    log.info(f"Top-{args.top_k} candidates selected")

    # ── Build output DataFrame ────────────────────────────────────────────────
    df = pd.DataFrame({
        "candidate_id": emb_ids,
        "dense_score": dense_scores,
        "bm25_score": bm25_scores,
        "dense_norm": dense_norm,
        "bm25_norm": sparse_norm,
        "fused_score": fused_scores,
        "fusion_rank": fusion_rank,
        "in_top_k": in_top_k,
    })

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(str(out_path), index=False, engine="pyarrow")

    elapsed = time.time() - t_start
    size_mb = out_path.stat().st_size / 1e6
    log.info(f"Saved: {out_path}  ({size_mb:.1f} MB, {len(df):,} rows, {elapsed:.1f}s total)")
    log.info(f"  in_top_k=True: {in_top_k.sum():,}")
    log.info(f"  fusion_rank 1 candidate_id: {df.loc[df['fusion_rank']==1, 'candidate_id'].values[0]}")


if __name__ == "__main__":
    main()

