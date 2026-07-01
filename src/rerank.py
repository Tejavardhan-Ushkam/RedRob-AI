"""
rerank.py — Two-stage cross-encoder reranking.

Stage 1 (shallow): cross-encoder/ms-marco-MiniLM-L-6-v2 over top-1000 candidates.
Stage 2 (deep, optional): BAAI/bge-reranker-v2-m3 over surviving top-100.

This is the single biggest NDCG@10 lever (50% of the competition score) because
cross-encoders jointly encode (JD, candidate) pairs and capture interactions a
bi-encoder cannot. Offline precompute — no time limit.

Usage:
    python src/rerank.py --fused artifacts/fused_scores.parquet \
        --parsed artifacts/parsed.parquet --jd data/jd.json \
        --out artifacts/reranked.parquet
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DEFAULT_SHALLOW_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_DEEP_MODEL = "BAAI/bge-reranker-v2-m3"


# ── JD text builder ────────────────────────────────────────────────────────────

def build_jd_text(jd: dict) -> str:
    """Build the JD text string for cross-encoder pairing."""
    title = jd.get("title", "Senior AI Engineer")
    req = ", ".join(jd.get("required_skills", []))
    pref = ", ".join(jd.get("preferred_skills", []))
    min_exp = jd.get("min_experience_years", "")
    max_exp = jd.get("max_experience_years", "")
    location = jd.get("location", "")
    return (
        f"{title} | Required: {req} | Preferred: {pref} | "
        f"{min_exp}-{max_exp} years | Product company | {location}"
    )


def truncate_doc(doc: str, max_tokens: int = 400) -> str:
    """Truncate profile_doc to first max_tokens whitespace-separated tokens."""
    if not doc:
        return ""
    tokens = doc.split()
    if len(tokens) <= max_tokens:
        return doc
    return " ".join(tokens[:max_tokens])


# ── Model loading ──────────────────────────────────────────────────────────────

def load_cross_encoder(model_name: str, max_length: int, cache_dir: str):
    """Load a CrossEncoder model. Fail fast with helpful message if not cached."""
    try:
        from sentence_transformers import CrossEncoder
        log.info(f"Loading cross-encoder: {model_name}  (max_length={max_length})")
        model = CrossEncoder(model_name, max_length=max_length, cache_dir=cache_dir)
        return model
    except Exception as e:
        log.error(
            f"Failed to load cross-encoder '{model_name}': {e}\n"
            f"Pre-download with:\n"
            f"  python -c \"from sentence_transformers import CrossEncoder; "
            f"CrossEncoder('{model_name}', cache_dir='{cache_dir}')\""
        )
        return None


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Two-stage cross-encoder reranking.")
    parser.add_argument("--fused", required=True, help="artifacts/fused_scores.parquet")
    parser.add_argument("--parsed", required=True, help="artifacts/parsed.parquet")
    parser.add_argument("--jd", required=True, help="data/jd.json")
    parser.add_argument("--out", required=True, help="artifacts/reranked.parquet")
    parser.add_argument("--shallow-model", default=DEFAULT_SHALLOW_MODEL)
    parser.add_argument("--deep-model", default=DEFAULT_DEEP_MODEL,
                        help="Set to 'none' to skip deep reranking")
    parser.add_argument("--shallow-top-k", type=int, default=1000)
    parser.add_argument("--deep-top-k", type=int, default=100)
    parser.add_argument("--cache-dir", default="artifacts/model_cache")
    args = parser.parse_args()

    t_start = time.time()

    # ── Load JD ───────────────────────────────────────────────────────────────
    with open(args.jd, encoding="utf-8") as f:
        jd = json.load(f)
    jd_text = build_jd_text(jd)
    log.info(f"JD text: {jd_text[:200]}")

    # ── Load fused scores, filter to top-k ───────────────────────────────────
    log.info(f"Loading fused scores: {args.fused}")
    fused_df = pd.read_parquet(args.fused)
    top_df = fused_df[fused_df["in_top_k"] == True].copy()  # noqa: E712
    top_df = top_df.sort_values("fusion_rank").reset_index(drop=True)
    log.info(f"Candidates selected for shallow rerank: {len(top_df):,}")

    if len(top_df) == 0:
        log.error("No candidates with in_top_k=True — check fuse.py output")
        sys.exit(1)

    # ── Merge profile_doc from parsed ─────────────────────────────────────────
    log.info(f"Loading parsed profiles for text: {args.parsed}")
    parsed_df = pd.read_parquet(args.parsed, columns=["candidate_id", "profile_doc"])
    top_df = top_df.merge(parsed_df, on="candidate_id", how="left")

    missing_docs = top_df["profile_doc"].isna().sum()
    if missing_docs > 0:
        log.warning(f"{missing_docs} candidates missing profile_doc after merge — filling with empty string")
        top_df["profile_doc"] = top_df["profile_doc"].fillna("")

    assert len(top_df) == top_df["candidate_id"].nunique(), "Duplicate candidate_id after merge!"

    # Truncate docs for cross-encoder (leave headroom for JD + special tokens)
    top_df["truncated_doc"] = top_df["profile_doc"].apply(lambda d: truncate_doc(d, max_tokens=400))

    # Limit to shallow-top-k (top_df is already sorted by fusion_rank, should already be ≤ this)
    shallow_input = top_df.head(args.shallow_top_k).copy()
    log.info(f"Shallow rerank input: {len(shallow_input):,} candidates")

    # ── Stage 1: Shallow rerank (MiniLM) ──────────────────────────────────────
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    shallow_model = load_cross_encoder(args.shallow_model, max_length=512, cache_dir=args.cache_dir)
    if shallow_model is None:
        log.error("Cannot proceed without shallow reranker")
        sys.exit(1)

    log.info("Running shallow reranking (MiniLM)...")
    t0 = time.time()
    pairs = [(jd_text, doc) for doc in shallow_input["truncated_doc"].tolist()]
    shallow_scores = shallow_model.predict(
        pairs, batch_size=64, show_progress_bar=True
    ).astype(np.float32)
    shallow_time = time.time() - t0
    log.info(f"Shallow rerank done in {shallow_time:.1f}s  "
             f"({len(pairs)/shallow_time:.1f} pairs/sec)")

    shallow_input["shallow_rerank_score"] = shallow_scores
    shallow_input = shallow_input.sort_values("shallow_rerank_score", ascending=False).reset_index(drop=True)

    # ── Stage 2: Deep rerank (bge-reranker-v2-m3), optional ───────────────────
    deep_scores_map = {}
    deep_time = 0.0

    if args.deep_model.lower() != "none":
        deep_input = shallow_input.head(args.deep_top_k).copy()
        log.info(f"Deep rerank input: {len(deep_input):,} candidates")

        deep_model = load_cross_encoder(args.deep_model, max_length=8192, cache_dir=args.cache_dir)
        if deep_model is not None:
            log.info("Running deep reranking (bge-reranker-v2-m3)...")
            t0 = time.time()
            deep_pairs = [(jd_text, doc) for doc in deep_input["profile_doc"].tolist()]
            deep_scores = deep_model.predict(
                deep_pairs, batch_size=16, show_progress_bar=True
            ).astype(np.float32)
            deep_time = time.time() - t0
            log.info(f"Deep rerank done in {deep_time:.1f}s "
                     f"({len(deep_pairs)/deep_time:.1f} pairs/sec)")
            deep_scores_map = dict(zip(deep_input["candidate_id"], deep_scores))
        else:
            log.warning("Deep reranker unavailable — skipping Stage 2")
    else:
        log.info("Deep reranking skipped (--deep-model none)")

    # ── Combine ───────────────────────────────────────────────────────────────
    shallow_input["deep_rerank_score"] = shallow_input["candidate_id"].map(deep_scores_map)
    shallow_input["final_rerank_score"] = shallow_input["deep_rerank_score"].fillna(
        shallow_input["shallow_rerank_score"]
    )

    # Rank by final score
    shallow_input = shallow_input.sort_values("final_rerank_score", ascending=False).reset_index(drop=True)
    shallow_input["rerank_rank"] = np.arange(1, len(shallow_input) + 1)

    # ── Output columns ────────────────────────────────────────────────────────
    out_df = shallow_input[[
        "candidate_id", "fused_score", "shallow_rerank_score",
        "deep_rerank_score", "final_rerank_score", "rerank_rank",
    ]].copy()

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(str(out_path), index=False, engine="pyarrow")

    total_time = time.time() - t_start
    size_mb = out_path.stat().st_size / 1e6
    log.info(f"Saved: {out_path}  ({size_mb:.1f} MB, {len(out_df):,} rows)")
    log.info(f"Timing — shallow: {shallow_time:.1f}s, deep: {deep_time:.1f}s, total: {total_time:.1f}s")
    log.info(f"Top-5 by final_rerank_score:")
    for _, row in out_df.head(5).iterrows():
        log.info(f"  rank={row['rerank_rank']}  id={row['candidate_id']}  "
                 f"score={row['final_rerank_score']:.4f}")


if __name__ == "__main__":
    main()

