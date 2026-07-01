"""
ablation.py — Run pipeline configuration ablations and compare on hand-labeled data.

Configurations compared:
  Dense only, Sparse only, Hybrid CC α=0.65, + Shallow rerank, + Deep rerank,
  + Rule overlay, + Honeypot filter.

Usage:
    python eval/ablation.py --hand-labels eval/hand_labels.csv --artifacts-dir artifacts/
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metrics import competition_score  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def minmax(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mn) / (mx - mn + 1e-9)


def score_config(name: str, ranking_df: pd.DataFrame, hand_labels: pd.DataFrame, sort_col: str, ascending=False):
    """Sort ranking_df by sort_col, merge with hand labels, compute composite score."""
    ranked = ranking_df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    merged = ranked.merge(hand_labels, on="candidate_id", how="inner").sort_values("rank")
    if len(merged) == 0:
        return name, None
    relevances = merged["relevance_tier"].tolist()
    result = competition_score(relevances)
    return name, result


def main():
    parser = argparse.ArgumentParser(description="Run ablation comparisons against hand labels.")
    parser.add_argument("--hand-labels", required=True)
    parser.add_argument("--artifacts-dir", required=True)
    args = parser.parse_args()

    artifacts = Path(args.artifacts_dir)

    hand_labels_df = pd.read_csv(args.hand_labels)
    hand_labels_df = hand_labels_df[~hand_labels_df["candidate_id"].str.startswith("EXAMPLE_")]

    if len(hand_labels_df) < 10:
        log.warning(f"Only {len(hand_labels_df)} hand labels — ablation results will be noisy.")
    if len(hand_labels_df) == 0:
        log.error("No hand labels available. Fill out eval/hand_labels.csv first.")
        sys.exit(1)

    fused_path = artifacts / "fused_scores.parquet"
    reranked_path = artifacts / "reranked.parquet"
    features_path = artifacts / "features.parquet"
    honeypot_path = artifacts / "honeypot_flags.parquet"

    results = []

    # ── Dense only / Sparse only / Hybrid (from fused_scores.parquet) ─────────
    if fused_path.exists():
        fused_df = pd.read_parquet(fused_path)
        results.append(score_config("Dense only", fused_df, hand_labels_df, "dense_norm"))
        results.append(score_config("Sparse only", fused_df, hand_labels_df, "bm25_norm"))
        results.append(score_config("Hybrid CC (fused)", fused_df, hand_labels_df, "fused_score"))
    else:
        log.warning(f"{fused_path} not found — skipping dense/sparse/hybrid ablations")

    # ── + Shallow / Deep rerank (from reranked.parquet) ────────────────────────
    if reranked_path.exists():
        reranked_df = pd.read_parquet(reranked_path)
        results.append(score_config("+ Shallow rerank", reranked_df, hand_labels_df, "shallow_rerank_score"))
        if "deep_rerank_score" in reranked_df.columns and reranked_df["deep_rerank_score"].notna().any():
            deep_df = reranked_df.dropna(subset=["deep_rerank_score"])
            results.append(score_config("+ Deep rerank", deep_df, hand_labels_df, "deep_rerank_score"))
        results.append(score_config("+ Final rerank", reranked_df, hand_labels_df, "final_rerank_score"))
    else:
        log.warning(f"{reranked_path} not found — skipping rerank ablations")

    # ── + Rule overlay (combine reranked + features) ───────────────────────────
    if reranked_path.exists() and features_path.exists():
        reranked_df = pd.read_parquet(reranked_path)
        features_df = pd.read_parquet(features_path)
        combo = reranked_df.merge(features_df, on="candidate_id", how="left")
        combo["rule_overlay_score"] = combo["rule_overlay_score"].fillna(0.0)
        combo["rerank_norm"] = minmax(combo["final_rerank_score"])
        combo["combined_score"] = 0.60 * combo["rerank_norm"] + 0.40 * combo["rule_overlay_score"]
        results.append(score_config("+ Rule overlay", combo, hand_labels_df, "combined_score"))

        # ── + Honeypot filter ────────────────────────────────────────────────────
        if honeypot_path.exists():
            honeypot_df = pd.read_parquet(honeypot_path, columns=["candidate_id", "is_honeypot"])
            combo2 = combo.merge(honeypot_df, on="candidate_id", how="left")
            combo2["is_honeypot"] = combo2["is_honeypot"].fillna(False)
            combo2.loc[combo2["is_honeypot"], "combined_score"] = -1.0
            results.append(score_config("+ Honeypot filter", combo2, hand_labels_df, "combined_score"))
        else:
            log.warning(f"{honeypot_path} not found — skipping honeypot ablation")
    else:
        log.warning("Skipping rule-overlay / honeypot ablations (missing inputs)")

    # ── Print table ────────────────────────────────────────────────────────────
    print()
    header = f"{'Configuration':<24} | {'NDCG@10':>7} | {'NDCG@50':>7} | {'MAP':>6} | {'P@10':>6} | {'Composite':>9}"
    print(header)
    print("-" * len(header))
    for name, result in results:
        if result is None:
            print(f"{name:<24} | {'N/A':>7} | {'N/A':>7} | {'N/A':>6} | {'N/A':>6} | {'N/A':>9}")
        else:
            print(
                f"{name:<24} | {result['ndcg_10']:7.4f} | {result['ndcg_50']:7.4f} | "
                f"{result['map']:6.4f} | {result['p_10']:6.4f} | {result['composite']:9.4f}"
            )
    print()


if __name__ == "__main__":
    main()

