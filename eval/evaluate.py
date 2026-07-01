"""
evaluate.py — Evaluate output_ranking.csv against hand-labeled data.

Computes NDCG@10/50, MAP, P@10, composite score on the hand-labeled subset,
checks honeypot count in top-100, and runs a "trap-falling-out" diagnostic.

Usage:
    python eval/evaluate.py --ranking output_ranking.csv \
        --hand-labels eval/hand_labels.csv \
        --honeypot artifacts/honeypot_flags.parquet \
        --features artifacts/features.parquet
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# Allow importing metrics.py from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metrics import competition_score  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate output_ranking.csv against hand labels.")
    parser.add_argument("--ranking", required=True, help="output_ranking.csv")
    parser.add_argument("--hand-labels", required=True, help="eval/hand_labels.csv")
    parser.add_argument("--honeypot", required=True, help="artifacts/honeypot_flags.parquet")
    parser.add_argument("--features", required=True, help="artifacts/features.parquet")
    args = parser.parse_args()

    # ── Load ──────────────────────────────────────────────────────────────────
    ranking_df = pd.read_csv(args.ranking)
    hand_labels_df = pd.read_csv(args.hand_labels)
    # Filter out placeholder example rows
    hand_labels_df = hand_labels_df[~hand_labels_df["candidate_id"].str.startswith("EXAMPLE_")]

    if len(hand_labels_df) < 10:
        log.warning(
            f"Only {len(hand_labels_df)} real hand labels found (need ≥10 for meaningful eval). "
            "Fill out eval/hand_labels.csv with real candidate_ids and relevance tiers."
        )
        if len(hand_labels_df) == 0:
            log.error("No hand labels available — exiting.")
            sys.exit(1)

    honeypot_df = pd.read_parquet(args.honeypot, columns=["candidate_id", "is_honeypot", "honeypot_rules_fired"])
    features_df = pd.read_parquet(args.features)

    # ── Compute composite score on hand-labeled subset ────────────────────────
    merged = ranking_df.merge(hand_labels_df, on="candidate_id", how="inner")
    merged = merged.sort_values("rank")
    log.info(f"Hand-labeled candidates found in ranking: {len(merged)}/{len(hand_labels_df)}")

    if len(merged) > 0:
        relevances = merged["relevance_tier"].tolist()
        result = competition_score(relevances)
        log.info("=== Competition Score (on hand-labeled subset) ===")
        log.info(f"  NDCG@10   : {result['ndcg_10']:.4f}")
        log.info(f"  NDCG@50   : {result['ndcg_50']:.4f}")
        log.info(f"  MAP       : {result['map']:.4f}")
        log.info(f"  P@10      : {result['p_10']:.4f}")
        log.info(f"  Composite : {result['composite']:.4f}")
    else:
        log.warning("No hand-labeled candidates appear in the ranking output.")

    # ── Coverage diagnostics ───────────────────────────────────────────────────
    for k in (10, 50, 100):
        in_top_k = merged[merged["rank"] <= k]
        log.info(f"Hand-labeled candidates in top-{k}: {len(in_top_k)}")

    # ── Honeypot count in top-100 ───────────────────────────────────────────────
    top100_ids = set(ranking_df["candidate_id"])
    honeypot_in_top100 = honeypot_df[
        honeypot_df["candidate_id"].isin(top100_ids) & honeypot_df["is_honeypot"]
    ]
    log.info(f"Honeypots in top-100: {len(honeypot_in_top100)} (DQ threshold: >10)")
    if len(honeypot_in_top100) > 10:
        log.error("DQ RISK: honeypot count exceeds 10% threshold!")
    for _, row in honeypot_in_top100.iterrows():
        log.warning(f"  Honeypot in top-100: {row['candidate_id']} ({row['honeypot_rules_fired']})")

    # ── Trap-falling-out diagnostic ─────────────────────────────────────────────
    log.info("=== Trap-falling-out diagnostic ===")
    features_in_top100 = features_df[features_df["candidate_id"].isin(top100_ids)]
    keyword_stuffers = features_in_top100[
        (features_in_top100["negative_domain_penalty"] > 0.7)
    ]
    if len(keyword_stuffers) > 0:
        log.warning(f"{len(keyword_stuffers)} high-negative-penalty candidates survived into top-100:")
        for cid in keyword_stuffers["candidate_id"].tolist()[:10]:
            rank = ranking_df.loc[ranking_df["candidate_id"] == cid, "rank"].values
            log.warning(f"  {cid} (rank={rank[0] if len(rank) else '?'})")
    else:
        log.info("No high-negative-penalty candidates found in top-100 ✓")


if __name__ == "__main__":
    main()

