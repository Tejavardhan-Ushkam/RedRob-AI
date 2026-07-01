"""
rank.py — FINAL, TIME-CRITICAL ranking step. Must complete in <=5 minutes on CPU.

Per submission_spec.docx Sections 2-3 (Redrob Hackathon), the output CSV must have:
  - Columns IN THIS EXACT ORDER: candidate_id,rank,score,reasoning
  - Exactly 100 data rows (+1 header)
  - rank: int, each of 1..100 exactly once
  - score: non-increasing as rank increases (ties allowed)
  - Tie-break: candidate_id ASCENDING when scores are equal
  - Filename should be your team's participant ID (e.g. submission.csv) — set via --out

This step does ZERO inference:
  - No model loading, no embedding computation, no BM25 scoring, no reranking.
All scores are precomputed. This step is pure: load -> filter -> sort -> format -> write.

Usage:
    python src/rank.py --reranked artifacts/reranked.parquet \
        --features artifacts/features.parquet \
        --honeypot artifacts/honeypot_flags.parquet \
        --reasons artifacts/reasons.parquet \
        --out submission.csv
"""

import argparse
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

TIME_BUDGET_SECONDS = 300       # 5 minutes (submission_spec.docx Section 3)
TIME_WARNING_THRESHOLD = 240    # warn at 4 minutes


def minmax(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mn) / (mx - mn + 1e-9)


def main():
    t_start = time.time()
    log.info(f"=== FINAL RANKING STEP STARTED at {time.strftime('%H:%M:%S')} ===")
    log.info(f"Time budget: {TIME_BUDGET_SECONDS}s (5 minutes)")

    parser = argparse.ArgumentParser(description="Final <=5-min ranking step: load -> filter -> sort -> CSV.")
    parser.add_argument("--reranked", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--honeypot", required=True)
    parser.add_argument("--reasons", required=True)
    parser.add_argument("--out", required=True,
                        help="Output CSV path. Should be named after your team's participant ID, e.g. submission.csv")
    parser.add_argument("--alpha-rerank", type=float, default=0.60,
                        help="Weight on cross-encoder rerank score")
    parser.add_argument("--alpha-rules", type=float, default=0.40,
                        help="Weight on rule overlay score")
    args = parser.parse_args()

    assert abs(args.alpha_rerank + args.alpha_rules - 1.0) < 1e-6, \
        "alpha-rerank + alpha-rules must sum to 1.0"

    # ── 1. Load all artifacts (no inference, just I/O) ──────────────────────
    log.info("Loading precomputed artifacts...")
    df_reranked = pd.read_parquet(args.reranked)
    df_features = pd.read_parquet(args.features)
    df_honeypot = pd.read_parquet(
        args.honeypot, columns=["candidate_id", "is_honeypot", "honeypot_rules_fired"]
    )
    df_reasons = pd.read_parquet(args.reasons, columns=["candidate_id", "reasoning"])

    log.info(f"  reranked: {len(df_reranked):,} rows")
    log.info(f"  features: {len(df_features):,} rows")
    log.info(f"  honeypot: {len(df_honeypot):,} rows")
    log.info(f"  reasons : {len(df_reasons):,} rows")

    # ── 2. Merge ──────────────────────────────────────────────────────────────
    df = df_reranked.merge(df_features, on="candidate_id", how="left")
    df = df.merge(df_honeypot, on="candidate_id", how="left")
    df = df.merge(df_reasons, on="candidate_id", how="left")
    df["is_honeypot"] = df["is_honeypot"].fillna(False)
    df["rule_overlay_score"] = df["rule_overlay_score"].fillna(0.0)

    # ── 3. Normalize rerank score ─────────────────────────────────────────────
    df["rerank_norm"] = minmax(df["final_rerank_score"])

    # ── 4. Final score ────────────────────────────────────────────────────────
    df["final_score"] = (
        args.alpha_rerank * df["rerank_norm"]
        + args.alpha_rules * df["rule_overlay_score"]
    )

    # ── 5. Force honeypots to guaranteed bottom ───────────────────────────────
    honeypot_count_pre = df["is_honeypot"].sum()
    df.loc[df["is_honeypot"], "final_score"] = -1.0
    log.info(f"Honeypots forced to bottom: {honeypot_count_pre:,}")

    # ── 6. Round score to 4dp FIRST, then sort, so tie-break logic matches  ───
    #     what the official validator will see (it compares the literal score
    #     string column, and requires candidate_id-ascending tie-break on equal
    #     scores).
    df["final_score"] = df["final_score"].round(4)

    df = df.sort_values(
        ["final_score", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)

    # ── 7. Take top 100 (must all be non-honeypot) ────────────────────────────
    candidate_pool = df[df["final_score"] > -1.0].copy()
    top100 = candidate_pool.head(100).copy()
    top100["rank"] = np.arange(1, len(top100) + 1)

    # ── 8. Safety check: honeypot count in top-100 ────────────────────────────
    honeypot_in_top100 = top100["is_honeypot"].sum()
    if honeypot_in_top100 > 0:
        log.error(f"CRITICAL: {honeypot_in_top100} honeypots leaked into top-100! DQ risk!")
        sys.exit(1)
    log.info("Honeypot check passed: 0 honeypots in top-100 \u2713")

    # ── 9. Fill missing reasoning ──────────────────────────────────────────────
    missing_reasoning = top100["reasoning"].isna().sum()
    if missing_reasoning > 0:
        log.warning(f"{missing_reasoning} candidates missing reasoning — filling with default")
        top100["reasoning"] = top100["reasoning"].fillna("No reasoning available.")

    # ── 10. Validation block (mirrors validate_submission.py rules) ────────────
    log.info("Running validation checks...")
    assert len(top100) == 100, f"Expected exactly 100 rows, got {len(top100)}"
    assert list(top100["rank"]) == list(range(1, 101)), "Rank is not 1..100 with no gaps"
    scores = top100["final_score"].tolist()
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), \
        "score is not non-increasing by rank"
    # tie-break check: where scores are equal, candidate_id must be ascending
    for i in range(len(top100) - 1):
        if scores[i] == scores[i + 1]:
            c1 = top100.iloc[i]["candidate_id"]
            c2 = top100.iloc[i + 1]["candidate_id"]
            assert c1 <= c2, f"Tie-break violated at rank {i+1}/{i+2}: {c1} > {c2}"
    assert top100["candidate_id"].nunique() == 100, "Duplicate candidate_id in top-100"
    import re as _re
    bad_ids = top100[~top100["candidate_id"].str.match(r"^CAND_[0-9]{7}$")]
    if len(bad_ids) > 0:
        log.warning(f"{len(bad_ids)} candidate_ids don't match CAND_XXXXXXX pattern!")
    assert top100["is_honeypot"].sum() == 0, "Honeypot leaked into top-100"
    assert top100["reasoning"].isna().sum() == 0, "Null reasoning present"
    log.info("All validation checks passed \u2713")

    # ── 11. Format output CSV — EXACT column order per submission_spec.docx ────
    out_df = top100[["candidate_id", "rank", "final_score", "reasoning"]].copy()
    out_df = out_df.rename(columns={"final_score": "score"})
    out_df["score"] = out_df["score"].round(4)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(str(out_path), index=False)

    # ── 12. Summary logging ──────────────────────────────────────────────────────
    log.info(f"Saved: {out_path}")
    log.info("Top-10 candidates (sanity check):")
    for _, row in out_df.head(10).iterrows():
        log.info(f"  rank={row['rank']:3d}  id={row['candidate_id']:14s}  score={row['score']:.4f}")

    log.info(f"Final score range: [{out_df['score'].min():.4f}, {out_df['score'].max():.4f}]")
    log.info(f"Honeypots in top-100: {honeypot_in_top100}")

    elapsed = time.time() - t_start
    log.info(f"=== FINAL RANKING STEP COMPLETE in {elapsed:.1f}s ===")

    if elapsed > TIME_WARNING_THRESHOLD:
        log.warning(f"Elapsed time {elapsed:.1f}s is approaching the {TIME_BUDGET_SECONDS}s budget!")
    if elapsed > TIME_BUDGET_SECONDS:
        log.error(f"TIME BUDGET EXCEEDED: {elapsed:.1f}s > {TIME_BUDGET_SECONDS}s")
        sys.exit(1)

    log.info("")
    log.info("NEXT STEP: validate this file with the official validator before submitting:")
    log.info(f"  python validate_submission.py {out_path}")


if __name__ == "__main__":
    main()

