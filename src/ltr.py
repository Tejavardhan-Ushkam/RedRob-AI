"""
ltr.py — OPTIONAL Stage 2: LightGBM LambdaMART ranker on silver/hand labels.

WARNING: Only ship this if ablations on a hand-labeled validation set show
clear NDCG@10 improvement over rule-overlay-only ranking, AND you can explain
feature importances. LambdaMART is only as good as its labels — if labels are
generated from the same features fed to the model, you learn a tautology.

Usage:
    python src/ltr.py --features artifacts/features.parquet \
        --labels eval/silver_labels.csv \
        --reranked artifacts/reranked.parquet \
        --parsed artifacts/parsed.parquet \
        --out-model artifacts/lgbm_ranker.pkl \
        --out-scores artifacts/ltr_scores.parquet
"""

import argparse
import logging
import pickle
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

FEATURE_COLUMNS = [
    # from features.parquet
    "domain_skill_score", "product_vs_services_score", "title_relevance_score",
    "experience_band_score", "negative_domain_penalty", "location_score",
    "notice_period_score", "availability_score",
    # from reranked.parquet
    "final_rerank_score", "fused_score",
    # from parsed.parquet (real Redrob schema — these live on the flattened
    # candidate row, NOT in features.parquet)
    "avg_tenure_months", "num_roles", "num_certifications",
    "profile_completeness_score", "recruiter_response_rate",
    "interview_completion_rate", "github_activity_score",
]
# Columns that must be pulled from parsed.parquet rather than features.parquet
PARSED_ONLY_COLUMNS = [
    "avg_tenure_months", "num_roles", "num_certifications",
    "profile_completeness_score", "recruiter_response_rate",
    "interview_completion_rate", "github_activity_score",
]


# ── Silver label generation ────────────────────────────────────────────────────

def generate_silver_labels(features_df: pd.DataFrame, honeypot_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Heuristic silver-label generator (used only when no labels file exists).
    Tier 3: domain_skill_score > 0.7 AND product_vs_services_score > 0 AND negative_domain_penalty < 0.2
    Tier 2: domain_skill_score > 0.4 AND negative_domain_penalty < 0.4
    Tier 1: domain_skill_score > 0.2
    Tier 0: otherwise OR is_honeypot
    """
    df = features_df.copy()

    def label_row(r):
        if r.get("domain_skill_score", 0) > 0.7 and r.get("product_vs_services_score", 0) > 0 \
                and r.get("negative_domain_penalty", 1) < 0.2:
            return 3
        if r.get("domain_skill_score", 0) > 0.4 and r.get("negative_domain_penalty", 1) < 0.4:
            return 2
        if r.get("domain_skill_score", 0) > 0.2:
            return 1
        return 0

    df["relevance_tier"] = df.apply(label_row, axis=1)

    if honeypot_df is not None:
        honeypot_ids = set(honeypot_df[honeypot_df["is_honeypot"]]["candidate_id"])
        df.loc[df["candidate_id"].isin(honeypot_ids), "relevance_tier"] = 0

    tier_counts = df["relevance_tier"].value_counts().sort_index()
    log.info("Silver label distribution:")
    for tier, count in tier_counts.items():
        log.info(f"  Tier {tier}: {count:,}")

    return df[["candidate_id", "relevance_tier"]]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="OPTIONAL Stage 2: LightGBM LambdaMART ranker.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--labels", required=True, help="eval/silver_labels.csv (auto-generated if missing)")
    parser.add_argument("--reranked", required=True)
    parser.add_argument("--parsed", required=True, help="artifacts/parsed.parquet (for behavioral/tenure columns)")
    parser.add_argument("--out-model", required=True)
    parser.add_argument("--out-scores", required=True)
    parser.add_argument("--eval-labels", default=None, help="eval/hand_labels.csv for evaluation")
    args = parser.parse_args()

    try:
        import lightgbm as lgb
    except ImportError:
        log.error("lightgbm not installed. Run: pip install lightgbm")
        sys.exit(1)

    t_start = time.time()

    # ── Load features + reranked, merge ───────────────────────────────────────
    log.info("Loading features and reranked scores...")
    features_df = pd.read_parquet(args.features)
    reranked_df = pd.read_parquet(args.reranked, columns=["candidate_id", "final_rerank_score", "fused_score"])
    df = features_df.merge(reranked_df, on="candidate_id", how="left")

    # Pull behavioral/tenure columns from parsed.parquet (real schema keeps
    # these on the flattened candidate row, not in features.parquet)
    available_parsed_cols = ["candidate_id"] + PARSED_ONLY_COLUMNS
    parsed_df = pd.read_parquet(args.parsed)
    existing_parsed_cols = [c for c in available_parsed_cols if c in parsed_df.columns]
    df = df.merge(parsed_df[existing_parsed_cols], on="candidate_id", how="left")

    # ── Load or generate silver labels ────────────────────────────────────────
    labels_path = Path(args.labels)
    if labels_path.exists():
        log.info(f"Loading labels: {labels_path}")
        labels_df = pd.read_csv(labels_path)
    else:
        log.warning(f"Labels file not found at {labels_path} — AUTO-GENERATING silver labels.")
        log.warning("Auto-generated labels are heuristic and SHOULD BE REVIEWED before trusting results.")
        labels_df = generate_silver_labels(features_df)
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        labels_df.to_csv(str(labels_path), index=False)
        log.info(f"Silver labels saved to: {labels_path}")

    df = df.merge(labels_df[["candidate_id", "relevance_tier"]], on="candidate_id", how="inner")
    log.info(f"Training set: {len(df):,} labeled candidates")

    if len(df) < 20:
        log.error("Too few labeled candidates (<20) to train a meaningful ranker. Aborting.")
        sys.exit(1)

    # ── Prepare features ───────────────────────────────────────────────────────
    available_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    missing_cols = set(FEATURE_COLUMNS) - set(available_cols)
    if missing_cols:
        log.warning(f"Missing feature columns (skipped): {missing_cols}")

    X = df[available_cols].copy()
    X = X.fillna(0.0)
    y = df["relevance_tier"].values

    # ── Train/val split (simple 80/20, single query group) ───────────────────
    n = len(df)
    split_idx = int(n * 0.8)
    # Shuffle deterministically
    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    train_idx, val_idx = perm[:split_idx], perm[split_idx:]

    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_val, y_val = X.iloc[val_idx], y[val_idx]

    if len(X_val) == 0:
        log.warning("Validation split empty — using train set for eval (not ideal)")
        X_val, y_val = X_train, y_train

    # ── LightGBM LambdaMART config ────────────────────────────────────────────
    params = dict(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[10, 50],
        lambdarank_truncation_level=13,
        num_leaves=31,
        learning_rate=0.05,
        n_estimators=300,
        min_child_samples=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    log.info("Training LightGBM LambdaMART ranker...")
    model = lgb.LGBMRanker(**params)
    model.fit(
        X_train, y_train,
        group=[len(X_train)],
        eval_set=[(X_val, y_val)],
        eval_group=[[len(X_val)]],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(50)],
    )

    train_time = time.time() - t_start
    log.info(f"Training complete in {train_time:.1f}s")

    # ── Feature importances ───────────────────────────────────────────────────
    importances = sorted(
        zip(available_cols, model.feature_importances_),
        key=lambda x: x[1], reverse=True
    )
    log.info("Top-10 feature importances (gain):")
    for name, imp in importances[:10]:
        log.info(f"  {name:30s}: {imp}")

    # ── Score all candidates ──────────────────────────────────────────────────
    all_scores = model.predict(X)
    out_scores_df = pd.DataFrame({
        "candidate_id": df["candidate_id"].values,
        "ltr_score": all_scores.astype(np.float32),
    })

    # ── Save model + scores ───────────────────────────────────────────────────
    out_model_path = Path(args.out_model)
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_model_path, "wb") as f:
        pickle.dump(model, f)
    log.info(f"Model saved: {out_model_path}")

    out_scores_path = Path(args.out_scores)
    out_scores_path.parent.mkdir(parents=True, exist_ok=True)
    out_scores_df.to_parquet(str(out_scores_path), index=False, engine="pyarrow")
    log.info(f"Scores saved: {out_scores_path}  ({len(out_scores_df):,} rows)")

    # ── Optional evaluation against hand labels ───────────────────────────────
    if args.eval_labels and Path(args.eval_labels).exists():
        from metrics import competition_score

        hand_labels_df = pd.read_csv(args.eval_labels)
        eval_df = df.merge(
            hand_labels_df[["candidate_id", "relevance_tier"]],
            on="candidate_id", suffixes=("", "_hand"), how="inner",
        )
        if len(eval_df) > 0:
            eval_df["ltr_score"] = model.predict(eval_df[available_cols].fillna(0.0))

            # Rank by LTR score
            ltr_ranked = eval_df.sort_values("ltr_score", ascending=False)
            ltr_relevances = ltr_ranked["relevance_tier_hand"].tolist()
            ltr_result = competition_score(ltr_relevances)

            # Rank by rule_overlay_score only (baseline)
            rule_ranked = eval_df.sort_values("rule_overlay_score", ascending=False)
            rule_relevances = rule_ranked["relevance_tier_hand"].tolist()
            rule_result = competition_score(rule_relevances)

            log.info("=== Evaluation vs hand labels ===")
            log.info(f"Rule-overlay-only composite: {rule_result['composite']:.4f}")
            log.info(f"LTR composite:               {ltr_result['composite']:.4f}")
            improvement = ltr_result["composite"] - rule_result["composite"]
            log.info(f"Improvement: {improvement:+.4f}")
            if improvement <= 0:
                log.warning("LTR did NOT improve over rule-overlay baseline. Consider not shipping Stage 2.")
        else:
            log.warning("No overlapping candidates between eval-labels and feature set.")

    elapsed = time.time() - t_start
    log.info(f"=== ltr.py complete in {elapsed:.1f}s ===")


if __name__ == "__main__":
    main()

