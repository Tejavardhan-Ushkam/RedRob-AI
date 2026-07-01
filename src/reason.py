"""
reason.py — Deterministic slot-filling reasoning strings for top-100 candidates.

Rewritten for the real Redrob schema. No LLM at inference time. Every slot is
populated ONLY from verified fields in parsed.parquet or features.parquet —
hallucination is structurally impossible.

Per submission_spec.docx Section 3 ("Reasoning column"), Stage 4 manual review
penalizes: empty reasoning, all-identical reasoning, templated reasoning that
just inserts the candidate's name, hallucinated skills/employers, reasoning
that contradicts the rank, and lack of variation across 10 sampled rows.

Usage:
    python src/reason.py --features artifacts/features.parquet \
        --honeypot artifacts/honeypot_flags.parquet \
        --reranked artifacts/reranked.parquet \
        --parsed artifacts/parsed.parquet \
        --out artifacts/reasons.parquet
"""

import argparse
import json
import logging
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

DOMAIN_SKILLS = {
    "embeddings", "sentence-transformers", "sentence transformers", "openai embeddings",
    "bge", "e5", "vector search", "vector database", "pinecone", "weaviate", "qdrant",
    "milvus", "opensearch", "elasticsearch", "faiss", "hybrid search",
    "recommendation systems", "recommender systems", "information retrieval", "ranking",
    "recsys", "nlp", "natural language processing", "bert", "transformers",
    "a/b testing", "ab testing", "personalization", "search", "relevance",
    "learning to rank", "ltr", "xgboost", "lora", "qlora", "peft", "fine-tuning llms",
    "rag", "retrieval augmented generation",
}


def safe_json_loads(s, default=None):
    if not s:
        return default if default is not None else []
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return default if default is not None else []


def minmax_norm(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mn) / (mx - mn)


def trust_weight(skill: dict, assessment_lookup: dict) -> float:
    import math
    duration = skill.get("duration_months") or 0
    endorsements = skill.get("endorsements") or 0
    name = skill.get("name", "")
    assessment = assessment_lookup.get(name)
    assess_frac = (assessment / 100.0) if assessment is not None else 0.5
    return math.log1p(duration) * assess_frac + 0.1 * endorsements


def matched_domain_skills(skills: list, assessment_lookup: dict) -> list:
    matched = []
    for s in skills:
        name = (s.get("name") or "").strip()
        if not name:
            continue
        name_lower = name.lower()
        if any(d in name_lower or name_lower in d for d in DOMAIN_SKILLS):
            matched.append((name, trust_weight(s, assessment_lookup), assessment_lookup.get(name)))
    matched.sort(key=lambda x: x[1], reverse=True)
    return matched


def top_trust_skills(skills: list, assessment_lookup: dict, n: int = 5) -> list:
    scored = sorted(skills, key=lambda s: trust_weight(s, assessment_lookup), reverse=True)
    return [(s.get("name", ""), assessment_lookup.get(s.get("name", ""))) for s in scored[:n] if s.get("name")]


def most_recent_role_str(career_history: list, current_title: str, current_company: str) -> str:
    if current_title and current_company:
        return f"{current_title} at {current_company}"
    if current_title:
        return current_title
    if career_history:
        r = career_history[0]
        return f"{r.get('title', 'unspecified role')} at {r.get('company', 'unspecified company')}"
    return "unspecified role"


def primary_background(career_history: list, current_title: str, current_industry: str) -> str:
    if current_title and current_industry:
        return f"{current_title} ({current_industry})"
    if career_history:
        r = career_history[0]
        return f"{r.get('title', 'unspecified role')} ({r.get('industry', 'unspecified industry')})"
    return "unspecified background"


def gap_acknowledgment(neg_penalty: float) -> str:
    if neg_penalty <= 0.25:
        return ""
    if neg_penalty <= 0.45:
        return "Some gaps versus the ideal profile worth noting."
    return "Several signals diverge from the JD's stated requirements."


def main_gap(neg_penalty: float, prod_serv: float, dom_skill: float, notice_days) -> str:
    candidates = []
    if prod_serv < -0.2:
        candidates.append(("services/consulting-heavy career history", abs(prod_serv)))
    if dom_skill < 0.15:
        candidates.append(("little evidence of embeddings/retrieval/ranking work", 1.0 - dom_skill))
    if notice_days is not None and not (isinstance(notice_days, float) and np.isnan(notice_days)) and notice_days > 60:
        candidates.append((f"long notice period ({int(notice_days)} days)", notice_days / 180.0))
    if neg_penalty > 0.4:
        candidates.append(("background diverges from the role's stated focus", neg_penalty))
    if not candidates:
        return "no major gap identified"
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[0][0]


def format_trust_skill_str(skill_tuples: list) -> str:
    parts = []
    for name, score in skill_tuples:
        if score is not None:
            parts.append(f"{name} (assessed {int(round(score))}/100)")
        else:
            parts.append(name)
    return ", ".join(parts) if parts else "no standout skills on record"


def behavioral_note(open_to_work: bool, last_active_date, recruiter_response_rate) -> str:
    """Surfaces the JD's explicit behavioral down-weighting requirement when relevant."""
    parts = []
    if open_to_work:
        parts.append("open to work")
    if last_active_date is not None and not pd.isna(last_active_date):
        try:
            days_inactive = (pd.Timestamp.today().date() - pd.Timestamp(last_active_date).date()).days
            if days_inactive > 90:
                parts.append(f"inactive for {days_inactive} days")
            elif days_inactive <= 14:
                parts.append("recently active")
        except Exception:
            pass
    if recruiter_response_rate is not None and not (isinstance(recruiter_response_rate, float) and np.isnan(recruiter_response_rate)):
        if recruiter_response_rate < 0.2:
            parts.append(f"low recruiter response rate ({recruiter_response_rate:.0%})")
        elif recruiter_response_rate > 0.7:
            parts.append(f"high recruiter response rate ({recruiter_response_rate:.0%})")
    return ", ".join(parts)


# ── Reasoning builder ────────────────────────────────────────────────────────

def build_reasoning(rank: int, profile_row: dict, feature_row: dict) -> str:
    skills = safe_json_loads(profile_row.get("skills_json"), [])
    career_history = safe_json_loads(profile_row.get("career_history_json"), [])
    assessment_lookup = safe_json_loads(profile_row.get("skill_assessment_scores_json"), {})

    current_title = profile_row.get("current_title") or "unspecified title"
    current_company = profile_row.get("current_company") or ""
    current_industry = profile_row.get("current_industry") or ""
    yoe = profile_row.get("years_of_experience")
    yoe_str = f"{yoe:.1f}" if yoe is not None and not (isinstance(yoe, float) and np.isnan(yoe)) else "unspecified"
    location = profile_row.get("location") or "unspecified location"
    open_to_work = profile_row.get("open_to_work_flag", False)
    last_active = profile_row.get("last_active_date")
    recruiter_rr = profile_row.get("recruiter_response_rate")
    notice_days = profile_row.get("notice_period_days")

    dom_skill_score = feature_row.get("domain_skill_score", 0.0)
    prod_serv_score = feature_row.get("product_vs_services_score", 0.0)
    neg_penalty = feature_row.get("negative_domain_penalty", 0.0)

    matched = matched_domain_skills(skills, assessment_lookup)
    domain_strengths_str = ", ".join(n for n, _, _ in matched[:5]) if matched else "no domain-specific skills matched"

    trust_skills = top_trust_skills(skills, assessment_lookup, n=3)
    trust_skills_str = format_trust_skill_str(trust_skills)

    role_str = most_recent_role_str(career_history, current_title, current_company)
    behavior_str = behavioral_note(open_to_work, last_active, recruiter_rr)

    if rank <= 10:
        product_signal = (
            f"Product-company background ({current_industry})" if prod_serv_score > 0.2
            else ("Mix of product and services roles" if prod_serv_score > -0.3 else "Primarily services-firm background")
        )
        reasoning = (
            f"Strong fit: {role_str}, {yoe_str}y experience. "
            f"Domain strengths: {domain_strengths_str}. "
            f"{product_signal}. "
            f"Location: {location}" + (f"; {behavior_str}." if behavior_str else ".") + " "
            f"Notable skills: {trust_skills_str}."
        ).replace("  ", " ")

    elif rank <= 30:
        gap = gap_acknowledgment(neg_penalty)
        reasoning = (
            f"Good fit: {role_str}, {yoe_str}y experience. "
            f"Domain strengths: {domain_strengths_str}. "
            + (f"{gap} " if gap else "")
            + (f"{behavior_str}." if behavior_str else "")
        ).strip()

    elif rank <= 60:
        gap = gap_acknowledgment(neg_penalty)
        top5 = top_trust_skills(skills, assessment_lookup, n=5)
        top5_str = format_trust_skill_str(top5)
        reasoning = (
            f"Partial fit: {yoe_str}y, background in {primary_background(career_history, current_title, current_industry)}. "
            f"Relevant skills: {top5_str}. "
            + (f"{gap}" if gap else "")
        ).strip()

    else:
        gap = main_gap(neg_penalty, prod_serv_score, dom_skill_score, notice_days)
        relevant_str = (
            f"Some relevant skills: {domain_strengths_str}" if dom_skill_score > 0.1
            else "Few relevant skills found on record"
        )
        behavior_suffix = f" {behavior_str}." if behavior_str else ""
        reasoning = (
            f"Limited fit: {yoe_str}y experience, primary background in "
            f"{primary_background(career_history, current_title, current_industry)}. "
            f"{relevant_str}. "
            f"Key gap: {gap}." + behavior_suffix
        )

    return " ".join(reasoning.split())  # collapse any double-spaces from conditional concatenation


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate template-based reasoning strings for top-N candidates.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--honeypot", required=True)
    parser.add_argument("--reranked", required=True)
    parser.add_argument("--parsed", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--top-n", type=int, default=100)
    args = parser.parse_args()

    t_start = time.time()

    log.info("Loading artifacts...")
    reranked_df = pd.read_parquet(args.reranked)
    features_df = pd.read_parquet(args.features)
    honeypot_df = pd.read_parquet(args.honeypot, columns=["candidate_id", "is_honeypot", "honeypot_rules_fired"])
    parsed_df = pd.read_parquet(args.parsed)

    df = reranked_df.merge(features_df, on="candidate_id", how="left")
    df = df.merge(honeypot_df, on="candidate_id", how="left")
    df["is_honeypot"] = df["is_honeypot"].fillna(False)

    df["rerank_norm"] = minmax_norm(df["final_rerank_score"])
    df["rule_overlay_score"] = df["rule_overlay_score"].fillna(0.0)
    df["final_score"] = 0.60 * df["rerank_norm"] + 0.40 * df["rule_overlay_score"]

    df.loc[df["is_honeypot"], "final_score"] = -1.0

    # Tie-break: candidate_id ascending (matches official validator requirement)
    df = df.sort_values(
        ["final_score", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    df["final_rank"] = np.arange(1, len(df) + 1)

    non_honeypot = df[df["final_score"] > -1.0].copy()
    top_n_df = non_honeypot.head(args.top_n).copy()
    log.info(f"Generating reasoning for top-{len(top_n_df)} non-honeypot candidates")

    honeypot_top = df[df["is_honeypot"]].copy()

    parsed_lookup = parsed_df.set_index("candidate_id").to_dict("index")

    reasons = []
    for _, row in top_n_df.iterrows():
        cid = row["candidate_id"]
        profile_row = parsed_lookup.get(cid, {})
        feature_row = row.to_dict()
        reasoning = build_reasoning(int(row["final_rank"]), profile_row, feature_row)
        reasons.append({
            "candidate_id": cid,
            "final_score": round(float(row["final_score"]), 4),
            "final_rank": int(row["final_rank"]),
            "reasoning": reasoning,
        })

    for _, row in honeypot_top.iterrows():
        cid = row["candidate_id"]
        rules = row.get("honeypot_rules_fired", "")
        reasons.append({
            "candidate_id": cid,
            "final_score": round(float(row["final_score"]), 4),
            "final_rank": int(row["final_rank"]),
            "reasoning": f"Profile flagged by consistency checklist: {rules}. Not included in ranking.",
        })

    out_df = pd.DataFrame(reasons)

    assert out_df["reasoning"].isna().sum() == 0, "Null reasoning detected!"
    unique_reasons = out_df["reasoning"].nunique()
    total_reasons = len(out_df)
    log.info(f"Reasoning uniqueness: {unique_reasons}/{total_reasons} unique strings")
    if unique_reasons < total_reasons * 0.95:
        log.warning("More than 5% duplicate reasoning strings — check template diversity")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(str(out_path), index=False, engine="pyarrow")

    elapsed = time.time() - t_start
    log.info(f"Saved: {out_path}  ({len(out_df):,} rows, {elapsed:.1f}s)")
    log.info("Sample reasoning (rank 1):")
    sample = out_df[out_df["final_rank"] == out_df["final_rank"].min()]
    if len(sample) > 0:
        log.info(f"  {sample.iloc[0]['reasoning']}")


if __name__ == "__main__":
    main()

