"""
features.py — Structured, interpretable feature engineering for top-1000 candidates.

Rewritten for the real Redrob Hackathon JD and candidate schema. Encodes the JD's
explicit "things we absolutely do NOT want" and behavioral down-weighting requirements:
  - Pure research / no production deployment -> reject
  - LangChain-only <12mo without pre-LLM ML -> reject
  - No production code in 18mo (pure architecture/tech-lead) -> reject
  - Title-chasers (job hoppers, avg tenure < 18mo) -> reject
  - Framework enthusiasts (keyword-stuffed skills, no systems depth) -> reject
  - Services-only career (TCS/Infosys/Wipro/Accenture/Cognizant/Capgemini etc.) -> reject
    UNLESS currently there but with prior product-company experience
  - CV/speech/robotics-primary without NLP/IR exposure -> reject
  - Closed-source-only 5+ years with zero external validation -> reject
  - Behavioral down-weighting: inactive candidates / low recruiter response rate

Usage:
    python src/features.py --parsed artifacts/parsed.parquet \
        --reranked artifacts/reranked.parquet --jd data/jd.json \
        --out artifacts/features.parquet
"""

import argparse
import json
import logging
import math
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Curated keyword sets (derived from job_description.docx) ──────────────────

POSITIVE_TITLE_KEYWORDS = {
    "senior", "ai", "ml", "machine", "learning", "engineer", "search",
    "recsys", "recommendation", "ranking", "nlp", "ir", "information",
    "retrieval", "data", "scientist", "applied",
}

# JD: "embeddings-based retrieval", "vector databases or hybrid search infra"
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

# JD explicit "do NOT want" company list
SERVICES_FIRMS = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "mphasis", "ltimindtree",
}

PRODUCT_INDUSTRY_POSITIVE = {
    "software product", "saas", "internet", "product", "technology", "e-commerce",
    "fintech", "ai", "artificial intelligence",
}
PRODUCT_INDUSTRY_NEGATIVE = {"it services", "consulting", "staffing", "outsourcing"}

PRODUCTION_DEPLOYMENT_PHRASES = [
    "production", "shipped", "launched", "deployed", "served", "qps",
    "scale", "users", "real users", "live system", "owned the",
]

CV_SPEECH_ROBOTICS_KEYWORDS = {
    "computer vision", "speech recognition", "robotics", "embedded systems",
    "image processing", "object detection", "image classification", "ocr",
    "slam", "lidar", "tts", "text-to-speech", "asr",
}

NLP_IR_KEYWORDS = {
    "nlp", "natural language processing", "information retrieval", "ir",
    "search", "ranking", "recommendation", "recsys", "embeddings", "bert",
    "transformers", "rag", "llm",
}

LANGCHAIN_KEYWORDS = {"langchain", "llamaindex", "openai api", "llama index"}
PRE_LLM_ML_KEYWORDS = {
    "pytorch", "tensorflow", "scikit-learn", "sklearn", "xgboost", "lightgbm",
    "deep learning", "machine learning", "neural network", "embeddings",
    "feature engineering", "spark mllib",
}

EXTERNAL_VALIDATION_KEYWORDS = [
    "open-source", "open source", "github", "paper", "publication", "talk",
    "conference", "blog", "contributed to",
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def safe_json_loads(s, default=None):
    if not s:
        return default if default is not None else []
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return default if default is not None else []


def re_tokenize(text: str) -> list:
    import re
    return [t for t in re.split(r"[^a-zA-Z0-9]+", text.lower()) if t]


def title_relevance_score(title: str) -> float:
    """Jaccard-style overlap between title tokens and positive keyword set."""
    if not title:
        return 0.0
    tokens = set(re_tokenize(title))
    if not tokens:
        return 0.0
    matches = tokens & POSITIVE_TITLE_KEYWORDS
    return min(1.0, len(matches) / max(len(tokens), 1) * 3.0)


def trust_weight(skill: dict, assessment_lookup: dict) -> float:
    duration = skill.get("duration_months") or 0
    endorsements = skill.get("endorsements") or 0
    name = skill.get("name", "")
    assessment = assessment_lookup.get(name)
    assess_frac = (assessment / 100.0) if assessment is not None else 0.5
    return math.log1p(duration) * assess_frac + 0.1 * endorsements


def domain_skill_score(skills: list, assessment_lookup: dict) -> float:
    """Trust-weighted overlap with domain skill set (embeddings/retrieval/ranking/etc)."""
    if not skills:
        return 0.0
    total = 0.0
    for s in skills:
        name = (s.get("name") or "").lower().strip()
        if any(d in name or name in d for d in DOMAIN_SKILLS):
            total += trust_weight(s, assessment_lookup)
    return min(1.0, total / 3.0)


def is_services_firm(company: str) -> bool:
    company_lower = (company or "").lower()
    return any(firm in company_lower for firm in SERVICES_FIRMS)


def product_vs_services_score(career_history: list, current_company: str, current_industry: str) -> float:
    """
    Weighted average product(+1) vs services(-1) signal across roles.
    Special-cases the JD's explicit rule: currently-at-services-firm is OK if
    candidate has PRIOR product-company experience.
    """
    if not career_history:
        return 0.0

    total_weight = 0.0
    weighted_sum = 0.0
    has_product_experience = False
    has_services_only = True

    for role in career_history:
        duration = role.get("duration_months") or 1.0
        industry = (role.get("industry") or "").lower()
        company = role.get("company") or ""
        desc = (role.get("description") or "").lower()

        signal = 0.0
        role_is_services = is_services_firm(company) or any(k in industry for k in PRODUCT_INDUSTRY_NEGATIVE)
        role_is_product = any(k in industry for k in PRODUCT_INDUSTRY_POSITIVE) and not role_is_services

        if role_is_product:
            signal += 1.0
            has_product_experience = True
            has_services_only = False
        if role_is_services:
            signal -= 1.0
        if any(k in desc for k in PRODUCTION_DEPLOYMENT_PHRASES):
            signal += 0.5

        signal = max(-1.0, min(1.0, signal))
        weighted_sum += signal * duration
        total_weight += duration

    base_score = (weighted_sum / total_weight) if total_weight > 0 else 0.0
    base_score = max(-1.0, min(1.0, base_score))

    # JD special case: currently at a services firm is OK if prior product experience exists.
    # Soften the penalty for the *current* role if there's product history elsewhere.
    if has_product_experience and is_services_firm(current_company):
        base_score = max(base_score, 0.0)  # neutral floor, not punished as hard

    return base_score


def negative_domain_penalty(
    skills: list,
    career_history: list,
    assessment_lookup: dict,
    current_company: str,
    notice_period_days,
    cert_count: int,
    education: list,
) -> float:
    """
    Composite of sub-signals matching the JD's explicit anti-wants:
      (a) pure research / no production deployment
      (b) langchain-only <12mo without pre-LLM ML
      (c) no production code in 18mo (architecture/tech-lead drift) -- approximated via title
      (d) job-hopper (title-chaser): avg tenure < 18mo
      (e) CV/speech/robotics-primary without NLP/IR exposure
      (f) services-only career (no prior product experience at all)
      (g) closed-source-only signal (weak proxy: no certs/external validation AND 5+ yrs)
    """
    skill_names = [(s.get("name") or "").lower() for s in skills]

    # (a) pure research signal: heavy research-y titles/descriptions, no production phrases
    desc_blob = " ".join((r.get("description") or "").lower() for r in career_history)
    titles_blob = " ".join((r.get("title") or "").lower() for r in career_history)
    has_production_phrase = any(p in desc_blob for p in PRODUCTION_DEPLOYMENT_PHRASES)
    is_research_titled = any(t in titles_blob for t in ["research scientist", "research engineer", "phd", "postdoc"])
    pure_research_signal = 1.0 if (is_research_titled and not has_production_phrase) else 0.0

    # (b) langchain-only signal
    langchain_months = sum(
        (s.get("duration_months") or 0) for s in skills
        if any(k in (s.get("name") or "").lower() for k in LANGCHAIN_KEYWORDS)
    )
    has_pre_llm_ml = any(
        any(k in (s.get("name") or "").lower() for k in PRE_LLM_ML_KEYWORDS)
        for s in skills
    )
    langchain_only_signal = 0.8 if (langchain_months > 0 and langchain_months < 12 and not has_pre_llm_ml) else 0.0

    # (c) architecture/tech-lead drift: current title suggests non-coding role
    current_title_blob = (career_history[0].get("title", "").lower() if career_history else "")
    architecture_drift_signal = 1.0 if any(
        t in current_title_blob for t in ["architect", "tech lead", "engineering manager", "head of", "vp ", "director"]
    ) else 0.0

    # (d) job hopper signal
    durations = [r.get("duration_months") or 0 for r in career_history]
    avg_tenure = (sum(durations) / len(durations)) if durations else 0.0
    job_hopper_signal = 1.0 if (avg_tenure < 18 and len(career_history) >= 3) else 0.0

    # (e) CV/speech/robotics-primary without NLP/IR exposure
    cv_count = sum(1 for n in skill_names if any(k in n for k in CV_SPEECH_ROBOTICS_KEYWORDS))
    nlp_count = sum(1 for n in skill_names if any(k in n for k in NLP_IR_KEYWORDS))
    cv_primary_no_nlp_signal = 1.0 if (cv_count >= 2 and nlp_count == 0) else 0.0

    # (f) services-only career signal
    all_services = True
    for r in career_history:
        company = r.get("company") or ""
        industry = (r.get("industry") or "").lower()
        if not (is_services_firm(company) or any(k in industry for k in PRODUCT_INDUSTRY_NEGATIVE)):
            all_services = False
            break
    services_only_signal = 1.0 if (all_services and len(career_history) > 0) else 0.0

    # (g) closed-source-only weak proxy: 5+ yrs experience, zero certifications, zero external-validation phrases
    has_external_validation = any(k in desc_blob for k in EXTERNAL_VALIDATION_KEYWORDS) or cert_count > 0
    total_months = sum(durations)
    closed_source_signal = 1.0 if (total_months >= 60 and not has_external_validation) else 0.0

    sub_signals = [
        pure_research_signal,
        langchain_only_signal,
        architecture_drift_signal,
        job_hopper_signal,
        cv_primary_no_nlp_signal,
        services_only_signal,
        closed_source_signal,
    ]
    return float(np.mean(sub_signals))


def experience_band_score(yoe: float) -> float:
    """Triangular score centered on JD's 5-9 year preferred range (soft, not a hard requirement)."""
    if yoe is None or (isinstance(yoe, float) and math.isnan(yoe)):
        return 0.5
    if 5 <= yoe <= 9:
        return 1.0
    if 3 <= yoe < 5:
        return (yoe - 3) / 2.0
    if 9 < yoe <= 13:
        return 1.0 - (yoe - 9) / 4.0
    return 0.0


# JD: "Pune/Noida-preferred but flexible... Candidates in Hyderabad, Pune, Mumbai, Delhi NCR welcome"
TARGET_CITIES = {"pune", "noida"}
TIER1_WELCOME_CITIES = {"hyderabad", "mumbai", "delhi", "gurgaon", "gurugram", "ncr", "new delhi"}
INDIA_OTHER_CITIES = {"bangalore", "bengaluru", "chennai", "kolkata", "ahmedabad", "pune city"}


def location_score(location: str, country: str, willing_to_relocate: bool) -> float:
    loc_lower = (location or "").lower()
    country_lower = (country or "").lower()

    if any(c in loc_lower for c in TARGET_CITIES):
        score = 1.0
    elif any(c in loc_lower for c in TIER1_WELCOME_CITIES):
        score = 0.85
    elif "india" in country_lower or any(c in loc_lower for c in INDIA_OTHER_CITIES):
        score = 0.6 if willing_to_relocate else 0.45
    else:
        # JD: outside India is case-by-case, no visa sponsorship
        score = 0.3 if willing_to_relocate else 0.1

    return min(1.0, score)


def notice_period_score(notice_period_days) -> float:
    """JD: 'love sub-30-day notice. We can buy out up to 30 days. 30+ day notice still in scope but bar is higher.'"""
    if notice_period_days is None or (isinstance(notice_period_days, float) and math.isnan(notice_period_days)):
        return 0.5
    if notice_period_days <= 30:
        return 1.0
    if notice_period_days <= 60:
        return 0.6
    if notice_period_days <= 90:
        return 0.4
    return 0.2


def availability_score(
    open_to_work: bool,
    last_active_date,
    recruiter_response_rate: float,
    profile_completeness: float,
    interview_completion_rate: float,
) -> float:
    """
    JD explicitly calls out: 'a perfect-on-paper candidate who hasn't logged in for 6 months
    and has a 5% recruiter response rate is, for hiring purposes, not actually available.
    Down-weight them appropriately.'
    """
    score = 0.0
    if open_to_work:
        score += 0.25

    if last_active_date is not None and not pd.isna(last_active_date):
        try:
            days_inactive = (date.today() - pd.Timestamp(last_active_date).date()).days
            if days_inactive <= 30:
                score += 0.30
            elif days_inactive <= 90:
                score += 0.20
            elif days_inactive <= 180:
                score += 0.10
            # else: 0 — stale profile, no credit
        except Exception:
            pass

    if recruiter_response_rate is not None and not (isinstance(recruiter_response_rate, float) and math.isnan(recruiter_response_rate)):
        score += 0.25 * max(0.0, min(1.0, recruiter_response_rate))

    if interview_completion_rate is not None and not (isinstance(interview_completion_rate, float) and math.isnan(interview_completion_rate)):
        score += 0.10 * max(0.0, min(1.0, interview_completion_rate))

    if profile_completeness is not None and not (isinstance(profile_completeness, float) and math.isnan(profile_completeness)):
        if profile_completeness > 80:
            score += 0.10

    return min(1.0, score)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Structured feature engineering for candidate ranking.")
    parser.add_argument("--parsed", required=True)
    parser.add_argument("--reranked", required=True)
    parser.add_argument("--jd", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t_start = time.time()

    with open(args.jd, encoding="utf-8") as f:
        _jd = json.load(f)  # noqa: F841 (reserved for future JD-driven weighting)

    log.info(f"Loading reranked candidates: {args.reranked}")
    reranked_df = pd.read_parquet(args.reranked, columns=["candidate_id"])
    candidate_ids = set(reranked_df["candidate_id"])
    log.info(f"Candidates to compute features for: {len(candidate_ids):,}")

    log.info(f"Loading parsed profiles: {args.parsed}")
    parsed_df = pd.read_parquet(args.parsed)
    parsed_df = parsed_df[parsed_df["candidate_id"].isin(candidate_ids)].reset_index(drop=True)
    log.info(f"Matched profiles: {len(parsed_df):,}")

    rows = []
    for _, r in parsed_df.iterrows():
        skills = safe_json_loads(r.get("skills_json"), [])
        career_history = safe_json_loads(r.get("career_history_json"), [])
        education = safe_json_loads(r.get("education_json"), [])
        assessment_lookup = safe_json_loads(r.get("skill_assessment_scores_json"), {})

        title_rel = title_relevance_score(r.get("current_title", ""))
        prod_serv = product_vs_services_score(
            career_history, r.get("current_company", ""), r.get("current_industry", "")
        )
        dom_skill = domain_skill_score(skills, assessment_lookup)
        neg_penalty = negative_domain_penalty(
            skills, career_history, assessment_lookup,
            r.get("current_company", ""), r.get("notice_period_days"),
            r.get("num_certifications", 0), education,
        )
        exp_band = experience_band_score(r.get("years_of_experience"))
        loc_score = location_score(r.get("location", ""), r.get("country", ""), r.get("willing_to_relocate", False))
        notice_score = notice_period_score(r.get("notice_period_days"))
        avail_score = availability_score(
            r.get("open_to_work_flag", False),
            r.get("last_active_date"),
            r.get("recruiter_response_rate"),
            r.get("profile_completeness_score"),
            r.get("interview_completion_rate"),
        )

        prod_serv_norm = (prod_serv + 1.0) / 2.0  # remap [-1,1] -> [0,1]

        rule_overlay = (
            0.25 * dom_skill
            + 0.20 * prod_serv_norm
            + 0.15 * title_rel
            + 0.10 * exp_band
            + 0.15 * (1.0 - neg_penalty)
            + 0.05 * loc_score
            + 0.05 * notice_score
            + 0.05 * avail_score
        )

        rows.append({
            "candidate_id": r["candidate_id"],
            "title_relevance_score": round(title_rel, 4),
            "product_vs_services_score": round(prod_serv, 4),
            "domain_skill_score": round(dom_skill, 4),
            "negative_domain_penalty": round(neg_penalty, 4),
            "experience_band_score": round(exp_band, 4),
            "location_score": round(loc_score, 4),
            "notice_period_score": round(notice_score, 4),
            "availability_score": round(avail_score, 4),
            "rule_overlay_score": round(float(np.clip(rule_overlay, 0.0, 1.0)), 4),
        })

    out_df = pd.DataFrame(rows)

    for col in out_df.columns:
        if col != "candidate_id":
            out_df[col] = out_df[col].fillna(0.0)

    log.info("Feature distributions:")
    for col in out_df.columns:
        if col == "candidate_id":
            continue
        s = out_df[col]
        log.info(f"  {col:30s} mean={s.mean():.3f} std={s.std():.3f} min={s.min():.3f} max={s.max():.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(str(out_path), index=False, engine="pyarrow")

    elapsed = time.time() - t_start
    log.info(f"Saved: {out_path}  ({len(out_df):,} rows, {elapsed:.1f}s)")


if __name__ == "__main__":
    main()

