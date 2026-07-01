"""
parse.py — Parse candidates.jsonl (Redrob Hackathon real schema) into structured parquet.

Real schema (nested):
  candidate_id, profile{...}, career_history[...], education[...], skills[...],
  certifications[...], languages[...], redrob_signals{...}

Produces one row per candidate with:
  - profile_doc: front-loaded text string for embedding/BM25
  - structured feature columns for downstream scoring and honeypot detection

Usage:
    python src/parse.py --profiles data/candidates.jsonl --jd data/jd.json --out artifacts/parsed.parquet
"""

import argparse
import json
import logging
import math
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Date parsing ───────────────────────────────────────────────────────────────

def parse_date(val: Any) -> Optional[date]:
    """Parse ISO date strings (YYYY-MM-DD). Returns None on failure."""
    if val is None:
        return None
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


# ── Text cleaning ──────────────────────────────────────────────────────────────

import re
_HTML_TAG = re.compile(r"<[^>]+>")
_MULTI_SPACE = re.compile(r"\s+")

def clean_text(text: Any) -> str:
    if not text:
        return ""
    t = _HTML_TAG.sub(" ", str(text))
    t = _MULTI_SPACE.sub(" ", t)
    return t.strip()


# ── Trust-weighted skill selection ────────────────────────────────────────────
# Real skill schema: {name, proficiency, endorsements, duration_months}
# Per-skill assessment scores live SEPARATELY in redrob_signals.skill_assessment_scores (dict)

def trust_score(skill: dict, assessment_lookup: dict) -> float:
    """
    trust = assessment_score(if present) * log1p(duration_months) + 0.3 * endorsements
    assessment_lookup: dict of skill_name -> 0-100 score (from redrob_signals)
    """
    duration = skill.get("duration_months") or 0
    endorsements = skill.get("endorsements") or 0
    name = skill.get("name", "")
    assessment = assessment_lookup.get(name)
    assessment_component = (assessment if assessment is not None else 50.0)  # neutral default
    return assessment_component * math.log1p(duration) + 0.3 * endorsements


def top_skills_for_doc(skills: list, assessment_lookup: dict, n: int = 15) -> str:
    if not skills:
        return ""
    scored = sorted(skills, key=lambda s: trust_score(s, assessment_lookup), reverse=True)
    return " ".join(clean_text(s.get("name", "")) for s in scored[:n] if s.get("name"))


def top_skill_names_csv(skills: list, assessment_lookup: dict, n: int = 10) -> str:
    if not skills:
        return ""
    scored = sorted(skills, key=lambda s: trust_score(s, assessment_lookup), reverse=True)
    return ",".join(clean_text(s.get("name", "")) for s in scored[:n] if s.get("name"))


# ── Career history helpers ─────────────────────────────────────────────────────

def compute_career_stats(career_history: list) -> dict:
    """
    Compute derived stats from career_history list.
    Real field name is 'career_history' (not 'work_history').
    """
    if not career_history:
        return {
            "total_role_months": 0.0,
            "avg_tenure_months": 0.0,
            "num_roles": 0,
            "earliest_start_year": None,
            "industry_codes": "",
        }

    durations = []
    start_years = []
    industries = set()

    for role in career_history:
        dur = role.get("duration_months")
        if dur is not None:
            try:
                durations.append(float(dur))
            except (ValueError, TypeError):
                pass

        start = parse_date(role.get("start_date"))
        if start:
            start_years.append(start.year)

        ind = role.get("industry", "")
        if ind:
            industries.add(clean_text(str(ind)).lower())

    total = sum(durations)
    avg = total / len(durations) if durations else 0.0
    earliest = min(start_years) if start_years else None

    return {
        "total_role_months": round(total, 1),
        "avg_tenure_months": round(avg, 1),
        "num_roles": len(career_history),
        "earliest_start_year": earliest,
        "industry_codes": ",".join(sorted(industries)),
    }


# ── Profile document builder ───────────────────────────────────────────────────

def build_profile_doc(candidate: dict, assessment_lookup: dict) -> str:
    """
    Build a single front-loaded text string from a candidate record.
    Front-load: headline | current_title @ company | summary | key_skills |
                career descriptions | education.
    Uses '|' as field separator.
    """
    parts = []
    profile = candidate.get("profile") or {}
    career = candidate.get("career_history") or []
    education = candidate.get("education") or []
    skills = candidate.get("skills") or []
    certs = candidate.get("certifications") or []

    # 1. Headline (highest signal — often summarizes specialization)
    headline = clean_text(profile.get("headline", ""))
    if headline:
        parts.append(headline)

    # 2. Current title + company + industry
    title = clean_text(profile.get("current_title", ""))
    company = clean_text(profile.get("current_company", ""))
    industry = clean_text(profile.get("current_industry", ""))
    title_str = " ".join(filter(None, [title, "at", company, industry]))
    if title_str.strip() != "at":
        parts.append(title_str)

    # 3. Summary (rich free text — candidate's own framing of their background)
    summary = clean_text(profile.get("summary", ""))
    if summary:
        parts.append(summary[:500])  # cap length

    # 4. Trust-weighted skills (top 15)
    skills_str = top_skills_for_doc(skills, assessment_lookup, n=15)
    if skills_str:
        parts.append("skills: " + skills_str)

    # 5. Career history descriptions (most recent first, max 3 roles)
    def _start_key(role):
        d = parse_date(role.get("start_date"))
        return d or date.min
    sorted_career = sorted(career, key=_start_key, reverse=True)
    for role in sorted_career[:3]:
        role_title = clean_text(role.get("title", ""))
        role_company = clean_text(role.get("company", ""))
        desc = clean_text(role.get("description", ""))
        prefix = f"{role_title} at {role_company}: " if role_title else ""
        if desc:
            parts.append((prefix + desc)[:350])

    # 6. Education
    for edu in education[:2]:
        degree = clean_text(edu.get("degree", ""))
        field = clean_text(edu.get("field_of_study", ""))
        institution = clean_text(edu.get("institution", ""))
        edu_str = " ".join(filter(None, [degree, field, "from", institution]))
        if edu_str.strip() != "from":
            parts.append(edu_str)

    # 7. Certifications
    if certs:
        cert_names = [clean_text(c.get("name", "")) for c in certs[:5] if c.get("name")]
        if cert_names:
            parts.append("certifications: " + " ".join(cert_names))

    return " | ".join(parts)


# ── Single candidate parser ────────────────────────────────────────────────────

def parse_candidate(candidate: dict) -> Optional[dict]:
    """Parse a single raw candidate dict (real Redrob schema) into a flat row dict."""
    cid = candidate.get("candidate_id")
    if not cid:
        return None

    profile = candidate.get("profile") or {}
    career = candidate.get("career_history") or []
    education = candidate.get("education") or []
    skills = candidate.get("skills") or []
    certs = candidate.get("certifications") or []
    languages = candidate.get("languages") or []
    signals = candidate.get("redrob_signals") or {}

    assessment_lookup = signals.get("skill_assessment_scores") or {}

    career_stats = compute_career_stats(career)

    last_active = parse_date(signals.get("last_active_date"))
    signup = parse_date(signals.get("signup_date"))

    yoe = _safe_float(profile.get("years_of_experience"))

    salary_range = signals.get("expected_salary_range_inr_lpa") or {}

    row = {
        # ── Identity ──
        "candidate_id": str(cid),
        "profile_doc": build_profile_doc(candidate, assessment_lookup),

        # ── Profile fields ──
        "anonymized_name": clean_text(profile.get("anonymized_name", "")),
        "headline": clean_text(profile.get("headline", "")),
        "current_title": clean_text(profile.get("current_title", "")),
        "current_company": clean_text(profile.get("current_company", "")),
        "current_company_size": clean_text(profile.get("current_company_size", "")),
        "current_industry": clean_text(profile.get("current_industry", "")),
        "years_of_experience": yoe,
        "location": clean_text(profile.get("location", "")),
        "country": clean_text(profile.get("country", "")),

        # ── Redrob signals (flattened) ──
        "profile_completeness_score": _safe_float(signals.get("profile_completeness_score")),
        "signup_date": signup,
        "last_active_date": last_active,
        "open_to_work_flag": bool(signals.get("open_to_work_flag", False)),
        "profile_views_received_30d": _safe_int(signals.get("profile_views_received_30d")),
        "applications_submitted_30d": _safe_int(signals.get("applications_submitted_30d")),
        "recruiter_response_rate": _safe_float(signals.get("recruiter_response_rate")),
        "avg_response_time_hours": _safe_float(signals.get("avg_response_time_hours")),
        "connection_count": _safe_int(signals.get("connection_count")),
        "endorsements_received": _safe_int(signals.get("endorsements_received")),
        "notice_period_days": _safe_int(signals.get("notice_period_days")),
        "expected_salary_min_lpa": _safe_float(salary_range.get("min")),
        "expected_salary_max_lpa": _safe_float(salary_range.get("max")),
        "preferred_work_mode": clean_text(signals.get("preferred_work_mode", "")),
        "willing_to_relocate": bool(signals.get("willing_to_relocate", False)),
        "github_activity_score": _safe_float(signals.get("github_activity_score")),
        "search_appearance_30d": _safe_int(signals.get("search_appearance_30d")),
        "saved_by_recruiters_30d": _safe_int(signals.get("saved_by_recruiters_30d")),
        "interview_completion_rate": _safe_float(signals.get("interview_completion_rate")),
        "offer_acceptance_rate": _safe_float(signals.get("offer_acceptance_rate")),
        "verified_email": bool(signals.get("verified_email", False)),
        "verified_phone": bool(signals.get("verified_phone", False)),
        "linkedin_connected": bool(signals.get("linkedin_connected", False)),

        # ── JSON blobs (for downstream parsing) ──
        "skills_json": json.dumps(skills),
        "career_history_json": json.dumps(career),
        "education_json": json.dumps(education),
        "certifications_json": json.dumps(certs),
        "languages_json": json.dumps(languages),
        "skill_assessment_scores_json": json.dumps(assessment_lookup),

        # ── Derived stats ──
        "num_certifications": len(certs),
        "top_skill_names": top_skill_names_csv(skills, assessment_lookup, n=10),
        **career_stats,
    }

    return row


def _safe_float(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        return float(val)
    except (ValueError, TypeError):
        return float("nan")


def _safe_int(val: Any) -> float:
    """Return float (so NaN is representable) rather than int."""
    if val is None:
        return float("nan")
    try:
        return float(int(val))
    except (ValueError, TypeError):
        return float("nan")


# ── JSONL loader (streaming, memory-conscious for 100K/487MB files) ───────────

def load_candidates_jsonl(path: str):
    """
    Generator that yields one candidate dict per line from a .jsonl file.
    Handles both plain .jsonl and gzip-compressed .jsonl.gz transparently.
    """
    p = Path(path)
    if p.suffix == ".gz":
        import gzip
        opener = lambda: gzip.open(p, "rt", encoding="utf-8")
    else:
        opener = lambda: open(p, "r", encoding="utf-8")

    with opener() as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                log.warning(f"Bad JSON on line {line_num}: {e}")
                continue


def count_lines(path: str) -> int:
    """Fast line count for progress bar sizing."""
    p = Path(path)
    if p.suffix == ".gz":
        import gzip
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    else:
        with open(p, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Parse candidates.jsonl into Parquet (real Redrob schema).")
    parser.add_argument("--profiles", required=True,
                        help="Path to candidates.jsonl (or candidates.jsonl.gz)")
    parser.add_argument("--jd", required=True, help="Path to jd.json (validated, not parsed here)")
    parser.add_argument("--out", required=True, help="Output Parquet path")
    args = parser.parse_args()

    if not Path(args.jd).exists():
        log.error(f"JD file not found: {args.jd}")
        sys.exit(1)

    profiles_path = Path(args.profiles)
    if not profiles_path.exists():
        log.error(f"Candidates file not found: {profiles_path}")
        sys.exit(1)

    log.info(f"Counting lines in {profiles_path} ...")
    total_lines = count_lines(str(profiles_path))
    log.info(f"Total lines: {total_lines:,}")

    rows = []
    parse_errors = 0
    seen_ids: dict = {}

    for raw in tqdm(load_candidates_jsonl(str(profiles_path)), total=total_lines, desc="Parsing candidates"):
        try:
            row = parse_candidate(raw)
            if row is None:
                parse_errors += 1
                continue
            cid = row["candidate_id"]
            if cid in seen_ids:
                continue  # deduplicate, keep first
            seen_ids[cid] = True
            rows.append(row)
        except Exception as e:
            parse_errors += 1
            log.warning(f"Parse error: {e}")

    deduplicated = total_lines - len(rows) - parse_errors
    log.info("Parse summary:")
    log.info(f"  Raw lines loaded   : {total_lines:,}")
    log.info(f"  Parse errors       : {parse_errors:,}")
    log.info(f"  Duplicates removed : {deduplicated:,}")
    log.info(f"  Clean rows written : {len(rows):,}")

    if not rows:
        log.error("No valid rows to write — exiting")
        sys.exit(1)

    df = pd.DataFrame(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(str(out_path), index=False, engine="pyarrow")
    log.info(f"Written: {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB, {len(df):,} rows, {len(df.columns)} cols)")

    assert "candidate_id" in df.columns
    assert "profile_doc" in df.columns
    assert df["candidate_id"].nunique() == len(df), "Duplicate candidate_ids in output!"

    bad_ids = df[~df["candidate_id"].str.match(r"^CAND_[0-9]{7}$")]
    if len(bad_ids) > 0:
        log.warning(f"{len(bad_ids)} candidate_ids don't match CAND_XXXXXXX pattern (first few: "
                    f"{bad_ids['candidate_id'].head(3).tolist()})")

    log.info("Sanity checks passed ✓")


if __name__ == "__main__":
    main()

