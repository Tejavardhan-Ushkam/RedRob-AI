"""
honeypot.py — Deterministic consistency checklist for honeypot detection.

Rewritten for the real Redrob schema (career_history, redrob_signals, etc).
Per submission_spec.docx Section 7: "~80 honeypot candidates with subtly
impossible profiles (e.g., 8 years of experience at a company founded 3 years
ago; 'expert' proficiency in 10 skills with 0 years used). These are forced to
relevance tier 0 in the ground truth. Submissions with honeypot rate >10% in
top-100 are disqualified."

Applies 8 deterministic, logged rules to ALL candidates (not just top-1000).
Conservative by design: when in doubt, do NOT flag.

Usage:
    python src/honeypot.py --parsed artifacts/parsed.parquet \
        --features artifacts/features.parquet --out artifacts/honeypot_flags.parquet
"""

import argparse
import json
import logging
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RULE_NAMES = [
    "TENURE_EXCEEDS_EXPERIENCE",
    "EXPERT_ZERO_DURATION",
    "PROFICIENCY_ASSESSMENT_MISMATCH",
    "IMPOSSIBLE_DATE_OVERLAP",
    "MULTIPLE_CURRENT_ROLES",
    "INVALID_FIELD_RANGES",
    "ACTIVE_BEFORE_SIGNUP",
    "EXPERT_SKILL_COUNT_VS_TENURE",
]

# IMPORTANT — calibration note (see README "Honeypot rule calibration"):
# ACTIVE_BEFORE_SIGNUP measured at 7.5% on a random 3,000-candidate sample of the
# REAL dataset, vs. an expected ~0.08% true honeypot rate (~80/100K per spec).
# This means last_active_date < signup_date is a common data-generation artifact
# in this synthetic dataset, NOT a reliable honeypot-specific signal on its own.
# It is still computed and logged for transparency, but EXCLUDED from the
# is_honeypot verdict by default (see VERDICT_RULES below) to avoid mass-flagging
# legitimate candidates. Re-include it only if you re-verify its precision on
# labeled honeypot examples once those become available.
LOW_PRECISION_RULES = {"ACTIVE_BEFORE_SIGNUP"}
VERDICT_RULES = [r for r in RULE_NAMES if r not in LOW_PRECISION_RULES]


def safe_json_loads(s, default=None):
    if not s:
        return default if default is not None else []
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return default if default is not None else []


def parse_date_safe(val):
    if val is None:
        return None
    if isinstance(val, (date, datetime)):
        return val if isinstance(val, date) and not isinstance(val, datetime) else val.date()
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


# ── Individual rule checks ─────────────────────────────────────────────────────

def rule_tenure_exceeds_experience(row) -> bool:
    """Rule 1: total_role_months > (years_of_experience * 12) + 24"""
    yoe = row.get("years_of_experience")
    total_months = row.get("total_role_months")
    if yoe is None or (isinstance(yoe, float) and np.isnan(yoe)):
        return False
    if total_months is None or (isinstance(total_months, float) and np.isnan(total_months)):
        return False
    return total_months > (yoe * 12) + 24


def rule_expert_zero_duration(skills: list) -> bool:
    """Rule 2: >=2 skills with expert/advanced proficiency but 0/null duration_months."""
    count = 0
    for s in skills:
        prof = (s.get("proficiency") or "").lower()
        dur = s.get("duration_months")
        if prof in ("advanced", "expert") and (dur is None or dur == 0):
            count += 1
    return count >= 2


def rule_proficiency_assessment_mismatch(skills: list, assessment_lookup: dict) -> bool:
    """
    Rule 3: >=2 skills with proficiency claim contradicted by the candidate's
    skill_assessment_scores (redrob_signals dict, looked up by skill name).
    """
    count = 0
    for s in skills:
        name = s.get("name", "")
        prof = (s.get("proficiency") or "").lower()
        score = assessment_lookup.get(name)
        if score is None:
            continue
        if prof == "expert" and score < 40:
            count += 1
        elif prof == "beginner" and score > 85:
            count += 1
    return count >= 2


def rule_impossible_date_overlap(career_history: list) -> bool:
    """Rule 4: >=2 pairs of full-time roles overlapping by >3 months."""
    intervals = []
    for role in career_history:
        start = parse_date_safe(role.get("start_date"))
        end = parse_date_safe(role.get("end_date")) or date.today()
        desc = (role.get("description") or "").lower()
        is_part_time = "part-time" in desc or "part time" in desc
        if start and not is_part_time:
            intervals.append((start, end))

    overlap_count = 0
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            s1, e1 = intervals[i]
            s2, e2 = intervals[j]
            overlap_start = max(s1, s2)
            overlap_end = min(e1, e2)
            if overlap_start < overlap_end:
                if (overlap_end - overlap_start).days > 90:
                    overlap_count += 1
    return overlap_count >= 2


def rule_multiple_current_roles(career_history: list) -> bool:
    """Rule 5: >=3 roles flagged is_current=True (impossible to hold 3+ simultaneous FT jobs)."""
    count = sum(1 for r in career_history if r.get("is_current") is True)
    return count >= 3


def rule_invalid_field_ranges(row) -> bool:
    """
    Rule 6: out-of-range values for fields that have a hard schema range.
    Per candidate_schema.json:
      recruiter_response_rate: [0,1], interview_completion_rate: [0,1],
      profile_completeness_score: [0,100], offer_acceptance_rate: [-1,1] (-1=sentinel),
      github_activity_score: [-1,100] (-1=sentinel), notice_period_days: [0,180]
    """
    checks = [
        ("recruiter_response_rate", 0, 1),
        ("interview_completion_rate", 0, 1),
        ("profile_completeness_score", 0, 100),
        ("notice_period_days", 0, 180),
    ]
    for field, lo, hi in checks:
        val = row.get(field)
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            if not (lo <= val <= hi):
                return True

    # offer_acceptance_rate: valid range is -1 (sentinel) or [0,1]
    oar = row.get("offer_acceptance_rate")
    if oar is not None and not (isinstance(oar, float) and np.isnan(oar)):
        if not (oar == -1 or 0 <= oar <= 1):
            return True

    # github_activity_score: valid range is -1 (sentinel) or [0,100]
    gas = row.get("github_activity_score")
    if gas is not None and not (isinstance(gas, float) and np.isnan(gas)):
        if not (gas == -1 or 0 <= gas <= 100):
            return True

    yoe = row.get("years_of_experience")
    if yoe is not None and not (isinstance(yoe, float) and np.isnan(yoe)):
        if yoe < 0 or yoe > 50:
            return True

    return False


def rule_active_before_signup(row) -> bool:
    """Rule 7: last_active_date < signup_date (impossible — can't be active before signing up)."""
    last_active = row.get("last_active_date")
    signup = row.get("signup_date")
    if last_active is None or signup is None:
        return False
    try:
        return pd.Timestamp(last_active) < pd.Timestamp(signup)
    except Exception:
        return False


def rule_expert_skill_count_vs_tenure(skills: list, total_role_months) -> bool:
    """
    Rule 8: candidate claims 'expert' proficiency in an implausibly large number
    of skills relative to total career tenure (spec example: 'expert proficiency
    in 10 skills with 0 years used' — generalized: too many experts for short tenure).
    """
    if total_role_months is None or (isinstance(total_role_months, float) and np.isnan(total_role_months)):
        return False
    expert_count = sum(1 for s in skills if (s.get("proficiency") or "").lower() == "expert")
    tenure_years = total_role_months / 12.0
    # Implausible: 8+ "expert" skills claimed with less than 2 years total career tenure
    if expert_count >= 8 and tenure_years < 2:
        return True
    # Or: company founded after candidate's claimed start there (not directly available —
    # approximate via: expert_count > 0 and tenure_years == 0)
    if expert_count >= 5 and tenure_years == 0:
        return True
    return False


# ── Main per-candidate evaluation ──────────────────────────────────────────────

def evaluate_candidate(row) -> dict:
    skills = safe_json_loads(row.get("skills_json"), [])
    career_history = safe_json_loads(row.get("career_history_json"), [])
    assessment_lookup = safe_json_loads(row.get("skill_assessment_scores_json"), {})

    results = {
        "TENURE_EXCEEDS_EXPERIENCE": rule_tenure_exceeds_experience(row),
        "EXPERT_ZERO_DURATION": rule_expert_zero_duration(skills),
        "PROFICIENCY_ASSESSMENT_MISMATCH": rule_proficiency_assessment_mismatch(skills, assessment_lookup),
        "IMPOSSIBLE_DATE_OVERLAP": rule_impossible_date_overlap(career_history),
        "MULTIPLE_CURRENT_ROLES": rule_multiple_current_roles(career_history),
        "INVALID_FIELD_RANGES": rule_invalid_field_ranges(row),
        "ACTIVE_BEFORE_SIGNUP": rule_active_before_signup(row),
        "EXPERT_SKILL_COUNT_VS_TENURE": rule_expert_skill_count_vs_tenure(skills, row.get("total_role_months")),
    }

    fired = [name for name, val in results.items() if val]
    verdict_fired = [name for name in fired if name in VERDICT_RULES]
    is_honeypot = len(verdict_fired) > 0
    confidence = len(verdict_fired) / len(VERDICT_RULES)

    return {
        "is_honeypot": is_honeypot,
        "honeypot_rules_fired": ",".join(fired),  # includes low-precision rules for audit visibility
        "honeypot_verdict_rules_fired": ",".join(verdict_fired),
        "honeypot_confidence": round(confidence, 4),
        **{f"rule_{name}": val for name, val in results.items()},
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Deterministic honeypot consistency checklist.")
    parser.add_argument("--parsed", required=True)
    parser.add_argument("--features", required=True, help="(not directly used, kept for pipeline symmetry)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    t_start = time.time()

    log.info(f"Loading parsed profiles: {args.parsed}")
    df = pd.read_parquet(args.parsed)
    n = len(df)
    log.info(f"Checking {n:,} candidates against {len(RULE_NAMES)} honeypot rules")

    rows = []
    for _, row in tqdm(df.iterrows(), total=n, desc="Honeypot checks"):
        result = evaluate_candidate(row)
        result["candidate_id"] = row["candidate_id"]
        rows.append(result)

    out_df = pd.DataFrame(rows)
    cols = ["candidate_id", "is_honeypot", "honeypot_rules_fired", "honeypot_verdict_rules_fired",
            "honeypot_confidence"] + [f"rule_{name}" for name in RULE_NAMES]
    out_df = out_df[cols]

    total_flagged = out_df["is_honeypot"].sum()
    log.info("Honeypot summary:")
    log.info(f"  Total candidates checked : {n:,}")
    log.info(f"  Total flagged as honeypot: {total_flagged:,} ({100*total_flagged/n:.3f}%)")
    log.info(f"  Expected ground-truth honeypots (per spec): ~80 (~0.08% of 100K)")
    log.info(f"  Verdict rules used: {VERDICT_RULES}")
    log.info(f"  Low-precision rules logged but excluded from verdict: {sorted(LOW_PRECISION_RULES)}")
    log.info("  Rule breakdown (all rules, including excluded ones):")
    for name in RULE_NAMES:
        count = out_df[f"rule_{name}"].sum()
        excluded_tag = "  [EXCLUDED FROM VERDICT]" if name in LOW_PRECISION_RULES else ""
        log.info(f"    {name:35s}: {count:,}{excluded_tag}")

    if args.verbose and total_flagged > 0:
        log.info("Flagged candidates (verbose):")
        flagged = out_df[out_df["is_honeypot"]]
        for _, r in flagged.iterrows():
            log.info(f"  {r['candidate_id']}: {r['honeypot_rules_fired']} (confidence={r['honeypot_confidence']:.2f})")
    elif total_flagged > 0:
        log.info("First 5 flagged candidate_ids (sanity check):")
        for cid in out_df[out_df["is_honeypot"]]["candidate_id"].head(5):
            log.info(f"  {cid}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(str(out_path), index=False, engine="pyarrow")

    elapsed = time.time() - t_start
    log.info(f"Saved: {out_path}  ({len(out_df):,} rows, {elapsed:.1f}s)")


if __name__ == "__main__":
    main()

