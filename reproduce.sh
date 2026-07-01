#!/usr/bin/env bash
# reproduce.sh — One-command pipeline: precompute + rank
# Usage: bash reproduce.sh [--skip-to STEP_NUMBER]
# All steps except the last (rank.py) are offline precompute with no time limit.
# The final rank.py step is time-critical: must complete in ≤5 minutes.

set -euo pipefail
PYTHON="venv/Scripts/python.exe"
# ── Colour helpers ────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ── Paths ─────────────────────────────────────────────────────────────────────
CANDIDATES_FILE="data/candidates.jsonl"   # place the real 100K-line file here (or .jsonl.gz)
JD_FILE="data/jd.json"
ARTIFACTS="artifacts"
SRC="src"
OUTPUT_CSV="${1:-submission.csv}"           # pass your team ID as first arg, e.g. bash reproduce.sh team_acme.csv

# ── Argument parsing ──────────────────────────────────────────────────────────
SKIP_TO=0
shift || true  # consume the positional OUTPUT_CSV already captured above (if given)
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-to) SKIP_TO="$2"; shift 2 ;;
    *) shift ;;
  esac
done

# ── Prereq checks ─────────────────────────────────────────────────────────────
[[ -f "$JD_FILE" ]] || error "JD file not found: $JD_FILE"
[[ -f "$CANDIDATES_FILE" ]] || error "Candidates file not found: $CANDIDATES_FILE (expected data/candidates.jsonl)"
$PYTHON --version >/dev/null 2>&1 || error "Python not found on PATH"

PIPELINE_START=$(date +%s)
info "Pipeline started at $(date)"

# ── Utility: timed step ───────────────────────────────────────────────────────
run_step() {
  local STEP_NUM=$1; local STEP_NAME=$2; shift 2
  if [[ $STEP_NUM -lt $SKIP_TO ]]; then
    info "Skipping step $STEP_NUM ($STEP_NAME) — --skip-to $SKIP_TO"
    return
  fi
  echo ""
  info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  info "Step $STEP_NUM: $STEP_NAME"
  info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  local T0=$(date +%s)
  "$@"
  local T1=$(date +%s)
  local ELAPSED=$((T1 - T0))
  info "Step $STEP_NUM done in ${ELAPSED}s"
}

# ── Step 1: Parse ─────────────────────────────────────────────────────────────
run_step 1 "Parse candidates.jsonl → structured parquet" \
  $PYTHON $SRC/parse.py \
    --profiles "$CANDIDATES_FILE" \
    --jd "$JD_FILE" \
    --out "$ARTIFACTS/parsed.parquet"

# ── Step 2: Embed ─────────────────────────────────────────────────────────────
run_step 2 "Offline BGE embeddings (bge-small-en-v1.5)" \
  $PYTHON $SRC/embed.py \
    --parsed "$ARTIFACTS/parsed.parquet" \
    --jd "$JD_FILE" \
    --out "$ARTIFACTS/embeddings.npz" \
    --cache-dir "$ARTIFACTS/model_cache"

# ── Step 3: BM25S index ───────────────────────────────────────────────────────
run_step 3 "BM25S index + sparse scores" \
  $PYTHON $SRC/index_bm25.py \
    --parsed "$ARTIFACTS/parsed.parquet" \
    --jd "$JD_FILE" \
    --out "$ARTIFACTS/bm25_index"

# ── Step 4: Hybrid fusion ─────────────────────────────────────────────────────
run_step 4 "Convex-combination fusion (α=0.65 dense)" \
  $PYTHON $SRC/fuse.py \
    --embeddings "$ARTIFACTS/embeddings.npz" \
    --bm25 "$ARTIFACTS/bm25_index" \
    --jd "$JD_FILE" \
    --out "$ARTIFACTS/fused_scores.parquet" \
    --alpha 0.65 \
    --top-k 1000

# ── Step 5: Cross-encoder rerank ──────────────────────────────────────────────
run_step 5 "Cross-encoder reranking (MiniLM + optional bge-reranker)" \
  $PYTHON $SRC/rerank.py \
    --fused "$ARTIFACTS/fused_scores.parquet" \
    --parsed "$ARTIFACTS/parsed.parquet" \
    --jd "$JD_FILE" \
    --out "$ARTIFACTS/reranked.parquet" \
    --cache-dir "$ARTIFACTS/model_cache"

# ── Step 6: Feature engineering ───────────────────────────────────────────────
run_step 6 "Structured feature engineering" \
  $PYTHON $SRC/features.py \
    --parsed "$ARTIFACTS/parsed.parquet" \
    --reranked "$ARTIFACTS/reranked.parquet" \
    --jd "$JD_FILE" \
    --out "$ARTIFACTS/features.parquet"

# ── Step 7: Honeypot detection ────────────────────────────────────────────────
run_step 7 "Honeypot consistency checklist" \
  $PYTHON $SRC/honeypot.py \
    --parsed "$ARTIFACTS/parsed.parquet" \
    --features "$ARTIFACTS/features.parquet" \
    --out "$ARTIFACTS/honeypot_flags.parquet"

# ── Step 8: Reasoning strings ─────────────────────────────────────────────────
run_step 8 "Template-based reasoning generation (top-100)" \
  $PYTHON $SRC/reason.py \
    --features "$ARTIFACTS/features.parquet" \
    --honeypot "$ARTIFACTS/honeypot_flags.parquet" \
    --reranked "$ARTIFACTS/reranked.parquet" \
    --parsed "$ARTIFACTS/parsed.parquet" \
    --out "$ARTIFACTS/reasons.parquet"

# ── Step 9: FINAL RANK (≤5 min) ───────────────────────────────────────────────
echo ""
info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
warn "Step 9: FINAL RANKING (TIME-CRITICAL: must finish in ≤5 min)"
info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
RANK_START=$(date +%s)

$PYTHON $SRC/rank.py \
  --reranked "$ARTIFACTS/reranked.parquet" \
  --features "$ARTIFACTS/features.parquet" \
  --honeypot "$ARTIFACTS/honeypot_flags.parquet" \
  --reasons  "$ARTIFACTS/reasons.parquet" \
  --out      "$OUTPUT_CSV"

RANK_END=$(date +%s)
RANK_ELAPSED=$((RANK_END - RANK_START))
if [[ $RANK_ELAPSED -gt 240 ]]; then
  warn "Ranking step took ${RANK_ELAPSED}s — approaching 5-min budget!"
else
  info "Ranking step completed in ${RANK_ELAPSED}s ✓"
fi

# ── Step 10: Validate against the official validator ─────────────────────────
info "Running official validate_submission.py..."
$PYTHON validate_submission.py "$OUTPUT_CSV"

# ── Summary ───────────────────────────────────────────────────────────────────
PIPELINE_END=$(date +%s)
TOTAL=$((PIPELINE_END - PIPELINE_START))
echo ""
info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
info "Pipeline complete in ${TOTAL}s total"
info "Output: $OUTPUT_CSV"
info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

