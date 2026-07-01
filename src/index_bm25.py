"""
index_bm25.py — Build a BM25S lexical index and score all candidates against the JD.

Why BM25S over rank-bm25 / Elasticsearch:
  - Pure Python + NumPy/SciPy — no JVM, no server, no network
  - Up to 500x faster than rank-bm25 on large corpora (numpy batching)
  - Native save/load — one-time offline build, instant reload
  - Snowball stemming via PyStemmer out-of-the-box

Usage:
    python src/index_bm25.py --parsed artifacts/parsed.parquet --jd data/jd.json --out artifacts/bm25_index/
"""

import argparse
import json
import logging
import sys
import time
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


# ── JD query builder ──────────────────────────────────────────────────────────

def build_jd_bm25_query(jd: dict) -> str:
    """Build the BM25 query string from jd.json fields."""
    parts = [
        jd.get("title", ""),
        " ".join(jd.get("required_skills", [])),
        " ".join(jd.get("preferred_skills", [])),
        " ".join(jd.get("positive_signals", [])),
    ]
    return " ".join(p for p in parts if p)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build BM25S index and score all candidates vs JD.")
    parser.add_argument("--parsed", required=True, help="artifacts/parsed.parquet")
    parser.add_argument("--jd", required=True, help="data/jd.json")
    parser.add_argument("--out", required=True, help="Output directory for index + scores")
    parser.add_argument("--stemmer", default="english", help="Snowball stemmer language")
    parser.add_argument("--stopwords", default="en", help="Stopword list")
    args = parser.parse_args()

    try:
        import bm25s
    except ImportError:
        log.error("bm25s not installed. Run: pip install bm25s PyStemmer")
        sys.exit(1)

    # ── Load parsed parquet ───────────────────────────────────────────────────
    log.info(f"Loading parsed profiles: {args.parsed}")
    df = pd.read_parquet(args.parsed, columns=["candidate_id", "profile_doc"])
    n = len(df)
    candidate_ids = df["candidate_id"].astype(str).tolist()
    corpus = df["profile_doc"].fillna("").tolist()
    log.info(f"Corpus: {n:,} documents")

    # ── Load JD ───────────────────────────────────────────────────────────────
    with open(args.jd, encoding="utf-8") as f:
        jd = json.load(f)
    jd_query = build_jd_bm25_query(jd)
    log.info(f"JD BM25 query: {jd_query[:200]}")

    # ── Tokenize corpus ───────────────────────────────────────────────────────
    log.info("Tokenizing corpus (Snowball stemmer, EN stopwords)...")
    t0 = time.time()

    stemmer = None
    try:
        import Stemmer as PyStemmerModule
        stemmer = PyStemmerModule.Stemmer(args.stemmer)
        log.info(f"Loaded PyStemmer ('{args.stemmer}')")
    except ImportError:
        log.warning("PyStemmer not installed — proceeding WITHOUT stemming. "
                     "Run: pip install PyStemmer  for better recall.")
    except Exception as e:
        log.warning(f"Stemmer init failed ({e}) — proceeding without stemming.")

    tokenized_corpus = bm25s.tokenize(
        corpus,
        stemmer=stemmer,            # bm25s accepts None for "no stemming"
        stopwords=args.stopwords,
        show_progress=True,
    )

    tok_time = time.time() - t0
    log.info(f"Tokenization done in {tok_time:.1f}s")

    # ── Build BM25S index ─────────────────────────────────────────────────────
    log.info("Building BM25S index...")
    t0 = time.time()
    retriever = bm25s.BM25()
    retriever.index(tokenized_corpus)
    idx_time = time.time() - t0
    log.info(f"Index built in {idx_time:.1f}s")

    # ── Tokenize JD query (same stemmer/stopwords as corpus, for consistent vocab) ─
    tokenized_query = bm25s.tokenize(
        [jd_query],
        stemmer=stemmer,
        stopwords=args.stopwords,
        show_progress=False,
    )

    # ── Score ALL candidates against JD ───────────────────────────────────────
    log.info(f"Scoring all {n:,} candidates against JD...")
    t0 = time.time()

    # Retrieve top-n (all candidates)
    results, scores_matrix = retriever.retrieve(
        tokenized_query,
        corpus=np.array(candidate_ids, dtype=object),
        k=n,
    )
    score_time = time.time() - t0
    log.info(f"Scoring done in {score_time:.1f}s")

    # results shape: (1, n), scores_matrix shape: (1, n)
    # The returned scores are for the sorted results — we need to align back to original order.
    # Build a mapping: candidate_id -> bm25 score
    retrieved_ids = results[0]          # array of candidate_ids in score-sorted order
    retrieved_scores = scores_matrix[0] # corresponding BM25 scores

    id_to_score = dict(zip(retrieved_ids, retrieved_scores.astype(np.float32)))

    # Align to original parsed.parquet order
    bm25_scores = np.array(
        [id_to_score.get(cid, 0.0) for cid in candidate_ids],
        dtype=np.float32,
    )

    # ── Sanity checks ─────────────────────────────────────────────────────────
    assert len(bm25_scores) == n, f"Score count mismatch: {len(bm25_scores)} vs {n}"
    assert len(candidate_ids) == n

    nonzero = (bm25_scores > 0).sum()
    log.info(f"BM25 score stats — nonzero: {nonzero:,}/{n:,}, "
             f"max: {bm25_scores.max():.4f}, mean: {bm25_scores.mean():.4f}")

    if nonzero == 0:
        log.warning("ALL BM25 scores are zero — check that profile docs contain query terms!")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scores_path = out_dir / "bm25_scores.npy"
    ids_path = out_dir / "candidate_ids.npy"

    np.save(str(scores_path), bm25_scores)
    np.save(str(ids_path), np.array(candidate_ids, dtype=object))

    # Save BM25S index (native format for possible future retrieval)
    index_save_path = str(out_dir / "bm25s_index")
    try:
        retriever.save(index_save_path)
        log.info(f"BM25S index saved: {index_save_path}")
    except Exception as e:
        log.warning(f"Could not save BM25S index (non-critical): {e}")

    log.info(f"Scores saved: {scores_path}  ({scores_path.stat().st_size / 1e3:.1f} KB)")
    log.info(f"IDs saved:    {ids_path}")
    log.info(f"Total BM25 step time: {tok_time + idx_time + score_time:.1f}s")


if __name__ == "__main__":
    main()

