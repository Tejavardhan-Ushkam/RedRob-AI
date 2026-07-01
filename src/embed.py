"""
embed.py — Offline BGE-small-en-v1.5 embedding for all candidate profiles + JD.

IMPORTANT:
  - JD query uses instruction prefix: "Represent this sentence for searching relevant passages: "
  - Candidate docs do NOT use any prefix
  - All embeddings are L2-normalized before saving (dot product == cosine similarity)
  - This is an OFFLINE precompute step — no time budget

Usage:
    python src/embed.py --parsed artifacts/parsed.parquet --jd data/jd.json --out artifacts/embeddings.npz
"""

import argparse
import json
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

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
CHUNK_SIZE = 10_000  # process candidates in chunks to bound peak RAM


# ── JD query builder ──────────────────────────────────────────────────────────

def build_jd_query(jd: dict) -> str:
    """Build the query string from jd.json, with BGE instruction prefix."""
    title = jd.get("title", "Senior AI Engineer")
    req = ", ".join(jd.get("required_skills", []))
    pref = ", ".join(jd.get("preferred_skills", []))
    min_exp = jd.get("min_experience_years", 5)
    max_exp = jd.get("max_experience_years", 9)
    location = jd.get("location", "")
    pos_signals = ", ".join(jd.get("positive_signals", []))

    body = (
        f"{title} seeking: {req}. "
        f"Preferred: {pref}. "
        f"{min_exp}-{max_exp} years experience. "
        f"Product company. "
        f"Location: {location}. "
        f"Signals: {pos_signals}."
    )
    return BGE_QUERY_PREFIX + body


# ── Embedding logic ───────────────────────────────────────────────────────────

def load_model(model_name: str, cache_dir: str):
    """Load SentenceTransformer. Fail fast with helpful message if not cached."""
    try:
        from sentence_transformers import SentenceTransformer
        log.info(f"Loading model: {model_name}  (cache: {cache_dir})")
        model = SentenceTransformer(model_name, cache_folder=cache_dir)
        return model
    except Exception as e:
        log.error(
            f"Failed to load model '{model_name}': {e}\n"
            f"Pre-download with:\n"
            f"  python -c \"from sentence_transformers import SentenceTransformer; "
            f"SentenceTransformer('{model_name}', cache_folder='{cache_dir}')\""
        )
        sys.exit(1)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D matrix. Safe for zero-vectors."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid div-by-zero
    return matrix / norms


def embed_candidates(
    model,
    docs: list,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Embed candidate profile docs in chunks of CHUNK_SIZE.
    Returns float32 L2-normalized matrix of shape (N, 384).
    """
    n = len(docs)
    log.info(f"Embedding {n:,} candidate docs in chunks of {CHUNK_SIZE:,}...")
    all_embeddings = []

    for start in range(0, n, CHUNK_SIZE):
        chunk = docs[start : start + CHUNK_SIZE]
        t0 = time.time()
        emb = model.encode(
            chunk,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,   # SentenceTransformers handles L2 norm
            convert_to_numpy=True,
        ).astype(np.float32)
        elapsed = time.time() - t0
        log.info(
            f"  Chunk {start//CHUNK_SIZE + 1}: rows {start}-{start+len(chunk)-1} "
            f"({elapsed:.1f}s, shape={emb.shape})"
        )
        all_embeddings.append(emb)

    result = np.vstack(all_embeddings)
    assert result.shape == (n, EMBEDDING_DIM), f"Unexpected shape: {result.shape}"
    return result


def embed_jd(model, jd_query: str) -> np.ndarray:
    """
    Embed the JD query string with the BGE instruction prefix.
    Returns L2-normalized float32 vector of shape (384,).
    """
    log.info("Embedding JD query...")
    # Encode as a single-item list, then squeeze
    emb = model.encode(
        [jd_query],
        batch_size=1,
        show_progress_bar=False,
        normalize_embeddings=False,   # we normalize manually to be explicit
        convert_to_numpy=True,
    ).astype(np.float32)[0]

    # Explicit L2 norm
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    log.info(f"JD embedding shape: {emb.shape}, norm: {np.linalg.norm(emb):.6f}")
    return emb


# ── Verification ──────────────────────────────────────────────────────────────

def verify_embeddings(npz_path: str, expected_n: int):
    """Reload saved embeddings and verify shape and unit norms."""
    log.info(f"Verifying saved embeddings: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    cand_emb = data["candidate_embeddings"]
    jd_emb = data["jd_embedding"]
    cand_ids = data["candidate_ids"]

    assert cand_emb.shape == (expected_n, EMBEDDING_DIM), \
        f"Shape mismatch: {cand_emb.shape} vs expected ({expected_n}, {EMBEDDING_DIM})"
    assert len(cand_ids) == expected_n, \
        f"ID count mismatch: {len(cand_ids)} vs {expected_n}"
    assert jd_emb.shape == (EMBEDDING_DIM,), \
        f"JD embedding shape: {jd_emb.shape}"

    # Check unit norms
    norms = np.linalg.norm(cand_emb, axis=1)
    mean_norm = norms.mean()
    assert abs(mean_norm - 1.0) < 0.01, f"Mean norm off from 1.0: {mean_norm:.6f}"

    jd_norm = np.linalg.norm(jd_emb)
    assert abs(jd_norm - 1.0) < 0.001, f"JD norm off: {jd_norm:.6f}"

    log.info(f"Verification passed ✓  (N={expected_n}, mean_norm={mean_norm:.6f})")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Offline BGE embedding for candidate profiles and JD.")
    parser.add_argument("--parsed", required=True, help="artifacts/parsed.parquet")
    parser.add_argument("--jd", required=True, help="data/jd.json")
    parser.add_argument("--out", required=True, help="artifacts/embeddings.npz")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cache-dir", default="artifacts/model_cache")
    args = parser.parse_args()

    out_path = Path(args.out)

    # ── Load parsed parquet ───────────────────────────────────────────────────
    log.info(f"Loading parsed profiles: {args.parsed}")
    df = pd.read_parquet(args.parsed, columns=["candidate_id", "profile_doc"])
    n = len(df)
    log.info(f"Profiles: {n:,}")

    # ── Checkpoint: skip if already computed ─────────────────────────────────
    if out_path.exists():
        try:
            existing = np.load(str(out_path), allow_pickle=True)
            if len(existing["candidate_ids"]) == n:
                log.info(f"Embeddings already exist with correct row count ({n:,}). Skipping.")
                return
            else:
                log.info(f"Existing embeddings have {len(existing['candidate_ids']):,} rows vs {n:,} expected — recomputing.")
        except Exception:
            log.info("Existing file unreadable — recomputing.")

    # ── Load JD ───────────────────────────────────────────────────────────────
    with open(args.jd, encoding="utf-8") as f:
        jd = json.load(f)
    jd_query = build_jd_query(jd)
    log.info(f"JD query ({len(jd_query)} chars): {jd_query[:120]}...")

    # ── Load model ────────────────────────────────────────────────────────────
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, args.cache_dir)

    # ── Embed ─────────────────────────────────────────────────────────────────
    t_start = time.time()

    docs = df["profile_doc"].fillna("").tolist()
    candidate_ids = df["candidate_id"].astype(str).tolist()

    cand_embeddings = embed_candidates(model, docs, batch_size=args.batch_size)
    jd_embedding = embed_jd(model, jd_query)

    total_time = time.time() - t_start
    log.info(f"Total embedding time: {total_time:.1f}s")
    log.info(f"Throughput: {n / total_time:.0f} profiles/sec")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        candidate_ids=np.array(candidate_ids, dtype=object),
        candidate_embeddings=cand_embeddings,
        jd_embedding=jd_embedding,
        model_name=np.array(args.model, dtype=object),
    )

    size_mb = out_path.stat().st_size / 1e6
    log.info(f"Saved: {out_path}  ({size_mb:.1f} MB)")
    log.info(f"  candidate_embeddings: {cand_embeddings.shape}  dtype={cand_embeddings.dtype}")
    log.info(f"  jd_embedding: {jd_embedding.shape}")
    log.info(f"  model: {args.model}")

    # ── Verify ────────────────────────────────────────────────────────────────
    verify_embeddings(str(out_path), n)


if __name__ == "__main__":
    main()

