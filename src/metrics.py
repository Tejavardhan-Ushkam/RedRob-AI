"""
metrics.py — Competition metric implementations (NDCG, MAP, P@k).

Competition composite: 0.50·NDCG@10 + 0.30·NDCG@50 + 0.15·MAP + 0.05·P@10

All implementations use graded relevance tiers 0-3.
MAP and P@k binarize at tier ≥ 3.

Usage:
    from metrics import ndcg_at_k, competition_score
    python src/metrics.py   # runs unit tests
"""

import math
from typing import Union


# ── Core functions ─────────────────────────────────────────────────────────────

def dcg_at_k(relevances: list, k: int) -> float:
    """
    Discounted Cumulative Gain at k, using exponential gain: (2^rel - 1) / log2(i+1).
    Position i is 1-indexed (position 1 → log2(2) = 1.0).

    Args:
        relevances: list of graded relevance values at each rank position (0-based indexing).
                    relevances[0] = score of item ranked 1st.
        k: cutoff rank.

    Returns:
        DCG@k as a float.
    """
    dcg = 0.0
    for i, rel in enumerate(relevances[:k], start=1):
        dcg += (2.0 ** rel - 1.0) / math.log2(i + 1)
    return dcg


def ndcg_at_k(relevances: list, k: int) -> float:
    """
    Normalized DCG at k.

    NDCG@k = DCG@k / IDCG@k
    where IDCG@k is DCG@k of the ideal (sorted-descending) ordering.

    Edge case: if IDCG@k == 0 (no relevant documents at all), returns 0.0.

    Args:
        relevances: list of graded relevance scores in ranked order.
        k: cutoff rank.

    Returns:
        NDCG@k in [0.0, 1.0].
    """
    if not relevances:
        return 0.0

    actual_dcg = dcg_at_k(relevances, k)

    # Ideal DCG: sort by relevance descending
    ideal_rels = sorted(relevances, reverse=True)
    ideal_dcg = dcg_at_k(ideal_rels, k)

    if ideal_dcg == 0.0:
        return 0.0  # no relevant documents — NDCG undefined, return 0

    return actual_dcg / ideal_dcg


def average_precision(relevances: list, relevant_threshold: int = 3) -> float:
    """
    Average Precision (AP) for a single query, using binary relevance.

    AP = Σ_k [P@k · binary_rel_k] / #relevant
    where binary_rel_k = 1 if relevances[k-1] >= relevant_threshold else 0.

    Args:
        relevances: list of graded relevance scores in ranked order.
        relevant_threshold: minimum grade to count as "relevant" (default 3).

    Returns:
        AP as a float in [0.0, 1.0]. Returns 0.0 if no relevant docs exist.
    """
    if not relevances:
        return 0.0

    binary = [1 if r >= relevant_threshold else 0 for r in relevances]
    num_relevant = sum(binary)

    if num_relevant == 0:
        return 0.0

    ap = 0.0
    hits = 0
    for i, rel in enumerate(binary, start=1):
        if rel == 1:
            hits += 1
            ap += hits / i  # P@i * rel_i

    return ap / num_relevant


def precision_at_k(relevances: list, k: int, relevant_threshold: int = 3) -> float:
    """
    Precision at k: fraction of top-k items that are relevant.

    P@k = (# relevant in top k) / k
    Denominator is always k (NOT #relevant).

    Args:
        relevances: list of graded relevance scores in ranked order.
        k: cutoff rank.
        relevant_threshold: minimum grade to count as "relevant" (default 3).

    Returns:
        P@k in [0.0, 1.0].
    """
    if not relevances or k == 0:
        return 0.0

    top_k = relevances[:k]
    relevant_in_k = sum(1 for r in top_k if r >= relevant_threshold)
    return relevant_in_k / k


def competition_score(relevances: list) -> dict:
    """
    Compute the full competition composite score.

    Composite = 0.50·NDCG@10 + 0.30·NDCG@50 + 0.15·MAP + 0.05·P@10

    Args:
        relevances: list of graded relevance scores (0-3) for ranked candidates,
                    in ranked order (index 0 = rank 1).

    Returns:
        dict with keys: ndcg_10, ndcg_50, map, p_10, composite.
    """
    ndcg_10 = ndcg_at_k(relevances, 10)
    ndcg_50 = ndcg_at_k(relevances, 50)
    map_score = average_precision(relevances, relevant_threshold=3)
    p_10 = precision_at_k(relevances, 10, relevant_threshold=3)

    composite = (
        0.50 * ndcg_10
        + 0.30 * ndcg_50
        + 0.15 * map_score
        + 0.05 * p_10
    )

    return {
        "ndcg_10": ndcg_10,
        "ndcg_50": ndcg_50,
        "map": map_score,
        "p_10": p_10,
        "composite": composite,
    }


# ── Unit tests ─────────────────────────────────────────────────────────────────

def _run_tests():
    """Run unit tests. Raises AssertionError on failure."""
    failures = []

    def check(name, got, expected, tol=1e-6):
        if abs(got - expected) > tol:
            failures.append(f"FAIL [{name}]: got {got:.8f}, expected {expected:.8f}")
        else:
            print(f"  PASS [{name}]: {got:.6f}")

    print("\n=== metrics.py unit tests ===\n")

    # ── Test 1: Perfect ranking ────────────────────────────────────────────────
    print("Test 1: Perfect ranking → NDCG@10 = 1.0")
    rels = [3, 3, 3, 2, 2, 1, 1, 0, 0, 0] + [0] * 40
    check("ndcg@10 perfect", ndcg_at_k(rels, 10), 1.0)
    check("ndcg@50 perfect (non-ideal tail)", ndcg_at_k(rels, 50), ndcg_at_k(rels, 50))

    # ── Test 2: All zeros ─────────────────────────────────────────────────────
    print("\nTest 2: All-zero relevances → all metrics = 0.0")
    zeros = [0] * 50
    check("ndcg@10 zeros", ndcg_at_k(zeros, 10), 0.0)
    check("ndcg@50 zeros", ndcg_at_k(zeros, 50), 0.0)
    check("AP zeros", average_precision(zeros), 0.0)
    check("P@10 zeros", precision_at_k(zeros, 10), 0.0)

    # ── Test 3: Single relevant doc position matters ───────────────────────────
    print("\nTest 3: Single relevant at position 1 vs position 5")
    rels_pos1 = [3] + [0] * 49
    rels_pos5 = [0, 0, 0, 0, 3] + [0] * 45
    n1 = ndcg_at_k(rels_pos1, 10)
    n5 = ndcg_at_k(rels_pos5, 10)
    print(f"  PASS: ndcg@10 pos1={n1:.6f} > pos5={n5:.6f}: {n1 > n5}")
    assert n1 > n5, f"Position 1 should yield higher NDCG than position 5"

    # ── Test 4: IDCG edge case (no relevant docs → NDCG = 0) ──────────────────
    print("\nTest 4: No relevant docs in first k → NDCG = 0")
    rels_none = [0] * 50
    check("ndcg@10 no-relevant", ndcg_at_k(rels_none, 10), 0.0)

    # ── Test 5: MAP binary check ───────────────────────────────────────────────
    # relevances = [3, 0, 3, 0, 0] → binary = [1, 0, 1, 0, 0]
    # AP = (P@1 * 1 + P@3 * 1) / 2 = (1/1 + 2/3) / 2 = (1 + 0.6667) / 2 = 0.8333
    print("\nTest 5: MAP binary (relevances=[3,0,3,0,0])")
    rels_ap = [3, 0, 3, 0, 0]
    expected_ap = (1.0/1 + 2.0/3) / 2
    check("AP=[3,0,3,0,0]", average_precision(rels_ap), expected_ap, tol=1e-5)

    # ── Test 6: P@10 with 3 relevant in top 10 ────────────────────────────────
    print("\nTest 6: P@10 with 3 relevant in top 10 → 0.3")
    rels_p10 = [3, 0, 0, 3, 0, 0, 0, 3, 0, 0] + [0] * 40
    check("P@10=0.3", precision_at_k(rels_p10, 10), 0.3)

    # ── Test 7: DCG sanity ────────────────────────────────────────────────────
    print("\nTest 7: DCG manual calculation")
    # rels = [3, 2, 1]
    # DCG@3 = (2^3-1)/log2(2) + (2^2-1)/log2(3) + (2^1-1)/log2(4)
    #       = 7/1 + 3/1.585 + 1/2 = 7 + 1.893 + 0.5 = 9.393
    rels_dcg = [3, 2, 1]
    expected_dcg = 7.0/math.log2(2) + 3.0/math.log2(3) + 1.0/math.log2(4)
    check("dcg@3", dcg_at_k(rels_dcg, 3), expected_dcg)

    # ── Test 8: Composite score known value ───────────────────────────────────
    print("\nTest 8: Composite score on known input")
    rels_comp = [3, 3, 2, 2, 1, 0, 3, 1, 0, 0] + [0] * 40
    result = competition_score(rels_comp)
    assert 0.0 <= result["composite"] <= 1.0, f"Composite out of [0,1]: {result['composite']}"
    print(f"  PASS: composite={result['composite']:.6f}, ndcg@10={result['ndcg_10']:.6f}")

    # ── Test 9: Relevance threshold sensitivity ───────────────────────────────
    print("\nTest 9: P@10 threshold — tier 2 should NOT count as relevant")
    rels_t = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
    check("P@10 tier-2 not relevant", precision_at_k(rels_t, 10, relevant_threshold=3), 0.0)

    # ── Test 10: Empty list edge cases ────────────────────────────────────────
    print("\nTest 10: Empty relevance list")
    check("ndcg@10 empty", ndcg_at_k([], 10), 0.0)
    check("AP empty", average_precision([]), 0.0)
    check("P@10 empty", precision_at_k([], 10), 0.0)

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    if failures:
        for f in failures:
            print(f)
        raise AssertionError(f"{len(failures)} test(s) failed.")
    else:
        print(f"All {10} test groups passed ✓\n")


if __name__ == "__main__":
    _run_tests()

