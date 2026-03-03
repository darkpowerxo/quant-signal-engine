"""
Statistical validation with multiple hypothesis correction.

When scanning many pairs for cointegration, the probability of false
discoveries increases dramatically. This module provides rigorous
correction methods to control error rates.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class PairTestResult:
    """Result of testing a single pair."""

    pair_id: str
    raw_pvalue: float
    adjusted_pvalue: float | None = None
    rejected: bool = False
    test_statistic: float = 0.0
    beta: float = 0.0
    half_life: float = 0.0


@dataclass
class ValidationResult:
    """Aggregate validation result."""

    method: str
    alpha: float
    n_pairs_tested: int
    n_pairs_rejected: int
    false_discovery_rate_bound: float
    results: list[PairTestResult]

    def summary(self) -> str:
        """Human-readable summary of validation results."""
        lines = [
            f"Validation Summary ({self.method}, α={self.alpha})",
            f"{'=' * 50}",
            f"Pairs tested:    {self.n_pairs_tested}",
            f"Pairs rejected:  {self.n_pairs_rejected}",
            f"FDR bound:       {self.false_discovery_rate_bound:.4f}",
            "",
            "Significant pairs:",
        ]
        significant = [r for r in self.results if r.rejected]
        if significant:
            for r in sorted(significant, key=lambda x: x.raw_pvalue):
                lines.append(
                    f"  {r.pair_id}: p={r.raw_pvalue:.4f} "
                    f"(adj={r.adjusted_pvalue:.4f}), "
                    f"β={r.beta:.3f}, t½={r.half_life:.1f}"
                )
        else:
            lines.append("  (none)")
        return "\n".join(lines)


def bonferroni_correction(
    results: list[PairTestResult],
    alpha: float = 0.05,
) -> list[PairTestResult]:
    """
    Bonferroni correction for multiple hypothesis testing.

    Controls the family-wise error rate (FWER): the probability of making
    even one false discovery. Conservative but provides strong guarantees.

    Adjusted p-value: p_adj = min(p * m, 1.0) where m = number of tests.
    """
    m = len(results)
    corrected = []
    for r in results:
        adj_p = min(r.raw_pvalue * m, 1.0)
        corrected.append(PairTestResult(
            pair_id=r.pair_id,
            raw_pvalue=r.raw_pvalue,
            adjusted_pvalue=adj_p,
            rejected=adj_p < alpha,
            test_statistic=r.test_statistic,
            beta=r.beta,
            half_life=r.half_life,
        ))
    return corrected


def benjamini_hochberg_correction(
    results: list[PairTestResult],
    alpha: float = 0.05,
) -> list[PairTestResult]:
    """
    Benjamini-Hochberg (BH) procedure for controlling the False Discovery Rate.

    Less conservative than Bonferroni — controls the expected proportion of
    false discoveries among rejected hypotheses, rather than any false discovery.

    Algorithm:
    1. Sort p-values in ascending order.
    2. For each rank i (1-indexed), compute threshold: i/m * α.
    3. Find largest k such that p_{(k)} ≤ k/m * α.
    4. Reject all hypotheses with rank ≤ k.
    """
    m = len(results)
    if m == 0:
        return []

    # Sort by p-value
    sorted_results = sorted(enumerate(results), key=lambda x: x[1].raw_pvalue)

    # Compute adjusted p-values (step-up)
    adjusted_pvalues = [0.0] * m

    # Start from the largest p-value
    prev_adj = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, r = sorted_results[rank_idx]
        rank = rank_idx + 1  # 1-indexed
        raw_adj = r.raw_pvalue * m / rank
        adj_p = min(prev_adj, raw_adj)
        adj_p = min(adj_p, 1.0)
        adjusted_pvalues[orig_idx] = adj_p
        prev_adj = adj_p

    corrected = []
    for i, r in enumerate(results):
        corrected.append(PairTestResult(
            pair_id=r.pair_id,
            raw_pvalue=r.raw_pvalue,
            adjusted_pvalue=adjusted_pvalues[i],
            rejected=adjusted_pvalues[i] < alpha,
            test_statistic=r.test_statistic,
            beta=r.beta,
            half_life=r.half_life,
        ))
    return corrected


def validate_signals(
    pair_results: list[PairTestResult],
    method: str = "benjamini-hochberg",
    alpha: float = 0.05,
) -> ValidationResult:
    """
    Validate a set of pair test results with multiple hypothesis correction.

    Args:
        pair_results: List of raw test results from pair scanning.
        method: Correction method — "bonferroni" or "benjamini-hochberg".
        alpha: Significance level.

    Returns:
        ValidationResult with corrected p-values and rejection decisions.
    """
    if method == "bonferroni":
        corrected = bonferroni_correction(pair_results, alpha)
    elif method in ("benjamini-hochberg", "bh"):
        corrected = benjamini_hochberg_correction(pair_results, alpha)
    else:
        raise ValueError(f"Unknown correction method: {method}")

    n_rejected = sum(1 for r in corrected if r.rejected)

    # Compute FDR bound
    if n_rejected > 0:
        fdr_bound = alpha  # BH controls FDR at level α
    else:
        fdr_bound = 0.0

    return ValidationResult(
        method=method,
        alpha=alpha,
        n_pairs_tested=len(corrected),
        n_pairs_rejected=n_rejected,
        false_discovery_rate_bound=fdr_bound,
        results=corrected,
    )


def permutation_test(
    prices_a: np.ndarray,
    prices_b: np.ndarray,
    test_statistic_fn,
    n_permutations: int = 1000,
    seed: int | None = None,
) -> tuple[float, float]:
    """
    Permutation test for assessing the significance of a test statistic.

    Randomly shuffles one series and recomputes the statistic to build
    a null distribution. This is distribution-free and makes no
    parametric assumptions.

    Args:
        prices_a: First series.
        prices_b: Second series.
        test_statistic_fn: Function (a, b) -> float that computes the statistic.
        n_permutations: Number of permutations.
        seed: Random seed.

    Returns:
        (observed_stat, p_value): The observed statistic and its p-value
        under the permutation null.
    """
    rng = np.random.default_rng(seed)
    observed = test_statistic_fn(prices_a, prices_b)

    null_stats = np.zeros(n_permutations)
    for i in range(n_permutations):
        shuffled_b = rng.permutation(prices_b)
        null_stats[i] = test_statistic_fn(prices_a, shuffled_b)

    # Two-sided p-value
    p_value = np.mean(np.abs(null_stats) >= np.abs(observed))
    return float(observed), float(p_value)
