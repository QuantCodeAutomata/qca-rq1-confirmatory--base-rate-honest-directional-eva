"""Statistical testing utilities for LoRA vs. baseline forecast comparisons.

Includes McNemar's test for directional accuracy, moving-block bootstrap
confidence intervals, the Diebold-Mariano test with optional
Harvey-Leybourne-Newbold small-sample correction, and Benjamini-Hochberg
FDR correction for multiple comparisons.
"""

import warnings

import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar as _sm_mcnemar
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _newey_west_variance(d: np.ndarray, n_lags: int) -> float:
    """Newey-West HAC variance estimate for the mean of d.

    Computes the long-run variance S² used in the DM test:
        S² = γ_0 + 2 · Σ_{j=1}^{L} w_j · γ_j
    where w_j = 1 - j/(L+1) (Bartlett kernel) and γ_j is the j-th sample
    autocovariance of d (not d̄-centred for efficiency; centring is applied).

    The asymptotic variance of d̄ is S²/T, so:
        Var(d̄) = S² / T  →  se(d̄) = sqrt(S² / T)

    Args:
        d: Loss-difference series of length T.
        n_lags: Number of Bartlett lags L.

    Returns:
        S² (long-run variance scalar).
    """
    T = len(d)
    d_c = d - d.mean()
    gamma_0 = float(np.dot(d_c, d_c) / T)
    s2 = gamma_0
    for j in range(1, n_lags + 1):
        weight = 1.0 - j / (n_lags + 1)
        gamma_j = float(np.dot(d_c[j:], d_c[:-j]) / T)
        s2 += 2.0 * weight * gamma_j
    return max(s2, 1e-30)  # guard against numerical negatives


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def mcnemar_test(
    y_true: np.ndarray,
    y_pred1: np.ndarray,
    y_pred2: np.ndarray,
    exact: bool = True,
) -> dict:
    """McNemar test comparing two binary classifiers on the same samples.

    Typical usage: ``y_pred1`` = LoRA model predictions,
    ``y_pred2`` = always-up predictions (array of ones).

    The exact binomial test is used when ``b + c < 25`` (sparse off-diagonal)
    or when ``exact=True`` is explicitly requested; otherwise the continuity-
    corrected chi-square approximation is used.

    Args:
        y_true: Binary ground-truth labels, shape (N,).
        y_pred1: Binary predictions from classifier 1 (LoRA model).
        y_pred2: Binary predictions from classifier 2 (always-up baseline).
        exact: If True, force exact binomial regardless of sample size.
            When False and b+c >= 25, the chi-square approximation is used.

    Returns:
        Dict with keys:
            - ``'statistic'``: test statistic (min(b,c) for exact, χ² for approx)
            - ``'p_value'``: two-sided p-value
            - ``'b'``: cases where pred1 correct but pred2 wrong
            - ``'c'``: cases where pred2 correct but pred1 wrong
            - ``'exact'``: bool — whether the exact test was used
    """
    y_true = np.asarray(y_true)
    y_pred1 = np.asarray(y_pred1)
    y_pred2 = np.asarray(y_pred2)

    correct1 = y_pred1 == y_true
    correct2 = y_pred2 == y_true

    # b: pred1 correct, pred2 wrong; c: pred2 correct, pred1 wrong
    b = int(np.sum(correct1 & ~correct2))
    c = int(np.sum(~correct1 & correct2))
    a = int(np.sum(correct1 & correct2))
    d = int(np.sum(~correct1 & ~correct2))

    table = np.array([[a, b], [c, d]])

    # Choose test variant: exact for small off-diagonal or when requested
    use_exact = exact or ((b + c) < 25)
    result = _sm_mcnemar(table, exact=use_exact, correction=(not use_exact))

    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "b": b,
        "c": c,
        "exact": use_exact,
    }


def block_bootstrap_ci(
    diff_series: np.ndarray,
    statistic_fn: callable,
    n_boot: int = 1000,
    block_size: int | None = None,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Moving-block bootstrap confidence interval for a scalar statistic.

    Draws ``n_boot`` bootstrap replicates of ``statistic_fn(diff_series)``
    using the moving-block (non-overlapping-block) bootstrap, then returns
    the percentile CI.

    Args:
        diff_series: 1-D array of per-observation differences (e.g., excess
            accuracy differences or loss differences).
        statistic_fn: Callable that accepts a 1-D np.ndarray and returns a
            scalar (e.g., ``np.mean``).
        n_boot: Number of bootstrap replicates (default 1000).
        block_size: Length of each block.  Defaults to
            ``max(1, int(len(diff_series) ** (1/3)))``.
        ci: Nominal coverage level in (0, 1) (default 0.95).
        seed: Random seed for reproducibility (default 42).

    Returns:
        Dict with keys:
            - ``'lower'``: lower percentile bound
            - ``'upper'``: upper percentile bound
            - ``'point_estimate'``: statistic_fn applied to the original series
            - ``'block_size'``: block size used
    """
    diff_series = np.asarray(diff_series, dtype=float)
    T = len(diff_series)

    if block_size is None:
        block_size = max(1, int(T ** (1.0 / 3.0)))

    rng = np.random.default_rng(seed)

    # Build all valid overlapping block start indices
    n_blocks_needed = int(np.ceil(T / block_size))
    starts = np.arange(T - block_size + 1)

    boot_stats = np.empty(n_boot)
    for i in range(n_boot):
        chosen_starts = rng.choice(starts, size=n_blocks_needed, replace=True)
        boot_sample = np.concatenate(
            [diff_series[s : s + block_size] for s in chosen_starts]
        )[:T]
        boot_stats[i] = statistic_fn(boot_sample)

    alpha = 1.0 - ci
    lower = float(np.percentile(boot_stats, 100.0 * alpha / 2.0))
    upper = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))
    point_estimate = float(statistic_fn(diff_series))

    return {
        "lower": lower,
        "upper": upper,
        "point_estimate": point_estimate,
        "block_size": block_size,
    }


def diebold_mariano_test(
    loss1: np.ndarray,
    loss2: np.ndarray,
    h: int = 1,
    crit: str = "MSE",
    use_hln: bool = True,
) -> dict:
    """Diebold-Mariano test for equal predictive accuracy.

    Tests H₀: E[loss1] = E[loss2] against H₁: E[loss1] ≠ E[loss2].
    A positive DM statistic indicates loss1 > loss2 (model 2 preferred).

    HAC variance of d = loss1 − loss2 is estimated via Newey-West with
    Bartlett kernel and ``L = min(h − 1, int(1.5 · T^(1/3)))`` lags.

    When ``use_hln=True`` the Harvey-Leybourne-Newbold (1997) small-sample
    correction is applied and the test statistic is compared to t(T − 1);
    otherwise the uncorrected statistic is compared to N(0, 1).

    Args:
        loss1: Per-window loss series for model 1, shape (T,).
        loss2: Per-window loss series for model 2, shape (T,).
        h: Forecast horizon used for HAC lag selection (default 1).
        crit: Label describing the loss criterion (informational, default 'MSE').
        use_hln: Apply Harvey-Leybourne-Newbold correction (default True).

    Returns:
        Dict with keys:
            - ``'dm_stat'``: DM (or HLN-corrected) test statistic
            - ``'p_value'``: two-sided p-value
            - ``'mean_diff'``: sample mean of d = loss1 − loss2
            - ``'hln_correction'``: bool — whether HLN correction was applied
            - ``'n_lags'``: number of Newey-West lags used
    """
    loss1 = np.asarray(loss1, dtype=float)
    loss2 = np.asarray(loss2, dtype=float)
    d = loss1 - loss2
    T = len(d)

    if T < 2:
        raise ValueError("At least 2 observations required for the DM test.")

    # Newey-West lag selection
    n_lags = min(h - 1, int(1.5 * T ** (1.0 / 3.0)))
    n_lags = max(n_lags, 0)

    s2 = _newey_west_variance(d, n_lags)
    se_d_bar = np.sqrt(s2 / T)

    if se_d_bar == 0.0:
        warnings.warn(
            "HAC standard error is zero; DM statistic is undefined. Returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        return {
            "dm_stat": float("nan"),
            "p_value": float("nan"),
            "mean_diff": float(d.mean()),
            "hln_correction": use_hln,
            "n_lags": n_lags,
        }

    dm_stat = float(d.mean() / se_d_bar)

    if use_hln:
        # Harvey-Leybourne-Newbold (1997) finite-sample correction
        hln_factor = np.sqrt(float(T + 1 - 2 * h + h * (h - 1) / T) / T)
        dm_stat_final = dm_stat * hln_factor
        p_value = float(2.0 * stats.t.sf(abs(dm_stat_final), df=T - 1))
    else:
        dm_stat_final = dm_stat
        p_value = float(2.0 * stats.norm.sf(abs(dm_stat_final)))

    return {
        "dm_stat": dm_stat_final,
        "p_value": p_value,
        "mean_diff": float(d.mean()),
        "hln_correction": use_hln,
        "n_lags": n_lags,
    }


def fdr_correction(
    p_values: np.ndarray,
    alpha: float = 0.05,
) -> dict:
    """Benjamini-Hochberg false discovery rate correction.

    Uses :func:`statsmodels.stats.multitest.multipletests` with
    ``method='fdr_bh'``.

    Args:
        p_values: Array of raw p-values from individual hypothesis tests.
        alpha: FDR level (default 0.05).

    Returns:
        Dict with keys:
            - ``'rejected'``: boolean array — True where H₀ is rejected after correction
            - ``'corrected_p'``: BH-adjusted p-values
            - ``'alpha'``: the FDR level used
    """
    p_values = np.asarray(p_values, dtype=float)
    rejected, corrected_p, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
    return {
        "rejected": rejected,
        "corrected_p": corrected_p,
        "alpha": alpha,
    }
