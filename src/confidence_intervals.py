"""
confidence_intervals.py
------------------------
Reproduces Section 5.1 of the report: 95% confidence intervals for the
mean medical cost, via two approaches:

  1. Asymptotic CI based on the CLT:  xbar +/- z_0.025 * s / sqrt(n)
  2. Non-parametric bootstrap CI (percentile and BCa), with B=10,000
     resamples.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class CIResult:
    point_estimate: float
    lower: float
    upper: float
    method: str


def asymptotic_ci_mean(x: np.ndarray, conf_level: float = 0.95) -> CIResult:
    """Asymptotic (CLT-based) confidence interval for the population mean:
        xbar +/- z_(alpha/2) * s / sqrt(n)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    xbar = x.mean()
    s = x.std(ddof=1)

    z = stats.norm.ppf(1 - (1 - conf_level) / 2)
    margin = z * s / np.sqrt(n)

    return CIResult(
        point_estimate=xbar, lower=xbar - margin, upper=xbar + margin,
        method=f"Asymptotic (CLT) {int(conf_level*100)}% CI",
    )


def bootstrap_ci_mean(
    x: np.ndarray, n_boot: int = 10_000, conf_level: float = 0.95,
    method: str = "bca", seed: int = 0,
) -> CIResult:
    """Non-parametric bootstrap confidence interval for the mean.

    Parameters
    ----------
    method : {"percentile", "bca"}
        "percentile" uses the simple percentile method.
        "bca" uses the bias-corrected and accelerated bootstrap (matches
        the report's methodology, Section 5.1.2).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        resample = rng.choice(x, size=n, replace=True)
        boot_means[i] = resample.mean()

    alpha = 1 - conf_level

    if method == "percentile":
        lower, upper = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    elif method == "bca":
        lower, upper = _bca_interval(x, boot_means, alpha)
    else:
        raise ValueError("method must be 'percentile' or 'bca'")

    return CIResult(
        point_estimate=x.mean(), lower=lower, upper=upper,
        method=f"Bootstrap {method.upper()} {int(conf_level*100)}% CI (B={n_boot:,})",
    )


def _bca_interval(x: np.ndarray, boot_stats: np.ndarray, alpha: float) -> tuple[float, float]:
    """Bias-corrected and accelerated (BCa) interval for the mean.

    Implements the standard BCa formula (Efron & Tibshirani, 1993):
      - bias-correction z0 from the proportion of bootstrap stats below the
        observed statistic.
      - acceleration 'a' from the jackknife skewness of the statistic.
    """
    theta_hat = x.mean()
    n = len(x)

    # Bias-correction factor z0
    prop_less = np.mean(boot_stats < theta_hat)
    prop_less = np.clip(prop_less, 1e-10, 1 - 1e-10)  # avoid inf
    z0 = stats.norm.ppf(prop_less)

    # Acceleration factor via jackknife
    jack_means = np.empty(n)
    for i in range(n):
        jack_sample = np.delete(x, i)
        jack_means[i] = jack_sample.mean()
    jack_mean_avg = jack_means.mean()

    num = np.sum((jack_mean_avg - jack_means) ** 3)
    den = 6.0 * (np.sum((jack_mean_avg - jack_means) ** 2) ** 1.5)
    a_hat = num / den if den != 0 else 0.0

    z_lo = stats.norm.ppf(alpha / 2)
    z_hi = stats.norm.ppf(1 - alpha / 2)

    def adjusted_percentile(z):
        num = z0 + z
        denom = 1 - a_hat * (z0 + z)
        p = stats.norm.cdf(z0 + num / denom)
        return 100 * p

    lower_pct = adjusted_percentile(z_lo)
    upper_pct = adjusted_percentile(z_hi)
    lower_pct, upper_pct = np.clip([lower_pct, upper_pct], 0, 100)

    lower, upper = np.percentile(boot_stats, [lower_pct, upper_pct])
    return lower, upper


def print_ci(result: CIResult) -> None:
    print(f"{result.method}: point estimate = {result.point_estimate:,.2f}, "
          f"CI = ({result.lower:,.2f}, {result.upper:,.2f})")


if __name__ == "__main__":
    from data_loader import load_data

    df = load_data()
    charges = df["charges"].to_numpy()

    asym = asymptotic_ci_mean(charges)
    print_ci(asym)

    boot = bootstrap_ci_mean(charges, n_boot=10_000, method="bca")
    print_ci(boot)
