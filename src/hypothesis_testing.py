"""
hypothesis_testing.py
----------------------
Reproduces Section 5 of the report: testing whether smokers have a higher
mean medical cost than non-smokers (mu_s > mu_ns), via four methods:

  1. A two-sample Z-test on the sample means (large-sample CLT approximation).
  2. A Likelihood Ratio Test (LRT) comparing separate per-group Gamma fits
     against a single pooled Gamma fit.
  3. The exact Uniformly Most Powerful (UMP) test for beta_s < beta_ns under
     a common shape parameter alpha, based on U = Ts / (Ts + Tns) ~ Beta(a, b).
  4. The power function of the exact UMP test, in closed form via the
     F-distribution.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import gammaln

from estimation import mle_estimate, GammaParams


# ---------------------------------------------------------------------
# 1. Two-sample Z-test on the means
# ---------------------------------------------------------------------

@dataclass
class ZTestResult:
    z_stat: float
    p_value: float


def z_test_means(x_smoker: np.ndarray, x_nonsmoker: np.ndarray) -> ZTestResult:
    """One-sided two-sample Z-test for H0: mu_s <= mu_ns vs H1: mu_s > mu_ns,
    using the large-sample normal approximation to the difference in means
    (Welch-type standard error, no pooled-variance assumption).
    """
    xs, xn = np.asarray(x_smoker, float), np.asarray(x_nonsmoker, float)
    ns, nn = len(xs), len(xn)

    mean_diff = xs.mean() - xn.mean()
    se = np.sqrt(xs.var(ddof=1) / ns + xn.var(ddof=1) / nn)

    z_stat = mean_diff / se
    p_value = 1 - stats.norm.cdf(z_stat)
    return ZTestResult(z_stat=z_stat, p_value=p_value)


# ---------------------------------------------------------------------
# 2. Likelihood Ratio Test: separate group fits vs. one pooled fit
# ---------------------------------------------------------------------

def _gamma_loglik(x: np.ndarray, params: GammaParams) -> float:
    """Log-likelihood of a Gamma(alpha, beta) model for sample x."""
    a, b = params.alpha, params.beta
    n = len(x)
    return (
        n * a * np.log(b) - n * gammaln(a)
        + (a - 1) * np.log(x).sum() - b * x.sum()
    )


@dataclass
class LRTResult:
    lrt_stat: float
    df: int
    p_value: float


def likelihood_ratio_test(x_smoker: np.ndarray, x_nonsmoker: np.ndarray) -> LRTResult:
    """LRT comparing:
       - Full model: independent Gamma fits for smokers and non-smokers
         (4 free parameters: alpha_s, beta_s, alpha_ns, beta_ns)
       - Reduced (pooled) model: a single shared Gamma fit for the combined
         sample (2 free parameters: alpha, beta)

    LRT statistic = 2 * (loglik_full - loglik_reduced) ~ chi-square(df=2)
    under H0 (i.e. the pooled model is adequate).
    """
    xs, xn = np.asarray(x_smoker, float), np.asarray(x_nonsmoker, float)
    x_all = np.concatenate([xs, xn])

    fit_s = mle_estimate(xs)
    fit_n = mle_estimate(xn)
    fit_pooled = mle_estimate(x_all)

    loglik_full = _gamma_loglik(xs, fit_s) + _gamma_loglik(xn, fit_n)
    loglik_reduced = _gamma_loglik(x_all, fit_pooled)

    lrt_stat = 2 * (loglik_full - loglik_reduced)
    df = 2  # two extra free parameters in the full model
    p_value = 1 - stats.chi2.cdf(lrt_stat, df=df)

    return LRTResult(lrt_stat=lrt_stat, df=df, p_value=p_value)


# ---------------------------------------------------------------------
# 3. Exact UMP test for beta_s < beta_ns (common shape alpha)
# ---------------------------------------------------------------------

@dataclass
class UMPTestResult:
    n_s: int
    n_ns: int
    alpha_shape: float
    a: float
    b: float
    U_obs: float
    critical_value: float
    p_value: float
    reject_h0: bool


def ump_test(
    x_smoker: np.ndarray, x_nonsmoker: np.ndarray, alpha_shape: float, sig_level: float = 0.05
) -> UMPTestResult:
    """Exact UMP test of H0: beta_s >= beta_ns vs H1: beta_s < beta_ns
    (equivalently H0: mu_s <= mu_ns vs H1: mu_s > mu_ns), assuming a common
    shape parameter alpha across the two groups (Section 5.0.1).

    Under H0* (beta_s = beta_ns), U = Ts / (Ts + Tns) ~ Beta(a, b) with
        a = n_s * alpha,  b = n_ns * alpha
    Reject H0 if U > c_sig where P_H0(U > c_sig) = sig_level.
    """
    xs, xn = np.asarray(x_smoker, float), np.asarray(x_nonsmoker, float)
    n_s, n_ns = len(xs), len(xn)

    Ts, Tns = xs.sum(), xn.sum()
    T = Ts + Tns
    U_obs = Ts / T

    a = n_s * alpha_shape
    b = n_ns * alpha_shape

    critical_value = stats.beta.ppf(1 - sig_level, a, b)
    p_value = 1 - stats.beta.cdf(U_obs, a, b)
    reject_h0 = U_obs > critical_value

    return UMPTestResult(
        n_s=n_s, n_ns=n_ns, alpha_shape=alpha_shape, a=a, b=b,
        U_obs=U_obs, critical_value=critical_value,
        p_value=p_value, reject_h0=reject_h0,
    )


# ---------------------------------------------------------------------
# 4. Power function of the exact UMP test
# ---------------------------------------------------------------------

def ump_power_function(lam: np.ndarray, a: float, b: float, sig_level: float = 0.05) -> np.ndarray:
    """Closed-form power function of the exact UMP test, evaluated at
    lambda = beta_s / beta_ns (lambda < 1 corresponds to H1):

        pi(lambda) = 1 - F_{F_{2a,2b}}( (b/a) * (c_alpha / (1 - c_alpha)) * (1/lambda) )

    where F_{F_{2a,2b}} is the CDF of the F-distribution with (2a, 2b) df,
    and c_alpha is the critical value of the Beta(a, b) test at sig_level.
    """
    lam = np.asarray(lam, dtype=float)
    c_alpha = stats.beta.ppf(1 - sig_level, a, b)

    arg = (b / a) * (c_alpha / (1 - c_alpha)) * (1.0 / lam)
    power = 1 - stats.f.cdf(arg, dfn=2 * a, dfd=2 * b)
    return power


if __name__ == "__main__":
    from data_loader import load_data

    df = load_data()
    smoker_mask = df["smoker"].str.lower() == "yes"
    xs = df.loc[smoker_mask, "charges"].to_numpy()
    xn = df.loc[~smoker_mask, "charges"].to_numpy()

    print(f"n_smoker = {len(xs)}, n_nonsmoker = {len(xn)}")

    z_res = z_test_means(xs, xn)
    print(f"\nZ-test: Z = {z_res.z_stat:.2f}, p-value = {z_res.p_value:.3e}")

    lrt_res = likelihood_ratio_test(xs, xn)
    print(f"LRT: statistic = {lrt_res.lrt_stat:.2f} (df={lrt_res.df}), "
          f"p-value = {lrt_res.p_value:.3e}")

    pooled_fit = mle_estimate(df["charges"].to_numpy())
    ump_res = ump_test(xs, xn, alpha_shape=pooled_fit.alpha, sig_level=0.05)
    print(
        f"UMP test: U_obs = {ump_res.U_obs:.4f}, "
        f"c_0.05 = {ump_res.critical_value:.4f}, "
        f"reject H0 = {ump_res.reject_h0}, p-value = {ump_res.p_value:.3e}"
    )

    print("\nPower function pi(lambda):")
    for lam in (0.9, 0.7, 0.5, 0.3):
        pi = ump_power_function(np.array([lam]), ump_res.a, ump_res.b)[0]
        print(f"  lambda={lam:.1f}: pi(lambda) = {pi:.3e}")
