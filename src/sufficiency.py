"""
sufficiency.py
---------------
Supports Section 4 of the report (Sufficiency and Cramer-Rao Lower Bound).

This module:
  1. Computes the sufficient statistics T = (T1, T2) = (sum(x_i), sum(ln x_i))
     used in the Neyman-Fisher factorization (Section 4.2).
  2. Computes the Fisher Information Matrix I(alpha, beta) and its inverse,
     giving the Cramer-Rao Lower Bounds for Var(alpha_hat) and Var(beta_hat)
     (Section 4.5).
  3. Runs a Monte-Carlo check that the empirical variance of the MLE over
     repeated samples approaches the CRLB as n grows (Section 4.6,
     asymptotic efficiency).

Note: the polygamma function psi'(alpha) (trigamma) is available as
scipy.special.polygamma(1, alpha).
"""

import numpy as np
from scipy.special import polygamma

from estimation import mle_estimate


def sufficient_statistics(x: np.ndarray) -> tuple[float, float]:
    """Return T1 = sum(x_i), T2 = sum(ln x_i), the minimal sufficient
    statistic for the Gamma(alpha, beta) family (Section 4.2 / 4.3).
    """
    x = np.asarray(x, dtype=float)
    T1 = x.sum()
    T2 = np.log(x).sum()
    return T1, T2


def fisher_information_matrix(alpha: float, beta: float, n: int) -> np.ndarray:
    """Fisher Information Matrix I(alpha, beta) for a sample of size n from
    Gamma(alpha, beta), as derived in Section 4.5:

        I(alpha, beta) = n * [[psi'(alpha),   -1/beta       ],
                               [-1/beta,        alpha/beta^2 ]]
    """
    psi1 = polygamma(1, alpha)  # trigamma function
    I = n * np.array([
        [psi1,        -1.0 / beta],
        [-1.0 / beta,  alpha / beta ** 2],
    ])
    return I


def cramer_rao_bounds(alpha: float, beta: float, n: int) -> dict:
    """Return the Cramer-Rao lower bounds for Var(alpha_hat) and
    Var(beta_hat), via inversion of the Fisher Information Matrix
    (closed form given in Section 4.5).
    """
    psi1 = polygamma(1, alpha)
    denom = n * (alpha * psi1 - 1)

    var_alpha_bound = alpha / denom
    var_beta_bound = (beta ** 2 * psi1) / denom

    return {"var_alpha_bound": var_alpha_bound, "var_beta_bound": var_beta_bound}


def monte_carlo_efficiency_check(
    alpha: float, beta: float, n: int, n_sims: int = 2000, seed: int = 0
) -> dict:
    """Simulate n_sims samples of size n from Gamma(alpha, beta), compute the
    MLE for each, and compare the empirical variance of the estimates to the
    Cramer-Rao Lower Bound. Demonstrates the asymptotic efficiency claim of
    Section 4.6: as n grows, Var(alpha_hat_MLE) -> CRLB(alpha).
    """
    rng = np.random.default_rng(seed)
    alpha_hats = np.empty(n_sims)
    beta_hats = np.empty(n_sims)

    for i in range(n_sims):
        sample = rng.gamma(shape=alpha, scale=1.0 / beta, size=n)
        est = mle_estimate(sample, alpha_init=alpha)
        alpha_hats[i] = est.alpha
        beta_hats[i] = est.beta

    empirical_var_alpha = alpha_hats.var(ddof=1)
    empirical_var_beta = beta_hats.var(ddof=1)
    crlb = cramer_rao_bounds(alpha, beta, n)

    return {
        "n": n,
        "empirical_var_alpha": empirical_var_alpha,
        "crlb_var_alpha": crlb["var_alpha_bound"],
        "empirical_var_beta": empirical_var_beta,
        "crlb_var_beta": crlb["var_beta_bound"],
    }


if __name__ == "__main__":
    from data_loader import load_data
    from estimation import mle_estimate

    df = load_data()
    charges = df["charges"].to_numpy()

    T1, T2 = sufficient_statistics(charges)
    print(f"Sufficient statistics: T1 = sum(x_i) = {T1:,.2f}, "
          f"T2 = sum(ln x_i) = {T2:,.4f}")

    mle = mle_estimate(charges)
    crlb = cramer_rao_bounds(mle.alpha, mle.beta, n=len(charges))
    print(f"CRLB Var(alpha_hat) >= {crlb['var_alpha_bound']:.6f}")
    print(f"CRLB Var(beta_hat)  >= {crlb['var_beta_bound']:.3e}")

    print("\nRunning Monte-Carlo efficiency check (this may take a few seconds)...")
    for n in (50, 200, 1338):
        result = monte_carlo_efficiency_check(mle.alpha, mle.beta, n=n, n_sims=500)
        print(
            f"n={n:>5}: empirical Var(alpha_hat)={result['empirical_var_alpha']:.5f} "
            f"vs CRLB={result['crlb_var_alpha']:.5f}"
        )
