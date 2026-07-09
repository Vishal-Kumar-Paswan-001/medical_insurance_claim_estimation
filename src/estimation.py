"""
estimation.py
-------------
Point estimation of the Gamma(alpha, beta) distribution parameters fitted
to medical insurance charges, reproducing Section 3.2 of the report:

  - Method of Moments (MOM), closed form.
  - Maximum Likelihood Estimation (MLE), solved numerically via the
    digamma-based estimating equation (Newton-Raphson through
    scipy.optimize.brentq / newton).

Parameterization: f(x; alpha, beta) = beta^alpha / Gamma(alpha) * x^(alpha-1) * exp(-beta*x)
  alpha = shape, beta = rate  (mean = alpha / beta)
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma


@dataclass
class GammaParams:
    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        return self.alpha / self.beta


def mom_estimate(x: np.ndarray) -> GammaParams:
    """Closed-form Method of Moments estimators.

    alpha_hat = xbar^2 / s^2
    beta_hat  = xbar / s^2
    """
    x = np.asarray(x, dtype=float)
    xbar = x.mean()
    s2 = x.var(ddof=1)   # sample variance

    alpha_hat = xbar ** 2 / s2
    beta_hat = xbar / s2
    return GammaParams(alpha=alpha_hat, beta=beta_hat)


def _mle_score_equation(alpha: float, log_xbar_minus_mean_log_x: float) -> float:
    """The 1-D estimating equation for alpha after profiling out beta:

        ln(alpha) - psi(alpha) = ln(xbar) - mean(ln(x))

    where psi is the digamma function. We solve for the root of
        g(alpha) = ln(alpha) - psi(alpha) - target = 0
    """
    return np.log(alpha) - digamma(alpha) - log_xbar_minus_mean_log_x


def mle_estimate(x: np.ndarray, alpha_init: float = None) -> GammaParams:
    """Maximum Likelihood estimators for Gamma(alpha, beta), solved via the
    digamma equation described in Section 3.2.2 of the report.

    Steps
    -----
    1. Profile out beta: beta_hat(alpha) = alpha / xbar
    2. Substitute into the score equation for alpha to get:
           ln(alpha) - psi(alpha) = ln(xbar) - (1/n) * sum(ln(x_i))
    3. Solve this 1-D equation numerically (root-finding), since there is
       no closed-form solution.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    xbar = x.mean()
    mean_log_x = np.mean(np.log(x))
    target = np.log(xbar) - mean_log_x  # this is >= 0 by Jensen's inequality

    # MOM estimate as a good starting bracket/guess
    if alpha_init is None:
        alpha_init = mom_estimate(x).alpha

    # ln(alpha) - psi(alpha) is monotonically decreasing in alpha and -> 0
    # as alpha -> infinity, and -> +infinity as alpha -> 0. So a root always
    # exists for target > 0. We bracket it generously and use Brent's method.
    lo, hi = 1e-6, max(alpha_init * 50, 1000.0)

    alpha_hat = brentq(
        lambda a: _mle_score_equation(a, target),
        lo, hi, xtol=1e-10, rtol=1e-12, maxiter=200,
    )
    beta_hat = alpha_hat / xbar

    return GammaParams(alpha=alpha_hat, beta=beta_hat)


def print_estimates(name: str, params: GammaParams) -> None:
    print(f"{name}: alpha_hat = {params.alpha:.4f}, beta_hat = {params.beta:.6f}, "
          f"implied mean = {params.mean:,.2f}")


if __name__ == "__main__":
    from data_loader import load_data

    df = load_data()
    charges = df["charges"].to_numpy()

    mom = mom_estimate(charges)
    mle = mle_estimate(charges)

    print_estimates("MOM", mom)
    print_estimates("MLE", mle)
