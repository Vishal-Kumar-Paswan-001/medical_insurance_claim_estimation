"""
visualization.py
------------------
Reproduces the two figures from the report:

  Figure 1: Histogram of insurance charges with the fitted Gamma(MOM) density
            overlaid ("Density Plot of Insurance Charges").
  Figure 2: Density comparison of separate Gamma fits for smokers vs.
            non-smokers, plus the pooled fit ("Density Plot of Insurance
            Charges for Smokers v/s Non Smokers").

All figures are saved to the results/ directory as PNG files.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma as gamma_dist

from estimation import GammaParams, mom_estimate, mle_estimate

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def plot_histogram_with_gamma_fit(
    x: np.ndarray, params: GammaParams, save_path: Path = None, show: bool = False
) -> Path:
    """Figure 1: Histogram of charges with the fitted Gamma density overlaid."""
    x = np.asarray(x, dtype=float)
    save_path = save_path or RESULTS_DIR / "figure1_histogram_gamma_fit.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(x, bins=40, density=True, alpha=0.6, color="#8ec9e0",
            edgecolor="white", label="Data")

    xs = np.linspace(x.min(), x.max(), 500)
    # scipy's gamma uses scale = 1/beta (rate)
    pdf = gamma_dist.pdf(xs, a=params.alpha, scale=1.0 / params.beta)
    ax.plot(xs, pdf, color="crimson", linewidth=2, label="Gamma Fit (MOM)")

    ax.set_title("Histogram with Gamma Distribution Fit")
    ax.set_xlabel("Charges")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_smoker_vs_nonsmoker_density(
    x_smoker: np.ndarray, x_nonsmoker: np.ndarray, save_path: Path = None, show: bool = False
) -> Path:
    """Figure 2: Separate Gamma density fits for smokers and non-smokers,
    plus the pooled (combined-sample) fit, for visual comparison.
    """
    xs, xn = np.asarray(x_smoker, float), np.asarray(x_nonsmoker, float)
    x_all = np.concatenate([xs, xn])
    save_path = save_path or RESULTS_DIR / "figure2_smoker_vs_nonsmoker.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fit_s = mle_estimate(xs)
    fit_n = mle_estimate(xn)
    fit_pooled = mle_estimate(x_all)

    grid = np.linspace(x_all.min(), x_all.max(), 500)
    pdf_s = gamma_dist.pdf(grid, a=fit_s.alpha, scale=1.0 / fit_s.beta)
    pdf_n = gamma_dist.pdf(grid, a=fit_n.alpha, scale=1.0 / fit_n.beta)
    pdf_pooled = gamma_dist.pdf(grid, a=fit_pooled.alpha, scale=1.0 / fit_pooled.beta)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(grid, pdf_s, color="#1f77b4", linewidth=2, label="Smoker Fit")
    ax.plot(grid, pdf_n, color="#ff7f0e", linewidth=2, label="Non-Smoker Fit")
    ax.plot(grid, pdf_pooled, color="#2ca02c", linewidth=2, linestyle="--", label="Pooled Fit")

    ax.set_title("Likelihood Comparison: Separate vs Pooled Models")
    ax.set_xlabel("Charges")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_power_function(lam_grid: np.ndarray, power_vals: np.ndarray, save_path: Path = None) -> Path:
    """Optional extra plot: the UMP test's power function pi(lambda) vs lambda."""
    save_path = save_path or RESULTS_DIR / "figure3_power_function.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(lam_grid, power_vals, color="#6a3d9a", linewidth=2)
    ax.axvline(1.0, color="grey", linestyle=":", linewidth=1)
    ax.set_title("Power Function of the Exact UMP Test")
    ax.set_xlabel(r"$\lambda = \beta_s / \beta_{ns}$")
    ax.set_ylabel(r"Power $\pi(\lambda)$")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    from data_loader import load_data

    df = load_data()
    charges = df["charges"].to_numpy()
    mom = mom_estimate(charges)

    path1 = plot_histogram_with_gamma_fit(charges, mom)
    print(f"Saved: {path1}")

    smoker_mask = df["smoker"].str.lower() == "yes"
    xs = df.loc[smoker_mask, "charges"].to_numpy()
    xn = df.loc[~smoker_mask, "charges"].to_numpy()

    path2 = plot_smoker_vs_nonsmoker_density(xs, xn)
    print(f"Saved: {path2}")
