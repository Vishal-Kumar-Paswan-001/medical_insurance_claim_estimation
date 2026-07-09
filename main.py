"""
main.py
--------
End-to-end pipeline reproducing the full "Statistical Inference for Medical
Cost Modeling" report:

  Section 1: Data description & descriptive statistics
  Section 3: MOM / MLE point estimation
  Section 4: Sufficiency, Fisher Information, Cramer-Rao Lower Bound
  Section 5: Hypothesis testing (Z-test, LRT, exact UMP test, power function)
  Section 5.1: Confidence intervals (asymptotic + bootstrap BCa)
  Figures 1-3: saved to results/

Usage
-----
    python main.py                       # uses data/insurance.csv
    python main.py --data path/to.csv    # custom dataset path
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np

from data_loader import load_data, descriptive_statistics, print_descriptive_statistics
from estimation import mom_estimate, mle_estimate, print_estimates
from sufficiency import sufficient_statistics, cramer_rao_bounds
from hypothesis_testing import z_test_means, likelihood_ratio_test, ump_test, ump_power_function
from confidence_intervals import asymptotic_ci_mean, bootstrap_ci_mean, print_ci
from visualization import plot_histogram_with_gamma_fit, plot_smoker_vs_nonsmoker_density, plot_power_function


def main(data_path: Path):
    print("=" * 70)
    print("STATISTICAL INFERENCE FOR MEDICAL COST MODELING")
    print("=" * 70)

    # ---------------- Section 1: Data description ----------------
    df = load_data(data_path)
    charges = df["charges"].to_numpy()

    print("\n[Section 1] Data Description")
    stats_dict = descriptive_statistics(df)
    print_descriptive_statistics(stats_dict)

    # ---------------- Section 3: Point estimation ----------------
    print("\n[Section 3] Point Estimation")
    mom = mom_estimate(charges)
    mle = mle_estimate(charges)
    print_estimates("MOM", mom)
    print_estimates("MLE", mle)

    # ---------------- Section 4: Sufficiency & CRLB ----------------
    print("\n[Section 4] Sufficiency and Cramer-Rao Lower Bound")
    T1, T2 = sufficient_statistics(charges)
    print(f"Sufficient statistic: T1 = sum(x_i) = {T1:,.2f}, "
          f"T2 = sum(ln x_i) = {T2:,.4f}")

    crlb = cramer_rao_bounds(mle.alpha, mle.beta, n=len(charges))
    print(f"CRLB: Var(alpha_hat) >= {crlb['var_alpha_bound']:.6f}")
    print(f"CRLB: Var(beta_hat)  >= {crlb['var_beta_bound']:.3e}")

    # ---------------- Section 5: Hypothesis testing ----------------
    print("\n[Section 5] Hypothesis Testing: mu_smoker vs mu_non-smoker")
    smoker_mask = df["smoker"].str.lower() == "yes"
    xs = df.loc[smoker_mask, "charges"].to_numpy()
    xn = df.loc[~smoker_mask, "charges"].to_numpy()
    print(f"n_smoker = {len(xs)}, n_nonsmoker = {len(xn)}")

    z_res = z_test_means(xs, xn)
    print(f"  Z-test:  Z = {z_res.z_stat:.2f}, p-value = {z_res.p_value:.3e}")

    lrt_res = likelihood_ratio_test(xs, xn)
    print(f"  LRT:     statistic = {lrt_res.lrt_stat:.2f} (df={lrt_res.df}), "
          f"p-value = {lrt_res.p_value:.3e}")

    ump_res = ump_test(xs, xn, alpha_shape=mle.alpha, sig_level=0.05)
    print(f"  UMP:     U_obs = {ump_res.U_obs:.4f}, c_0.05 = {ump_res.critical_value:.4f}, "
          f"reject H0 = {ump_res.reject_h0}, p-value = {ump_res.p_value:.3e}")

    print("\n  Power function pi(lambda):")
    lam_grid = np.array([0.9, 0.7, 0.5, 0.3])
    power_vals = ump_power_function(lam_grid, ump_res.a, ump_res.b)
    for lam, pi in zip(lam_grid, power_vals):
        print(f"    lambda={lam:.1f}: pi(lambda) = {pi:.3e}")

    # ---------------- Section 5.1: Confidence intervals ----------------
    print("\n[Section 5.1] Confidence Intervals for Mean Cost")
    asym_ci = asymptotic_ci_mean(charges)
    print_ci(asym_ci)

    boot_ci = bootstrap_ci_mean(charges, n_boot=10_000, method="bca")
    print_ci(boot_ci)

    # ---------------- Figures ----------------
    print("\n[Figures] Generating and saving plots to results/ ...")
    path1 = plot_histogram_with_gamma_fit(charges, mom)
    print(f"  Saved: {path1}")

    path2 = plot_smoker_vs_nonsmoker_density(xs, xn)
    print(f"  Saved: {path2}")

    lam_fine = np.linspace(0.1, 1.5, 200)
    power_fine = ump_power_function(lam_fine, ump_res.a, ump_res.b)
    path3 = plot_power_function(lam_fine, power_fine)
    print(f"  Saved: {path3}")

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path,
        default=Path(__file__).resolve().parent / "data" / "insurance.csv",
        help="Path to insurance.csv (default: data/insurance.csv)",
    )
    args = parser.parse_args()
    main(args.data)
