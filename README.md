# Statistical Inference for Medical Cost Modeling

A from-scratch statistical inference study of medical insurance costs, applying
classical estimation and hypothesis-testing theory to the **Medical Cost
Personal Dataset** (1,338 individual insurance billing records). This repo
contains the full Python implementation behind the accompanying project
report, *"Statistical Inference for Medical Cost Modeling"* (IIT Kharagpur,
Department of Mathematics, Statistical Inference course).

**Team:** Vishal Kumar Paswan, Richeeck Ghosh, Harshit Panthi, Shreyash Sharan

## Overview

Medical costs are strictly positive and heavily right-skewed, which makes the
Gaussian assumption inappropriate for modeling them directly. This project
instead models raw insurance charges as a **Gamma-distributed random
variable** and builds a complete statistical inference pipeline around that
model:

- **Point estimation** of the Gamma shape/rate parameters via the Method of
  Moments (closed form) and Maximum Likelihood Estimation (solved numerically
  through the digamma equation, since no closed form exists).
- **Sufficiency and efficiency theory**: derivation and verification of the
  minimal sufficient statistic (Neyman-Fisher Factorization), the Fisher
  Information Matrix, and the Cramer-Rao Lower Bound, plus a Monte Carlo
  check that the MLE's variance approaches the CRLB as sample size grows.
- **Hypothesis testing**: does smoking increase expected medical cost? This
  is tested four independent ways — a two-sample Z-test, a Likelihood Ratio
  Test, and an **exact Uniformly Most Powerful (UMP) test** built from the
  Neyman-Pearson Lemma and the Karlin-Rubin Theorem, along with the test's
  closed-form power function (via the F-distribution).
- **Interval estimation**: 95% confidence intervals for mean cost via the
  asymptotic (Delta Method / CLT) approach and a non-parametric bootstrap
  (BCa, B=10,000 resamples).

The goal is to demonstrate, end to end, how rigorous parametric inference
(rather than black-box ML) can support real actuarial decisions: setting
statutory capital reserves, classifying smokers as a distinct risk class, and
quantifying the uncertainty behind both.

## Repository Structure

```
si_project/
├── README.md                    <- this file
├── requirements.txt
├── main.py                      <- runs the full pipeline end-to-end
├── data/
│   └── README.md                <- where to get insurance.csv
├── results/                     <- generated figures land here
└── src/
    ├── data_loader.py           <- Sec 1: load data + descriptive stats
    ├── estimation.py            <- Sec 3: MOM & MLE point estimation
    ├── sufficiency.py           <- Sec 4: sufficiency, Fisher Info, CRLB
    ├── hypothesis_testing.py    <- Sec 5: Z-test, LRT, exact UMP test, power
    ├── confidence_intervals.py  <- Sec 5.1: asymptotic & bootstrap BCa CIs
    └── visualization.py         <- Figures 1-3
```

## Setup

```bash
git clone <this-repo>
cd si_project
pip install -r requirements.txt
```

Download **`insurance.csv`** from the Kaggle
["Medical Cost Personal Datasets"](https://www.kaggle.com/datasets/mirichoi0218/insurance)
(sourced from *Machine Learning with R* by Brett Lantz) and place it at
`data/insurance.csv`. Expected columns: `age, sex, bmi, children, smoker,
region, charges`.

## Usage

Run the complete analysis:

```bash
python main.py
```

This prints every statistic reported in the paper (descriptive stats, MOM/MLE
estimates, sufficient statistics, CRLB, all four hypothesis tests, both
confidence intervals) to the console, and saves three figures to `results/`:

- `figure1_histogram_gamma_fit.png` — histogram of charges with the fitted
  Gamma(MOM) density overlaid.
- `figure2_smoker_vs_nonsmoker.png` — separate Gamma fits for smokers vs.
  non-smokers, plus the pooled fit.
- `figure3_power_function.png` — the exact UMP test's power function.

You can also run any module standalone, e.g.:

```bash
python -m src.estimation          # just MOM/MLE
python -m src.hypothesis_testing  # just the four hypothesis tests
```

(or `cd src && python estimation.py`, since each module also has a
`if __name__ == "__main__":` block for quick, isolated testing.)

## Methodology Summary

### 1. Model

Insurance charges $X_1, \dots, X_n$ are modeled i.i.d. from a two-parameter
Gamma distribution:

$$f(x; \alpha, \beta) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{\alpha - 1} e^{-\beta x}, \quad x > 0$$

with shape $\alpha$ and rate $\beta$, so that $E[X] = \alpha/\beta$.

### 2. Point Estimation

- **MOM** solves $\bar X = \alpha/\beta$ and $S^2 = \alpha/\beta^2$ in closed
  form: $\hat\alpha_{MOM} = \bar X^2 / S^2$, $\hat\beta_{MOM} = \bar X / S^2$.
- **MLE** has no closed form. Profiling out $\beta$ reduces the score
  equations to the single digamma equation
  $\ln(\hat\alpha) - \psi(\hat\alpha) = \ln(\bar X) - \overline{\ln X}$,
  solved numerically via Brent's method (`estimation.mle_estimate`).

### 3. Sufficiency & Efficiency

By the Neyman-Fisher Factorization Theorem, $T = (\sum X_i, \sum \ln X_i)$ is
minimal sufficient and complete for $(\alpha, \beta)$, so by the
Lehmann-Scheffé theorem $\bar X$ is the UMVUE of the mean. The Fisher
Information Matrix is derived from the log-likelihood's second derivatives
(involving the trigamma function $\psi'$), giving closed-form Cramer-Rao
bounds on $\mathrm{Var}(\hat\alpha)$ and $\mathrm{Var}(\hat\beta)$. A Monte
Carlo simulation (`sufficiency.monte_carlo_efficiency_check`) confirms the
MLE's empirical variance converges to this bound as $n$ grows.

### 4. Hypothesis Testing: does smoking raise expected cost?

Testing $H_0: \mu_s \le \mu_{ns}$ vs $H_1: \mu_s > \mu_{ns}$ (equivalently,
under a shared shape parameter, $H_0: \beta_s \ge \beta_{ns}$ vs
$H_1: \beta_s < \beta_{ns}$), four ways:

1. A large-sample two-sample **Z-test** on the means.
2. A **Likelihood Ratio Test** comparing independent per-group Gamma fits
   against one pooled fit ($\chi^2$ approximation).
3. The **exact UMP test**: since the Gamma family has a monotone likelihood
   ratio in $T = \sum X_i$ (Karlin-Rubin), and under $H_0^*: \beta_s =
   \beta_{ns}$ the statistic $U = T_s / (T_s + T_{ns}) \sim
   \mathrm{Beta}(n_s\alpha, n_{ns}\alpha)$, the UMP test rejects $H_0$ when
   $U$ exceeds the Beta-distribution critical value.
4. The UMP test's **power function** $\pi(\lambda)$ (where $\lambda =
   \beta_s/\beta_{ns}$), which has a closed form in terms of the
   F-distribution CDF.

### 5. Confidence Intervals

- **Asymptotic**: $\bar X \pm z_{0.025} \cdot S/\sqrt n$, justified by the
  CLT / Delta Method.
- **Bootstrap BCa**: $B = 10{,}000$ non-parametric resamples, bias-corrected
  and accelerated to account for the heavy right skew of the raw charges
  (implemented from scratch in `confidence_intervals._bca_interval`, following
  Efron & Tibshirani's standard BCa formula).

## Notes on Reproducing the Report's Exact Numbers

The code reproduces the report's methodology exactly; the printed numbers
will match the report once run against the same `insurance.csv` (1,338 rows,
274 smokers / 1,064 non-smokers). Minor floating-point differences from the
report (e.g. in the 4th significant digit) can arise from solver tolerances
in the digamma root-find and from bootstrap resampling randomness (seeded,
but implementation-dependent).

## References

1. Casella, G. & Berger, R.L. (2002). *Statistical Inference* (2nd ed.). Duxbury Press.
2. McCullagh, P. & Nelder, J.A. (1989). *Generalized Linear Models*. CRC Press.
3. Lantz, B. (2013). *Machine Learning with R*. Packt Publishing. (Source of the Kaggle insurance dataset.)
4. Lehmann, E.L. & Casella, G. (1998). *Theory of Point Estimation* (2nd ed.). Springer.

## License

MIT — feel free to reuse and adapt for your own coursework or portfolio.
