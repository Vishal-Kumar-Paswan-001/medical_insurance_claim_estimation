"""
data_loader.py
---------------
Loads the Medical Cost Personal Dataset (insurance.csv) and computes the
descriptive statistics reported in Section 1 of the project report
(sample size, mean, variance, std dev, min, max, skewness).

Dataset source: Kaggle - "Machine Learning with R" by Brett Lantz.
Expected columns: age, sex, bmi, children, smoker, region, charges
"""

from pathlib import Path
import pandas as pd
from scipy.stats import skew

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "insurance.csv"


def load_data(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the insurance dataset from a CSV file.

    Parameters
    ----------
    path : Path
        Path to insurance.csv. Defaults to data/insurance.csv relative to
        the project root.

    Returns
    -------
    pd.DataFrame
        Raw dataset with columns: age, sex, bmi, children, smoker, region, charges
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find dataset at {path}.\n"
            "Download 'insurance.csv' from the Kaggle 'Medical Cost Personal "
            "Datasets' (Machine Learning with R, Brett Lantz) and place it in "
            "the data/ directory."
        )
    df = pd.read_csv(path)

    required_cols = {"charges", "smoker", "region"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    return df


def descriptive_statistics(df: pd.DataFrame) -> dict:
    """Compute the descriptive statistics for the 'charges' variable
    reported in Section 1 (Table: Descriptive Statistics) of the report.

    Returns
    -------
    dict with keys: sample_size, mean, variance, std_dev, minimum, maximum, skewness
    """
    charges = df["charges"].to_numpy()

    stats = {
        "sample_size": len(charges),
        "mean": charges.mean(),
        "variance": charges.var(ddof=1),   # sample variance
        "std_dev": charges.std(ddof=1),
        "minimum": charges.min(),
        "maximum": charges.max(),
        "skewness": skew(charges, bias=False),
    }
    return stats


def print_descriptive_statistics(stats: dict) -> None:
    """Pretty-print the descriptive statistics table (mirrors report layout)."""
    print("Descriptive Statistics")
    print("-" * 40)
    print(f"{'Sample Size':<15}{stats['sample_size']:>15,}")
    print(f"{'Mean':<15}{stats['mean']:>15,.2f}")
    print(f"{'Variance':<15}{stats['variance']:>15,.0f}")
    print(f"{'Std Dev':<15}{stats['std_dev']:>15,.2f}")
    print(f"{'Minimum':<15}{stats['minimum']:>15,.2f}")
    print(f"{'Maximum':<15}{stats['maximum']:>15,.2f}")
    print(f"{'Skewness':<15}{stats['skewness']:>15.2f}")
    print("-" * 40)


if __name__ == "__main__":
    data = load_data()
    stats = descriptive_statistics(data)
    print_descriptive_statistics(stats)
