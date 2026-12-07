"""Run the normal benchmark test (Section 5 300k-path check + base volatility swap study)."""

from heston_volswap.cli import print_week1_and_pricing_report


if __name__ == "__main__":
    print_week1_and_pricing_report(n_paths=300_000, substeps=10, seed=42)
