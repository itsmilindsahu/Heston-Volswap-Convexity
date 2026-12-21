"""Extract observed NIFTY option closes from a local NSE FO bhavcopy archive.

No prices are generated. Only contracts with positive traded volume, positive
close and strictly positive time to expiry are exported. ACT/365 is used.
"""
import argparse
from pathlib import Path

import pandas as pd


def extract_snapshot(source: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    raw = pd.read_csv(source)
    raw = raw[(raw["TckrSymb"] == "NIFTY") & (raw["FinInstrmTp"] == "IDO")].copy()
    dates = pd.to_datetime(raw["TradDt"], errors="raise").unique()
    if len(dates) != 1:
        raise ValueError("Expected exactly one NIFTY trade date")
    date = pd.Timestamp(dates[0])
    raw["expiry"] = pd.to_datetime(raw["FininstrmActlXpryDt"], errors="raise")
    raw["zero_close"] = raw["ClsPric"] <= 0
    raw["no_trade"] = raw["TtlTradgVol"] <= 0
    raw["expired"] = raw["expiry"] <= date
    raw["included"] = ~(raw["zero_close"] | raw["no_trade"] | raw["expired"])
    used = raw[raw["included"]]
    chain = pd.DataFrame({
        "expiry_years": (used["expiry"] - date).dt.days / 365.0,
        "strike": used["StrkPric"], "option_type": used["OptnTp"],
        "price": used["ClsPric"],
    }).sort_values(["expiry_years", "strike", "option_type"]).reset_index(drop=True)
    if chain.empty or not chain["option_type"].isin(["CE", "PE"]).all():
        raise ValueError("No usable NIFTY option closes")
    if chain.duplicated(["expiry_years", "strike", "option_type"]).any():
        raise ValueError("Duplicate option contracts")
    return chain, raw, date


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/nse/option_chain.csv"))
    args = parser.parse_args()
    chain, raw, date = extract_snapshot(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    chain.to_csv(args.out, index=False)
    print(f"{date.date()}: {len(chain)} observed closes from {len(raw)} NIFTY rows")
