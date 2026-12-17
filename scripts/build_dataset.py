"""Rebuild data/vic_hourly.csv from the original half-hourly source.

Run with:  python scripts/build_dataset.py
"""

from pathlib import Path

import pandas as pd

SOURCE = "https://raw.githubusercontent.com/skforecast/skforecast-datasets/main/data/vic_electricity.csv"
OUT = Path(__file__).resolve().parent.parent / "data" / "vic_hourly.csv"


def main() -> None:
    raw = pd.read_csv(SOURCE)
    raw["time"] = pd.to_datetime(raw["Time"], utc=True)
    raw = raw.set_index("time")
    hourly = pd.DataFrame({
        "demand": raw["Demand"].resample("h").mean(),
        "temperature_c": raw["Temperature"].resample("h").mean(),
        "holiday": raw["Holiday"].resample("h").max(),
    }).dropna()
    hourly.index.name = "time_utc"
    hourly.round(2).to_csv(OUT)
    print(f"Wrote {len(hourly):,} hourly rows to {OUT}")


if __name__ == "__main__":
    main()
