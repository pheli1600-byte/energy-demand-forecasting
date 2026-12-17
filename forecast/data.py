"""Load hourly electricity demand and temperature for Victoria, Australia.

Source: the `vic_elec` dataset from the tsibbledata R package (O'Hara-Wild,
Hyndman, Wang & Godahewa), which collects half-hourly operational demand
from the Australian Energy Market Operator (AEMO) and Melbourne temperature
from the Australian Bureau of Meteorology, 2012-2014. We average each pair
of half-hours into one hourly value (see `scripts/build_dataset.py`).
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "vic_hourly.csv"
LOCAL_TZ = "Australia/Melbourne"


def load_hourly(path: Path = DATA_PATH) -> pd.DataFrame:
    """Hourly data indexed by local Melbourne time.

    Columns: demand, temperature_c, holiday (True on public holidays).
    """
    df = pd.read_csv(path, parse_dates=["time_utc"])
    df["time"] = df["time_utc"].dt.tz_convert(LOCAL_TZ)
    df = df.drop(columns="time_utc").set_index("time").sort_index()
    df["holiday"] = df["holiday"].astype(bool)
    return df
