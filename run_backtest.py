"""Command-line report: backtest all models on 2014 and save charts.

Run with:  python run_backtest.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from forecast import backtest, build_features, load_hourly
from forecast.evaluate import error_by_temperature

OUT = Path(__file__).resolve().parent / "docs"


def main() -> None:
    raw = load_hourly()
    scores, preds = backtest(build_features(raw))
    print("Backtest on 2014 (trained on 2012-2013):\n")
    print(scores.round(2).to_string(index=False))

    best = scores.sort_values("MAPE %").iloc[0]["model"]
    print(f"\nError by temperature band, {best}:\n")
    print(error_by_temperature(preds, raw["temperature_c"], best).round(2).to_string())

    OUT.mkdir(exist_ok=True)
    week = preds.loc["2014-01-13":"2014-01-19"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(week.index, week["actual"], color="black", lw=2, label="Actual")
    colors = ["#9ca3af", "#f59e0b", "#2563eb"]
    for col, c in zip([m for m in preds.columns if m != "actual"], colors):
        ax.plot(week.index, week[col], lw=1.3, color=c, label=col)
    ax.set_title("Heatwave week, 13-19 January 2014 (out-of-sample)")
    ax.set_ylabel("Demand (hourly average)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "heatwave_week.png", dpi=150)
    print(f"\nSaved chart to {OUT / 'heatwave_week.png'}")


if __name__ == "__main__":
    main()
