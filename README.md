# Day-Ahead Electricity Demand Forecasting

[![CI](https://github.com/pheli1600-byte/energy-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/pheli1600-byte/energy-demand-forecasting/actions/workflows/ci.yml)

Forecasts tomorrow's hourly electricity demand for the state of Victoria, Australia, using three
years of real grid data and temperature. Three models are compared on a full year they never saw,
from a simple benchmark up to gradient-boosted trees.

![Heatwave week forecast](docs/heatwave_week.png)

## Results (trained on 2012-2013, tested on all of 2014)

| Model | MAPE | Daily peak error | Better than naive by |
|---|---|---|---|
| Seasonal naive (same hour last week) | 7.05% | 8.79% | — |
| Linear regression (calendar + temperature) | 4.64% | 4.73% | 34% |
| **Gradient boosting (all features)** | **2.89%** | **3.16%** | **59%** |

**The interesting part: heatwaves.** In January 2014 Melbourne had four days above 40°C, and 17
hours that year were hotter than anything in the training data. Look at the chart: gradient boosting
flattens out around the highest demand it saw in training, because tree models can't extrapolate.
The linear model, which "knows" demand keeps rising with heat, tracks those peaks better.
On hours above 35°C the linear model's error is 3.5% vs 7.3% for gradient boosting. Peaks are exactly
when forecasts matter most for grid operators, so the best model on average isn't automatically the
best model to use.

## How it works

- **Day-ahead setup:** each forecast uses only information available at midnight the day before.
  The most recent demand allowed is from 24 hours earlier (`lag_24`). A unit test checks for leakage.
- **Temperature features:** demand is U-shaped in temperature (heating when cold, air conditioning
  when hot), captured with heating and cooling "degree" variables and the previous day's maximum.
- **Out-of-sample backtest:** train on 2012-2013, score on every hour of 2014.
- **Metrics:** MAE, MAPE, and error on each day's peak hour.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py        # interactive app: pick any week of 2014
python run_backtest.py      # text report + chart
pytest -q                   # 6 tests
```

## Project layout

```
forecast/
  data.py       load the hourly data
  features.py   calendar, temperature and lag features (no leakage)
  models.py     seasonal naive, linear regression, gradient boosting
  evaluate.py   backtest, metrics, error by temperature band
app.py          Streamlit front end
run_backtest.py command-line report
scripts/build_dataset.py  rebuilds data/ from the original half-hourly source
docs/EXPLAINER.md         plain-English walkthrough
```

## Limitations and next steps

- Uses **actual** temperature as a stand-in for a weather forecast, so real-world error would be
  somewhat higher.
- One train/test split. A rolling-origin backtest would give a fuller picture.
- Next: blend the linear and boosting models, or let boosting model the *residual* of the linear
  model, so the forecast can extrapolate in heatwaves.

## Data

`vic_elec` from the tsibbledata R package (O'Hara-Wild, Hyndman, Wang & Godahewa, 2022):
half-hourly operational demand from the Australian Energy Market Operator and temperature from the
Bureau of Meteorology, 2012-2014. Averaged to hourly here.

## License

MIT
