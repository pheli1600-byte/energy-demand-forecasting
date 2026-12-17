# How this project works (plain-English walkthrough)

## The question
How much electricity will Victoria use each hour tomorrow? Grid operators have to schedule power
plants a day ahead. Too little scheduled means blackouts; too much is wasted money.

## The data (`data.py`)
Hourly demand and Melbourne temperature, 2012-2014 (26,304 hours). Times are converted to local
Melbourne time, because people's routines (and so demand) follow the local clock.

## Features (`features.py`)
- **Calendar:** hour of day, day of week, month, weekend, public holiday. Demand is lower at night,
  on weekends, and on holidays (the regression says holidays cut demand by about 700 per hour).
- **Temperature:** demand rises when it's cold (heating) and when it's hot (air conditioning).
  `heating_degrees` = how far below 18°C; `cooling_degrees` = how far above 22°C.
- **Lags:** demand at the same hour yesterday (`lag_24`) and last week (`lag_168`).
- **No leakage:** a day-ahead forecast is made at midnight, so we can't use demand from 1 hour ago.
  `lag_24` is the most recent value allowed. A test checks this.

## Models (`models.py`)
1. **Seasonal naive:** "same as last week." The benchmark to beat.
2. **Linear regression:** easy to interpret. Each extra degree above 22°C adds roughly 100 to demand
   (plus a squared term because the effect speeds up in extreme heat).
3. **Gradient boosting:** builds hundreds of small decision trees, each fixing the errors of the
   previous ones. Learns interactions automatically (heat matters more on weekday afternoons).

## Evaluation (`evaluate.py`)
- Train on 2012-2013, test on 2014. Never test on data the model trained on.
- **MAPE:** average % error. **Peak error:** % error on each day's highest hour.

## Key finding to talk about
Gradient boosting wins on average (2.9% vs 4.6%) but **loses in extreme heat** (7.3% vs 3.5% above
35°C). Trees predict by averaging training examples, so they can never predict a value higher than
anything they've seen. Hours that are hotter than any in the training data get capped. Linear models
extrapolate. That's a real trade-off, and choosing between them depends on what you care about
(average accuracy vs peaks).

## Questions an interviewer might ask
1. *Why the seasonal naive benchmark?* A model is only useful if it beats the simple rule people would otherwise use.
2. *How did you avoid data leakage?* Time-based split, and lags of at least 24 hours.
3. *Why is your error understated?* We used actual temperatures, not forecasts.
4. *Why does boosting fail in heatwaves?* Trees can't extrapolate beyond the training range.
5. *How would you fix it?* Blend models, or fit boosting on the linear model's residuals.
6. *Why MAPE and not just MAE?* MAPE is unit-free and easy to compare; MAE is in demand units. Peaks matter most operationally.
7. *What's the economics link?* Demand forecasts drive wholesale electricity prices and capacity planning; peak demand sets how many power plants must exist.
