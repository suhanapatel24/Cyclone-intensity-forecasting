# Cyclone Wind-Intensity Forecasting

A rebuild of my earlier cyclone forecasting project. It uses **NOAA IBTrACS v04r01** storm tracks to forecast **maximum sustained wind speed 6 hours ahead** using Random Forest and gradient boosting regression. It is not a real-time weather-warning product.

## Official data

NOAA/NCEI IBTrACS: https://www.ncei.noaa.gov/products/international-best-track-archive

Download the official modern-era global CSV (`ibtracs.since1980.list.v04r01.csv`) from:

https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.since1980.list.v04r01.csv

The CSV's **second row contains units** and is skipped by the loader. Raw data is intentionally excluded from Git.

## Run

```bash
python -m pip install -r requirements.txt
python -m cyclone.pipeline --input data/raw/ibtracs.since1980.list.v04r01.csv --output outputs
pytest -q
```

The pipeline outputs metrics, predictions, basin-level evaluation, feature importance, and a serialized model. It uses **storm-group holdout** to prevent observations from the same cyclone appearing in both train and test.

## Method

1. Read official IBTrACS observations and parse storm ID, UTC time, basin, location, wind, and pressure.
2. Select USA_WIND where available and WMO_WIND otherwise (mixed-source wind estimates are an important limitation).
3. Build causal features from current/prior observations: wind, 6-hour change, pressure, location, motion speed, and basin.
4. Keep the 00, 06, 12 and 18 UTC observations (rows in between are largely interpolated) and build a **strictly 6-hour-ahead target** by matching timestamps.
5. Train both regressors to predict the change in wind, on storm-separated train/test groups.
6. Evaluate MAE, RMSE, R2, per-basin MAE, and feature importance.

**Important:** Forecasting future wind using *current wind* is valid as a baseline. No future observations are used as model inputs. NOAA IBTrACS data are historical best tracks, not live operational forecasts.

## Results

138,400 six-hourly examples from 4,817 storms (IBTrACS since 1980, downloaded December 2026). 964 storms were held out and never used for training or model choice.

| Forecast of wind 6 hours ahead | Mean absolute error |
| --- | :---: |
| Assume no change (baseline) | 3.59 kt |
| Random Forest | 3.22 kt |
| **Gradient boosting** | **2.94 kt** |

Both models predict the *change* in wind. The model design was chosen by grouped cross-validation on the training storms only. Full metrics, including each basin, are in `results/metrics.json`.

Two loading bugs were found and fixed along the way, each with a test: the North Atlantic basin code `NA` was read as a missing value, and 3-hourly tracks were paired only between neighbouring rows, which discarded most examples.
