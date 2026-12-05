# AeroPulse RUL Model Technical Documentation

## Scope

This document describes the Remaining Useful Life (RUL) implementation. RUL is an estimate of operating cycles until a modeled end-of-life point. It is not a certified failure prediction.

## Data and Labels

For NASA C-MAPSS training trajectories, RUL is generated from run-to-failure histories:

```text
rul(row) = max_cycle(engine) - current_cycle(row)
```

An optional cap, with 125 cycles as the documented baseline, may be applied by clipping RUL at that value. The cap reduces the effect of very early, low-information portions of training trajectories.

For NASA test trajectories, official RUL labels describe remaining life at the end of each test trajectory. The implementation maps that label to each engine, uses the test trajectory's maximum cycle, and backs the label backward:

```text
rul(row) = clipped(official_end_RUL + max_test_cycle(engine) - current_cycle(row))
```

Official test labels are never used to train the model.

## Feature Engineering

The feature pipeline creates trailing, past-only windows for every selected sensor:

- raw sensor value
- trailing mean
- trailing population standard deviation
- trailing minimum
- trailing maximum
- trailing linear trend

The rolling window is causal: a row does not use cycles later than its own cycle. Short histories are allowed because rolling operations use a minimum period and trend values with insufficient valid observations are imputed.

## Preprocessing and Leakage Prevention

- Training and validation are split by engine ID, never by individual row.
- The validation fraction selects whole engines.
- The imputer and scaler are fitted only inside the training partition.
- Official NASA test labels and test trajectories are kept outside training.
- The demo currently uses engine-level random validation with a fixed seed for reproducibility.

For chronological evaluation on a real dataset, the same engine-level constraint should be retained and validation engines should be selected from a later chronological cohort when timestamps permit.

## Models

AeroPulse compares:

1. Random Forest Regressor
2. Gradient Boosting Regressor

Both use median imputation and standard scaling before fitting. Random Forest and Gradient Boosting implementations use fixed random seeds. The best model is selected using the lowest validation RMSE, then MAE, then NASA score.

## Metrics

- RMSE: penalizes large RUL errors
- MAE: reports average absolute cycle error
- NASA score: asymmetric penalty, where late predictions are penalized exponentially based on the NASA C-MAPSS challenge convention

The NASA score is calculated as:

```text
d = predicted_RUL - actual_RUL
late prediction (d >= 0): exp(d / 10) - 1
early prediction (d < 0): exp(-d / 13) - 1
```

No aviation safety threshold or maintenance decision should be derived directly from these metrics.

## Persistence

The complete artifact contains:

- fitted model
- feature column names
- sensor columns
- rolling-window size
- RUL cap
- selected model name
- validation evaluations

Artifacts use `joblib` and can be loaded for inference through `predict_rul`.

## Synthetic Validation Result

The repository's synthetic demo produced the following result with 20 simulated engines:

- Selected model: Gradient Boosting
- Random Forest: RMSE 8.728, MAE 5.752, NASA score 986.761
- Gradient Boosting: RMSE 8.645, MAE 6.246, NASA score 939.063

These values validate the synthetic pipeline only. They are not NASA C-MAPSS benchmark results.

## Limitations

- Actual NASA data was unavailable and the official archive endpoint returned HTTP 403.
- Synthetic data can show implementation behavior but cannot establish real degradation or model generalization.
- Engine-level validation is not a substitute for independent holdout data.
- Missing sensors, hidden operating conditions, concept drift, and insufficient histories can reduce reliability.
- A model should not be used for real aircraft maintenance decisions.
