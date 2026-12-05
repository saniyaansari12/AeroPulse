# AeroPulse

AeroPulse is an educational aircraft-engine health-monitoring project implemented in Python. It combines a synthetic turbofan simulator, signal processing, fault detection, NASA C-MAPSS-compatible data loading, and Remaining Useful Life (RUL) machine-learning workflows.

## Implemented Features

- **Phase 1:** reproducible development environment and toolchain verification
- **Phase 2:** one-engine and fleet simulation with six illustrative sensors
- **Phase 3:** power correction, trailing rolling means, EWMA, baseline deviation, and Plotly charts
- **Phase 4:** Z-scores, sudden-change detection, demonstration limits, Isolation Forest, severity classification, persistent fault history, and Streamlit UI
- **Phase 5:** NASA C-MAPSS FD001-FD004 loaders, 26-column parsing, RUL label generation, rolling features, engine-level splitting, and sensor history charts
- **Phase 6:** Random Forest and Gradient Boosting RUL pipelines, engine-separated validation, RMSE/MAE/NASA metrics, model selection, prediction, and joblib persistence
- **Interactive Engine Simulation:** animated turbofan visualization, live simulator telemetry, scenario controls, Phase 3 processing, and Phase 4 condition status

AeroPulse is not certified for aviation use. Statistical anomaly and RUL outputs are educational demonstrations, not maintenance-release or airworthiness decisions.

## Architecture

- `src/aeropulse/simulator/`: synthetic engines and sensor definitions
- `src/aeropulse/analytics/`: power correction and smoothing
- `src/aeropulse/maintenance/`: fault detection and history
- `src/aeropulse/data/nasa.py`: C-MAPSS loading and RUL labels
- `src/aeropulse/data/features.py`: reproducible window features and engine splits
- `src/aeropulse/ml/rul.py`: RUL training, evaluation, prediction, and persistence
- `src/aeropulse/viz/`: Plotly chart builders
- `app/`: Streamlit application
- `scripts/`: runnable demonstrations
- `tests/`: automated tests

## Installation

```bash
cd /workspaces/AeroPulse
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run the Simulator and Demos

```bash
python scripts/demo_simulator.py
python scripts/demo_processing.py
python scripts/demo_fault_detection.py
python scripts/demo_rul_training.py
```

The RUL training demo is explicitly synthetic. It does not use or claim NASA C-MAPSS evaluation.

## Run the Dashboard

```bash
streamlit run app/app.py --server.headless true --server.address 0.0.0.0
```

Open `http://localhost:8501`.

## NASA C-MAPSS Data

Official NASA C-MAPSS attribution: NASA Prognostics Center of Excellence, C-MAPSS turbofan engine degradation dataset.

Place official files under `datasets/raw/`:

```text
datasets/raw/train_FD001.txt
datasets/raw/test_FD001.txt
datasets/raw/RUL_FD001.txt
datasets/raw/train_FD002.txt
datasets/raw/test_FD002.txt
datasets/raw/RUL_FD002.txt
```

Continue with FD003 and FD004 in the same pattern. Raw NASA files are ignored by Git. Do not modify official files or fabricate substitutes.

The loader accepts whitespace-separated files, assigns the 26 canonical C-MAPSS columns, validates cycles and IDs, and separates train/test/RUL inputs.

## Train and Evaluate RUL Models

The synthetic demo uses the implementation's engine-level split and reports RMSE, MAE, and the asymmetric NASA prognostics score:

```bash
python scripts/demo_rul_training.py
```

For actual C-MAPSS training, use `generate_training_rul`, `rolling_window_features`, `engine_level_split`, and `train_rul_models`. Official test RUL labels must be loaded separately with `load_cmapss_rul` and must never be used for training.

## Load a Saved Model

```python
from aeropulse.ml import load_rul_artifact, predict_rul

artifact = load_rul_artifact("models/synthetic_rul_demo.joblib")
predictions = predict_rul(artifact, engine_history)
```

## Tests

```bash
pytest -q
python verify_setup.py
python -m compileall -q src app scripts tests
```

The current prototype suite contains 61 passing tests, including Phase 1–6 behavior,
engine-level leakage checks, C-MAPSS parsing fixtures, model persistence, and Streamlit UI smoke tests.

## Reproduce the Synthetic Prototype

```bash
python scripts/demo_processing.py
python scripts/demo_fault_detection.py
python scripts/demo_rul_training.py
streamlit run app/app.py --server.headless true --server.address 0.0.0.0
```

## Prototype Status

The repository has a passing automated test suite and a runnable synthetic dashboard.
The current implementation is complete for the available environment: official NASA
C-MAPSS files are not committed, and NASA benchmark training/evaluation is therefore
not claimed. The synthetic RUL demonstration selected Gradient Boosting with:

- Random Forest: RMSE `8.728`, MAE `5.752`, NASA score `986.761`
- Gradient Boosting: RMSE `8.645`, MAE `6.246`, NASA score `939.063`

These values validate the prototype pipeline only.

## Known Limitations

- Official NASA C-MAPSS data was not available in this workspace, and direct official archive access returned HTTP 403.
- No claims of NASA-trained model performance are made.
- Synthetic fixtures and the synthetic RUL artifact validate code paths only.
- NASA test RUL labels are end-of-test remaining-life targets, not end-to-end predictions for every test row; the loader documents and supports backward extrapolation.
- RUL estimates are not a substitute for engineering inspection or maintenance programs.
