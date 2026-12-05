"""Demonstrate RUL training on clearly synthetic engine data."""

from pathlib import Path

from aeropulse.ml.rul import save_rul_artifact, train_rul_models
from aeropulse.simulator import simulate_fleet

fleet = simulate_fleet(n_engines=20, seed=42)
sensor_columns = ["n1_pct", "n2_pct", "egt_c", "p3_kpa", "fuel_flow_kgh", "vib_mms"]
# The synthetic table uses engine_id. Normalize it to the unit_id convention.
if "unit_id" not in fleet.columns:
    fleet["unit_id"] = fleet["engine_id"]
fleet["rul"] = fleet.groupby("unit_id")["cycle"].transform("max") - fleet["cycle"]

artifact = train_rul_models(fleet, sensor_columns, window=10, rul_cap=125,
                            validation_fraction=0.2, random_state=42)

output = Path(__file__).resolve().parents[1] / "models"
output.mkdir(exist_ok=True)
path = save_rul_artifact(artifact, output / "synthetic_rul_demo.joblib")

print("Synthetic demonstration only; not NASA C-MAPSS evaluation")
print("Selected model:", artifact.selected_model_name)
for result in artifact.evaluations:
    print(f"{result.model_name}: RMSE={result.rmse:.3f}, MAE={result.mae:.3f}, NASA={result.nasa_score:.3f}")
print("Saved:", path)
