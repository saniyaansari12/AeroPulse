"""Phase 3 demo: simulate a fleet, correct for power, smooth, and build Plotly charts."""
from pathlib import Path

import pandas as pd

from aeropulse.analytics.processing import process_engine_frame
from aeropulse.simulator import DEFAULT_SENSORS, simulate_fleet
from aeropulse.viz.charts import power_correction_figure, sensor_overview_figure

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

BASELINE_CYCLES = 30
WINDOW = 10
sensor_names = [s.name for s in DEFAULT_SENSORS]

fleet = simulate_fleet(n_engines=10, seed=0)
processed, exponents = process_engine_frame(
    fleet, sensor_names, baseline_cycles=BASELINE_CYCLES, window=WINDOW)

# 1. Did the regression recover the exponents the simulator used?
print("Power exponent a: estimated from the data vs the true value inside the simulator")
print(pd.DataFrame({
    "sensor": sensor_names,
    "estimated a": [round(exponents[n], 2) for n in sensor_names],
    "true a": [s.power_exponent for s in DEFAULT_SENSORS],
}).to_string(index=False))

# 2. How much did correction reduce scatter while the engine was healthy? (engine 1)
healthy = processed[(processed["engine_id"] == 1) & (processed["cycle"] <= BASELINE_CYCLES)]
print(f"\nEngine 1, first {BASELINE_CYCLES} cycles (healthy): scatter before vs after correction")
print(pd.DataFrame({
    "sensor": sensor_names,
    "raw std": [healthy[n].std().round(3) for n in sensor_names],
    "corrected std": [healthy[f"{n}_corr"].std().round(3) for n in sensor_names],
    "reduction (x)": [(healthy[n].std() / healthy[f"{n}_corr"].std()).round(1) for n in sensor_names],
}).to_string(index=False))

# 3. Where did engine 1 end up, relative to its own healthy baseline?
last = processed[processed["engine_id"] == 1].iloc[-1]
print(f"\nEngine 1 at its final cycle ({int(last['cycle'])}): change vs healthy baseline")
print(pd.DataFrame({
    "sensor": [f"{s.label} [{s.unit}]" for s in DEFAULT_SENSORS],
    "change": [round(last[f"{s.name}_dev"], 2) for s in DEFAULT_SENSORS],
}).to_string(index=False))

# 4. Charts and data file
out_dir = Path(__file__).resolve().parents[1] / "output"
out_dir.mkdir(exist_ok=True)
egt = next(s for s in DEFAULT_SENSORS if s.name == "egt_c")
power_correction_figure(processed, 1, egt).write_html(
    out_dir / "phase3_egt_correction.html", include_plotlyjs="cdn")
sensor_overview_figure(processed, 1, DEFAULT_SENSORS, window=WINDOW).write_html(
    out_dir / "phase3_engine1_overview.html", include_plotlyjs="cdn")
processed.to_csv(out_dir / "phase3_processed.csv", index=False)
print(f"\nSaved 2 charts and 1 CSV file to {out_dir}")
