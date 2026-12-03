"""Phase 2 demo: simulate one engine, print a summary, and plot every sensor."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file; no screen needed
import matplotlib.pyplot as plt
import pandas as pd

from aeropulse.simulator import DEFAULT_SENSORS, EngineConfig, simulate_engine

pd.set_option("display.width", 200)         # print wide tables without "..." in the middle
pd.set_option("display.max_columns", None)

df = simulate_engine(EngineConfig(engine_id=1, life_cycles=200, seed=42))

print(df.head())
print()
sensor_cols = [s.name for s in DEFAULT_SENSORS]
print("Average of the first 10 cycles vs the last 10 cycles:")
print(df[sensor_cols].head(10).mean().round(2).to_frame("first 10").join(
    df[sensor_cols].tail(10).mean().round(2).to_frame("last 10")))

fig, axes = plt.subplots(len(DEFAULT_SENSORS), 1, figsize=(9, 12), sharex=True)
for ax, sensor in zip(axes, DEFAULT_SENSORS):
    ax.plot(df["cycle"], df[sensor.name], linewidth=0.8)
    ax.set_ylabel(f"{sensor.label}\n[{sensor.unit}]", fontsize=8)
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("Flight cycle")
fig.suptitle("AeroPulse - SIMULATED engine, new to end of life (demonstration data)")
fig.tight_layout()

out_dir = Path(__file__).resolve().parents[1] / "output"
out_dir.mkdir(exist_ok=True)
out_file = out_dir / "phase2_engine_demo.png"
fig.savefig(out_file, dpi=150)
print(f"\nSaved plot to {out_file}")
