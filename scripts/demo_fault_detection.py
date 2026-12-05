"""Phase 4 demonstration: detect anomalies in a simulated engine fleet."""

from pathlib import Path

import pandas as pd

from aeropulse.maintenance import FaultHistory, run_fault_detection
from aeropulse.maintenance.thresholds import FaultConfig
from aeropulse.simulator import simulate_fleet


fleet = simulate_fleet(n_engines=10, seed=7)
engine = fleet[fleet["engine_id"] == 1].copy()
config = FaultConfig(baseline="train", train_fraction=0.7)
report = run_fault_detection(engine, config=config)

print(report.comparison)
print("\nSeverity counts:")
print(report.severities.map({0: "NORMAL", 1: "WARNING", 2: "CRITICAL"}).value_counts())

history = FaultHistory(path=None)
history.record(report.events)
print(f"\nDetected events: {len(report.events)}")
print(f"New fault-history records: {len(history)}")

output = Path(__file__).resolve().parents[1] / "output"
output.mkdir(exist_ok=True)
report.df.assign(severity=report.severities.map({0: "NORMAL", 1: "WARNING", 2: "CRITICAL"})) \
    .to_csv(output / "phase4_fault_detection.csv", index=False)
report.events.to_csv(output / "phase4_events.csv", index=False)
print(f"Saved Phase 4 outputs to {output}")
