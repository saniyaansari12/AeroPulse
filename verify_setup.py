"""Phase 1 smoke test: confirms the toolchain works before we write real code."""
import sys

import matplotlib
import numpy as np
import pandas as pd
import plotly
import sklearn
import streamlit
from sklearn.ensemble import RandomForestRegressor

print(f"Python       {sys.version.split()[0]}")
for lib in (np, pd, sklearn, plotly, matplotlib, streamlit):
    print(f"{lib.__name__:<12} {lib.__version__}")

# Tiny end-to-end ML check: learn y = 2x from noisy data.
rng = np.random.default_rng(seed=0)
x = rng.uniform(0, 10, size=(200, 1))
y = 2 * x.ravel() + rng.normal(0, 0.5, size=200)
model = RandomForestRegressor(n_estimators=50, random_state=0).fit(x, y)
print("Prediction for x=5:", round(float(model.predict([[5.0]])[0]), 2), "(expect about 10)")

import aeropulse  # noqa: E402  (works only if `pip install -e .` succeeded)
print("aeropulse package import: OK")
