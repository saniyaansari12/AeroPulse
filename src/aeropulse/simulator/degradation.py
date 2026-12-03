"""Engine degradation model.

We track wear with one number, the degradation index d:

    d = 0  brand-new engine
    d = 1  end of life (our modelling convention for "failed")

Wear in real engines tends to start slowly and then accelerate, so we use an
exponential-shaped curve:

    t    = (n - 1) / (N - 1)                  progress through life, 0 to 1
    g(t) = (exp(b*t) - 1) / (exp(b) - 1)      shape function, g(0)=0, g(1)=1
    d(n) = d0 + (1 - d0) * g(t)               d0 = initial wear

    n   cycle number (1 .. N)       N   total cycles to end of life
    b   shape parameter; larger b = wear stays low longer, then surges
        (b = 0 gives a straight line)
    d0  initial wear of this particular engine (manufacturing variation)

This is a modelling assumption, not a law of nature. It is inspired by the
way the NASA C-MAPSS data were generated, but it is not NASA's equation.
"""
import numpy as np


def degradation_curve(n_cycles: int, shape: float = 3.0, initial_wear: float = 0.0) -> np.ndarray:
    """Return the degradation index d for cycles 1..n_cycles."""
    if n_cycles < 2:
        raise ValueError("n_cycles must be at least 2")
    if shape < 0:
        raise ValueError("shape must be >= 0")
    if not 0.0 <= initial_wear < 1.0:
        raise ValueError("initial_wear must be in [0, 1)")

    t = np.linspace(0.0, 1.0, n_cycles)
    if shape == 0:
        g = t
    else:
        g = np.expm1(shape * t) / np.expm1(shape)  # expm1(x) = exp(x) - 1, accurate for small x
    return initial_wear + (1.0 - initial_wear) * g
