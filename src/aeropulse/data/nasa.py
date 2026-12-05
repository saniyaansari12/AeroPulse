"""NASA C-MAPSS FD001-FD004 data loading and validation."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

CMAPSS_SUBSETS = ("FD001", "FD002", "FD003", "FD004")

CMAPSS_COLUMNS = [
    "unit_id", "cycle",
    "setting_1", "setting_2", "setting_3",
    *[f"sensor_{number}" for number in range(1, 22)],
]


def cmapss_schema() -> list[str]:
    """Return the canonical 26-column C-MAPSS schema."""
    return list(CMAPSS_COLUMNS)


def read_cmapss_file(path: str | Path) -> pd.DataFrame:
    """Read one whitespace-separated C-MAPSS .txt file safely."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"C-MAPSS file not found: {path}")

    frame = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        on_bad_lines="skip",
        engine="python",
        dtype=str,
    )
    if frame.empty:
        raise ValueError(f"C-MAPSS file is empty: {path}")

    if frame.shape[1] < 26:
        raise ValueError(
            f"C-MAPSS file {path.name} has {frame.shape[1]} columns; expected 26"
        )
    if frame.shape[1] > 26:
        frame = frame.iloc[:, :26]

    frame.columns = CMAPSS_COLUMNS
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=["unit_id", "cycle"]).copy()

    unit_ids = frame["unit_id"].to_numpy(dtype=float)
    cycles = frame["cycle"].to_numpy(dtype=float)
    integer_ids = np.isfinite(unit_ids) & np.equal(unit_ids, np.floor(unit_ids))
    integer_cycles = np.isfinite(cycles) & np.equal(cycles, np.floor(cycles))
    frame = frame.loc[integer_ids & integer_cycles].copy()

    if frame.empty:
        raise ValueError(f"C-MAPSS file contains no valid records: {path}")

    frame["unit_id"] = frame["unit_id"].astype("int64")
    frame["cycle"] = frame["cycle"].astype("int64")

    validate_cmapss(frame)
    frame = frame.sort_values(["unit_id", "cycle"], kind="stable").reset_index(drop=True)
    frame["source"] = "nasa_cmapss"
    frame["subset"] = path.stem.lower()
    if "train" in path.stem.lower():
        frame["split"] = "train"
    elif "test" in path.stem.lower():
        frame["split"] = "test"
    else:
        frame["split"] = "unknown"
    return frame


def validate_cmapss(df: pd.DataFrame) -> None:
    """Validate canonical C-MAPSS columns, IDs, cycles, and values."""
    missing = [column for column in ("unit_id", "cycle", *CMAPSS_COLUMNS[2:]) if column not in df.columns]
    if missing:
        raise ValueError(f"Missing C-MAPSS columns: {missing}")
    if df.empty:
        raise ValueError("C-MAPSS table is empty")

    numeric = df[["unit_id", "cycle", *CMAPSS_COLUMNS[2:]]]
    if numeric.isna().any().any():
        raise ValueError("C-MAPSS table contains missing numeric values")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("C-MAPSS table contains non-finite numeric values")
    if (df["unit_id"] <= 0).any():
        raise ValueError("C-MAPSS engine unit IDs must be positive")
    if (df["cycle"] <= 0).any():
        raise ValueError("C-MAPSS cycles must be positive")
    if not np.equal(df["unit_id"].to_numpy(dtype=float),
                    np.floor(df["unit_id"].to_numpy(dtype=float))).all():
        raise ValueError("C-MAPSS engine unit IDs must be integers")
    if not np.equal(df["cycle"].to_numpy(dtype=float),
                    np.floor(df["cycle"].to_numpy(dtype=float))).all():
        raise ValueError("C-MAPSS cycles must be integers")

    for unit_id, engine in df.groupby("unit_id", sort=False):
        cycles = engine["cycle"].to_numpy()
        if len(cycles) != len(set(cycles)):
            raise ValueError(f"C-MAPSS engine {unit_id} has duplicate cycles")
        if not pd.Series(cycles).sort_values().diff().dropna().eq(1).all():
            raise ValueError(f"C-MAPSS engine {unit_id} cycles are not consecutive")


def find_cmapss_file(raw_dir: str | Path, subset: str, split: str) -> Path:
    """Resolve a canonical C-MAPSS filename in a raw-data directory."""
    subset = subset.upper()
    split = split.lower()
    if subset not in CMAPSS_SUBSETS:
        raise ValueError(f"Unknown C-MAPSS subset {subset}; choose from {CMAPSS_SUBSETS}")
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")

    raw_dir = Path(raw_dir)
    candidates = [
        raw_dir / f"{split.upper()}_{subset}.txt",
        raw_dir / f"{split.lower()}_{subset}.txt",
        raw_dir / subset / f"{split.upper()}_{subset}.txt",
        raw_dir / subset / f"{split.lower()}_{subset}.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Missing C-MAPSS file. Place {split.upper()}_{subset}.txt in {raw_dir}"
    )


def load_cmapss(raw_dir: str | Path, subset: str = "FD001", split: str = "train") -> pd.DataFrame:
    """Load and validate one C-MAPSS training or test file."""
    return read_cmapss_file(find_cmapss_file(raw_dir, subset, split))


def load_cmapss_rul(raw_dir: str | Path, subset: str = "FD001") -> pd.Series:
    """Load official test RUL labels keyed by engine unit ID."""
    subset = subset.upper()
    if subset not in CMAPSS_SUBSETS:
        raise ValueError(f"Unknown C-MAPSS subset {subset}; choose from {CMAPSS_SUBSETS}")

    raw_dir = Path(raw_dir)
    candidates = [
        raw_dir / f"RUL_{subset}.txt",
        raw_dir / subset / f"RUL_{subset}.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            values = pd.read_csv(candidate, sep=r"\s+", header=None)
            values = values.iloc[:, 0].dropna()
            if values.empty:
                break
            if (values < 0).any():
                raise ValueError("C-MAPSS RUL labels must be non-negative")
            return pd.Series(values.astype("float64").to_numpy(),
                             index=pd.Index(range(1, len(values) + 1), name="unit_id"),
                             name="rul")
    raise FileNotFoundError(
        f"Missing RUL file. Place RUL_{subset}.txt in {raw_dir}"
    )


def generate_training_rul(df: pd.DataFrame, rul_cap: int | None = 125) -> pd.DataFrame:
    """Generate run-to-failure RUL labels from the maximum cycle of each engine."""
    required = {"unit_id", "cycle"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for RUL labels: {sorted(missing)}")

    out = df.copy()
    max_cycles = out.groupby("unit_id")["cycle"].transform("max")
    out["rul"] = max_cycles - out["cycle"]
    if rul_cap is not None:
        if rul_cap < 1:
            raise ValueError("rul_cap must be positive")
        out["rul"] = out["rul"].clip(upper=rul_cap)
    return out


def generate_test_rul(df: pd.DataFrame, rul_labels: pd.Series,
                      rul_cap: int | None = None) -> pd.DataFrame:
    """Extrapolate official end-of-test RUL labels backward through test trajectories."""
    out = df.copy()
    required = {"unit_id", "cycle"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Missing columns for test RUL labels: {sorted(missing)}")

    final_cycles = out.groupby("unit_id")["cycle"].transform("max")
    engine_labels = out["unit_id"].map(rul_labels)
    if engine_labels.isna().any():
        missing_ids = sorted(out.loc[engine_labels.isna(), "unit_id"].unique().tolist())
        raise ValueError(f"Missing RUL labels for test engines: {missing_ids}")
    out["rul"] = engine_labels + final_cycles - out["cycle"]
    out["rul"] = out["rul"].clip(lower=0)
    if rul_cap is not None:
        if rul_cap < 1:
            raise ValueError("rul_cap must be positive")
        out["rul"] = out["rul"].clip(upper=rul_cap)
    return out
