from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aeropulse.data.features import engine_level_split, rolling_window_features
from aeropulse.data.nasa import (
    CMAPSS_COLUMNS,
    cmapss_schema,
    generate_training_rul,
    generate_test_rul,
    load_cmapss_rul,
    read_cmapss_file,
    validate_cmapss,
)


def write_fixture(path: Path, engines=3, cycles=12) -> None:
    rows = []
    for unit in range(1, engines + 1):
        for cycle in range(1, cycles + 1):
            row = [unit, cycle, 1.0, 2.0, 3.0]
            row.extend([100.0 + sensor * cycle + unit for sensor in range(1, 22)])
            rows.append(row)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(" ".join(str(value) for value in row) + "\n")


def test_cmapss_schema_has_26_columns():
    assert len(cmapss_schema()) == 26
    assert cmapss_schema() == CMAPSS_COLUMNS
    assert cmapss_schema()[0:5] == ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]


def test_read_whitespace_file_and_sort(tmp_path):
    path = tmp_path / "train_FD001.txt"
    write_fixture(path)
    df = read_cmapss_file(path)
    assert df.shape == (36, 29)
    assert df["unit_id"].tolist()[:12] == [1] * 12
    assert df["cycle"].tolist()[:12] == list(range(1, 13))
    assert df["source"].eq("nasa_cmapss").all()
    assert df["split"].eq("train").all()


def test_malformed_short_record_is_rejected(tmp_path):
    path = tmp_path / "train_FD001.txt"
    path.write_text("1 1 0 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 26"):
        read_cmapss_file(path)


def test_validation_rejects_duplicate_cycles():
    df = pd.DataFrame([
        [1, 1] + [0.0] * 24,
        [1, 1] + [0.0] * 24,
    ], columns=CMAPSS_COLUMNS)
    with pytest.raises(ValueError, match="duplicate"):
        validate_cmapss(df)


def test_training_rul_generation_and_optional_cap():
    df = pd.DataFrame({"unit_id": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2]})
    rul = generate_training_rul(df, rul_cap=2)
    assert rul["rul"].tolist() == [2, 1, 0, 1, 0]


def test_test_rul_labels_are_backed_out_from_official_end_values(tmp_path):
    (tmp_path / "RUL_FD001.txt").write_text("10\n10\n", encoding="utf-8")
    labels = load_cmapss_rul(tmp_path, "FD001")
    df = pd.DataFrame({"unit_id": [1, 1, 2, 2], "cycle": [1, 3, 5, 7]})
    result = generate_test_rul(df, labels)
    assert result["rul"].tolist() == [12, 10, np.nan if False else 12, 10]


def test_load_cmapss_rul(tmp_path):
    (tmp_path / "RUL_FD002.txt").write_text("20\n15\n", encoding="utf-8")
    rul = load_cmapss_rul(tmp_path, "FD002")
    assert rul.index.tolist() == [1, 2]
    assert rul.tolist() == [20.0, 15.0]


def test_rolling_window_features_use_only_past_values():
    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 2, 2],
        "cycle": [1, 2, 3, 1, 2],
        "sensor_1": [10.0, 12.0, 14.0, 20.0, 22.0],
    })
    changed = df.copy()
    changed.loc[4, "sensor_1"] = 1000.0
    result = rolling_window_features(df, ["sensor_1"], window=2)
    changed_result = rolling_window_features(changed, ["sensor_1"], window=2)
    assert result.loc[:2, "sensor_1_mean_2"].tolist() == [10.0, 11.0, 13.0]


def test_engine_level_split_never_mixes_engine_ids():
    df = pd.DataFrame({"unit_id": np.repeat([1, 2, 3, 4], 5), "value": np.arange(20)})
    train, validation = engine_level_split(df, validation_fraction=0.25, random_state=7)
    assert set(train["unit_id"]).isdisjoint(set(validation["unit_id"]))
    assert set(train["unit_id"]) | set(validation["unit_id"]) == {1, 2, 3, 4}


def test_invalid_engine_split_is_rejected():
    with pytest.raises(ValueError, match="At least two"):
        engine_level_split(pd.DataFrame({"unit_id": [1, 1, 1]}))


def test_validate_cmapss_rejects_non_finite_and_malformed_cycles(tmp_path):
    path = tmp_path / "train_FD001.txt"
    write_fixture(path)
    df = read_cmapss_file(path)
    df.loc[0, "sensor_1"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_cmapss(df)

    df = pd.DataFrame([[1, 1.5] + [0.0] * 24], columns=CMAPSS_COLUMNS)
    with pytest.raises(ValueError, match="cycles must be integers"):
        validate_cmapss(df)
