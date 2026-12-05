from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_simulation_trajectory_uses_real_simulator_columns():
    from aeropulse.simulator import build_engine_trajectory

    frame = build_engine_trajectory(
        engine_id=3,
        scenario="Healthy operation",
        nominal_power=1.0,
        power_variation=0.02,
        life_cycles=60,
    )
    assert len(frame) == 60
    assert set(["engine_id", "cycle", "power_setting", "egt_c", "vib_mms", "source"]) <= set(frame.columns)
    assert set(frame["source"]) == {"simulated"}


def test_main_app_starts():
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=10)
    app.run()
    assert not app.exception
    assert app.title[0].value == "AeroPulse"


def test_nasa_page_handles_missing_dataset_cleanly():
    app = AppTest.from_file(str(ROOT / "app" / "pages" / "05_NASA_CMAPSS.py"),
                            default_timeout=10)
    app.run()
    assert not app.exception


def test_rul_page_starts_with_synthetic_artifact():
    app = AppTest.from_file(str(ROOT / "app" / "pages" / "06_RUL_Prediction.py"),
                            default_timeout=30)
    app.run()
    assert not app.exception


def test_engine_simulation_scenarios_change_real_sensor_trajectories():
    from aeropulse.simulator import build_engine_trajectory

    healthy = build_engine_trajectory(2, "Healthy operation", 1.0, 0.02, 60)
    vibration = build_engine_trajectory(2, "Abnormal vibration", 1.0, 0.02, 60)
    elevated = build_engine_trajectory(2, "Elevated temperature", 1.0, 0.02, 60)

    assert vibration["vib_mms"].iloc[-1] > healthy["vib_mms"].iloc[-1]
    assert elevated["egt_c"].iloc[-1] > healthy["egt_c"].iloc[-1]


def test_engine_simulation_page_starts():
    app = AppTest.from_file(str(ROOT / "app" / "pages" / "03_Engine_Simulation.py"),
                            default_timeout=30)
    app.run()
    assert not app.exception
    labels = [button.label for button in app.button]
    slider_labels = [slider.label for slider in app.slider]
    assert {"Start", "Pause", "Reset"} <= set(labels)
    assert "Animation speed" in slider_labels


def test_fault_page_starts():
    app = AppTest.from_file(str(ROOT / "app" / "pages" / "04_Fault_Detection.py"),
                            default_timeout=30)
    app.run()
    assert not app.exception
    labels = [button.label for button in app.button]
    assert {"Start", "Pause", "Reset", "Inject overheating",
            "Inject excessive vibration", "Inject abnormal pressure"} <= set(labels)
    engine_frames = app.get("iframe")
    assert len(engine_frames) == 1
    engine_document = engine_frames[0].proto.srcdoc
    assert '<svg viewBox="0 0 1180 400"' in engine_document
    assert engine_document.count("transform=\"rotate(") == 12
    assert "LOW / HIGH PRESSURE COMPRESSORS" in engine_document
    assert "COMBUSTION CHAMBER" in engine_document
    assert "TURBINE STAGES" in engine_document
    assert "@keyframes spin" in engine_document


def test_fault_page_displays_injected_detector_severity():
    app = AppTest.from_file(str(ROOT / "app" / "pages" / "04_Fault_Detection.py"),
                            default_timeout=30)
    app.session_state["fd_signature"] = (1, 180)
    app.session_state["fd_cycle"] = 120
    app.session_state["fd_running"] = False
    app.session_state["fd_fault"] = "overheating"
    app.session_state["fd_fault_start"] = 72
    app.run()
    assert not app.exception
    current_severity = next(metric for metric in app.metric
                            if metric.label == "Current severity")
    assert current_severity.value == "CRITICAL"
