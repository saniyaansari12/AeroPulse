from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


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


def test_fault_page_starts():
    app = AppTest.from_file(str(ROOT / "app" / "pages" / "04_Fault_Detection.py"),
                            default_timeout=30)
    app.run()
    assert not app.exception
