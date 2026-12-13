"""Smoke tests: every dashboard page renders without exceptions."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from src import config

PAGES = ["🏠 Home", "🎯 Predict", "📊 EDA", "🤖 Models", "📈 Results", "💡 Insights"]


def test_all_pages_render() -> None:
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception

    for page in PAGES[1:]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"{page} raised: {[e.message for e in app.exception]}"


def test_prediction_form_scores_a_customer() -> None:
    if not config.MODEL_PATH.exists():
        import pytest

        pytest.skip("Run `python -m src.train` to generate model artifacts.")

    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    app.sidebar.radio[0].set_value("🎯 Predict").run()
    assert app.button, "prediction form button not found"

    app.button[0].click().run()
    assert not app.exception
    labels = [metric.label for metric in app.metric]
    assert "Churn probability" in labels
    assert "Risk band" in labels
