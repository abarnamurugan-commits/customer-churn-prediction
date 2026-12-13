"""Smoke tests: every dashboard page renders without exceptions."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from src import config

PAGES = [
    "app_pages/home.py",
    "app_pages/predict.py",
    "app_pages/eda.py",
    "app_pages/models.py",
    "app_pages/results.py",
    "app_pages/insights.py",
]


def make_app() -> AppTest:
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=180)
    app.run()
    return app


def test_entrypoint_renders() -> None:
    app = make_app()
    assert not app.exception, [exc.message for exc in app.exception]


def test_all_pages_render() -> None:
    app = make_app()
    for page in PAGES:
        app.switch_page(page).run()
        assert not app.exception, f"{page} raised: {[e.message for e in app.exception]}"


def test_prediction_form_scores_a_customer() -> None:
    if not config.MODEL_PATH.exists():
        import pytest

        pytest.skip("Run `python -m src.train` to generate model artifacts.")

    app = make_app()
    app.switch_page("app_pages/predict.py").run()
    assert app.button, "prediction form button not found"

    app.button[0].click().run()
    assert not app.exception, [exc.message for exc in app.exception]
    labels = [metric.label for metric in app.metric]
    assert "Churn probability" in labels
    assert "Risk band" in labels
