from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"


def open_app():
    return AppTest.from_file(
        str(APP_PATH),
        default_timeout=30,
    ).run()


def test_app_starts_without_exception():
    app = open_app()

    assert len(app.exception) == 0


def test_bank_statement_review_page_loads():
    app = open_app()

    app.radio[0].set_value(
        "Bank Statement Review"
    ).run()

    assert len(app.exception) == 0


def test_financial_analytics_page_loads():
    app = open_app()

    app.radio[0].set_value(
        "Financial Analytics"
    ).run()

    assert len(app.exception) == 0


def test_credit_risk_page_loads():
    app = open_app()

    app.radio[0].set_value(
        "Credit Risk Analysis"
    ).run()

    assert len(app.exception) == 0