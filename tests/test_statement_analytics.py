import numpy as np
import pandas as pd
import pytest

from lendlens.analytics.statement_analytics import (
    run_statement_analytics,
)


def test_analytics_returns_all_expected_sections(valid_statement):
    result = run_statement_analytics(valid_statement)

    expected_sections = {
        "overview",
        "monthly_cash_flow",
        "daily_activity",
        "top_debits",
        "credit_analysis",
    }

    assert set(result.keys()) == expected_sections


def test_overview_calculates_correct_totals(valid_statement):
    result = run_statement_analytics(valid_statement)
    overview = result["overview"].iloc[0]

    assert overview["total_transactions"] == len(valid_statement)
    assert overview["total_debits"] == pytest.approx(
        valid_statement["debit"].sum()
    )
    assert overview["total_credits"] == pytest.approx(
        valid_statement["credit"].sum()
    )

    expected_net_flow = (
        valid_statement["credit"].sum()
        - valid_statement["debit"].sum()
    )

    assert overview["net_cash_flow"] == pytest.approx(
        expected_net_flow
    )


def test_monthly_transaction_counts_reconcile(valid_statement):
    result = run_statement_analytics(valid_statement)

    monthly = result["monthly_cash_flow"]

    assert monthly["transaction_count"].sum() == len(valid_statement)
    assert np.isclose(
        monthly["total_inflow"].sum(),
        valid_statement["credit"].sum(),
    )
    assert np.isclose(
        monthly["total_outflow"].sum(),
        valid_statement["debit"].sum(),
    )


def test_daily_transaction_counts_reconcile(valid_statement):
    result = run_statement_analytics(valid_statement)

    daily = result["daily_activity"]

    assert daily["transaction_count"].sum() == len(valid_statement)


def test_top_debits_are_sorted_descending(valid_statement):
    result = run_statement_analytics(valid_statement)

    top_debits = result["top_debits"]

    assert top_debits["debit_amount"].is_monotonic_decreasing
    assert (top_debits["debit_amount"] > 0).all()


def test_credit_analysis_reconciles_with_total_credits(valid_statement):
    result = run_statement_analytics(valid_statement)

    credit_analysis = result["credit_analysis"]

    assert np.isclose(
        credit_analysis["total_credit"].sum(),
        valid_statement["credit"].sum(),
    )


def test_missing_required_column_raises_error(valid_statement):
    invalid_statement = valid_statement.drop(
        columns=["reference_number"]
    )

    with pytest.raises(ValueError):
        run_statement_analytics(invalid_statement)


def test_empty_statement_raises_error(valid_statement):
    empty_statement = valid_statement.iloc[0:0].copy()

    with pytest.raises(ValueError):
        run_statement_analytics(empty_statement)


def test_invalid_transaction_date_raises_error(valid_statement):
    invalid_statement = valid_statement.copy()
    invalid_statement.loc[0, "transaction_date"] = "invalid-date"

    with pytest.raises(ValueError):
        run_statement_analytics(invalid_statement)


def test_non_numeric_amount_raises_error(valid_statement):
    invalid_statement = valid_statement.copy()

    # Convert the column to object dtype to allow a string value
    invalid_statement["debit"] = (
        invalid_statement["debit"].astype("object")
    )

    invalid_statement.loc[0, "debit"] = "invalid"

    with pytest.raises(ValueError):
        run_statement_analytics(invalid_statement)


def test_infinite_amount_raises_error(valid_statement):
    invalid_statement = valid_statement.copy()
    invalid_statement.loc[0, "balance"] = np.inf

    with pytest.raises(ValueError):
        run_statement_analytics(invalid_statement)