import pandas as pd

from lendlens.statements.rules import (
    detect_near_duplicate_references,
    check_balance_roll_forward,
    detect_invalid_debit_credit,
    detect_unusual_transaction_velocity,
    detect_unusually_large_debits,
    detect_recurring_credit_candidates,
)


# ST003: Near-duplicate references

def test_near_duplicate_references(valid_statement):

    statement = valid_statement.copy()

    new_row = statement.iloc[[0]].copy()
    new_row.loc[new_row.index[0], "reference_number"] = "TXN00A"

    statement = pd.concat(
        [statement, new_row],
        ignore_index=True
    )

    result = detect_near_duplicate_references(statement)

    assert result["has_candidates"] is True
    assert result["candidate_pair_count"] == 1


# ST004: Balance reconciliation

def test_valid_balance_reconciliation(valid_statement):

    result = check_balance_roll_forward(
        valid_statement,
        opening_balance=25000.0
    )

    assert result["is_valid"] is True
    assert result["mismatch_count"] == 0


def test_balance_mismatch(valid_statement):

    statement = valid_statement.copy()

    statement.loc[1, "balance"] += 100

    result = check_balance_roll_forward(
        statement,
        opening_balance=25000.0
    )

    assert result["is_valid"] is False
    assert result["mismatch_count"] == 1
    assert result["mismatches"][0]["difference"] == 100.0


# ST005: Debit and credit validation

def test_valid_debit_credit(valid_statement):

    result = detect_invalid_debit_credit(valid_statement)

    assert result["is_valid"] is True
    assert result["invalid_transaction_count"] == 0


def test_conflicting_debit_credit(valid_statement):

    statement = valid_statement.copy()

    statement.loc[0, "debit"] = 100.0

    result = detect_invalid_debit_credit(statement)

    assert result["is_valid"] is False
    assert result["invalid_transaction_count"] == 1

    assert (
        "BOTH_DEBIT_AND_CREDIT_POSITIVE"
        in result["flagged_transactions"][0]["issues"]
    )


# ST006: Transaction velocity

def test_transaction_velocity_at_threshold(valid_statement):

    statement = pd.concat(
        [valid_statement.iloc[[0]]] * 5,
        ignore_index=True
    )

    result = detect_unusual_transaction_velocity(
        statement,
        max_transactions_per_day=5
    )

    assert result["has_unusual_velocity"] is False


def test_transaction_velocity_above_threshold(valid_statement):

    statement = pd.concat(
        [valid_statement.iloc[[0]]] * 6,
        ignore_index=True
    )

    result = detect_unusual_transaction_velocity(
        statement,
        max_transactions_per_day=5
    )

    assert result["has_unusual_velocity"] is True
    assert result["flagged_transaction_count"] == 6


# ST007: Large debit detection

def test_debit_at_threshold_not_flagged(valid_statement):

    statement = valid_statement.copy()

    statement.loc[1, "debit"] = 15000.0

    result = detect_unusually_large_debits(
        statement,
        debit_threshold=15000.0
    )

    assert result["candidate_count"] == 0


def test_large_debit_flagged(valid_statement):

    statement = valid_statement.copy()

    statement.loc[1, "debit"] = 15000.01

    result = detect_unusually_large_debits(
        statement,
        debit_threshold=15000.0
    )

    assert result["candidate_count"] == 1
    assert result["candidates"][0]["debit_amount"] == 15000.01


# ST008: Recurring credit detection

def test_two_credits_not_enough_for_recurring_pattern():

    statement = pd.DataFrame({
        "transaction_date": [
            "2026-01-01",
            "2026-02-01"
        ],
        "description": [
            "Monthly Salary",
            "Monthly Salary"
        ],
        "credit": [
            50000.0,
            50000.0
        ]
    })

    result = detect_recurring_credit_candidates(statement)

    assert result["has_candidates"] is False
    assert result["candidate_group_count"] == 0


def test_recurring_credits_detected():

    statement = pd.DataFrame({
        "transaction_date": [
            "2026-01-01",
            "2026-02-01",
            "2026-03-01"
        ],
        "description": [
            "Monthly Salary",
            "Monthly Salary",
            "Monthly Salary"
        ],
        "credit": [
            50000.0,
            50200.0,
            49800.0
        ]
    })

    result = detect_recurring_credit_candidates(statement)

    assert result["has_candidates"] is True
    assert result["candidate_group_count"] == 1
    assert result["candidates"][0]["occurrences"] == 3