import pandas as pd
import pytest

from lendlens.statements.review import review_statement


def test_all_eight_rules_execute(valid_statement):
    result = review_statement(
        valid_statement,
        opening_balance=25000.0,
    )

    assert result["summary"]["rules_executed"] == 8
    assert result["review_status"] == "NO_RULES_TRIGGERED"
    assert result["summary"]["review_required"] is False


def test_rule_ids_are_complete(valid_statement):
    result = review_statement(
        valid_statement,
        opening_balance=25000.0,
    )

    assert set(result["rule_results"].keys()) == {
        "ST001", "ST002", "ST003", "ST004",
        "ST005", "ST006", "ST007", "ST008",
    }


def test_duplicate_reference_requires_review(valid_statement):
    duplicate_statement = pd.concat(
        [
            valid_statement,
            valid_statement.iloc[[0]],
        ],
        ignore_index=True,
    )

    result = review_statement(
        duplicate_statement,
        opening_balance=25000.0,
    )

    assert result["rule_findings"]["ST002"] is True
    assert result["review_status"] == "REVIEW_REQUIRED"


def test_wrong_opening_balance_flags_reconciliation(valid_statement):
    result = review_statement(
        valid_statement,
        opening_balance=24000.0,
    )

    assert result["rule_findings"]["ST004"] is True
    assert result["review_status"] == "REVIEW_REQUIRED"


def test_non_dataframe_input_raises_error():
    with pytest.raises(TypeError):
        review_statement(
            [],
            opening_balance=25000.0,
        )