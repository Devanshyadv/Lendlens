import pytest

from lendlens.statements.rules import (
    is_one_edit_apart,
    detect_duplicate_references
)


@pytest.mark.parametrize(
    "ref1, ref2, expected",
    [
        ("TXN10001", "TXN10002", True),
        ("TXN10001", "TXN1001", True),
        ("TXN1001", "TXN10001", True),
        ("TXN10001", "TXN20002", False),
        ("TXN10001", "TXN10001", False)
    ]
)
def test_is_one_edit_apart(ref1, ref2, expected):

    result = is_one_edit_apart(ref1, ref2)

    assert result is expected


def test_no_duplicate_references(valid_statement):

    result = detect_duplicate_references(valid_statement)

    assert result["has_duplicates"] is False
    assert result["duplicate_group_count"] == 0


def test_duplicate_references(valid_statement):

    statement = valid_statement.copy()

    # Make the second reference identical to the first
    statement.loc[1, "reference_number"] = "TXN001"

    result = detect_duplicate_references(statement)

    assert result["has_duplicates"] is True
    assert result["duplicate_group_count"] == 1
    assert result["duplicate_row_count"] == 2
    assert result["duplicate_groups"][0]["row_numbers"] == [1, 2]