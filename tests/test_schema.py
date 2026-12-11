from lendlens.statements.schema import validate_statement_schema


def test_valid_statement(valid_statement):

    result = validate_statement_schema(valid_statement)

    assert result["is_valid"] is True
    assert result["missing_columns"] == []
    assert result["column_issues"] == []


def test_missing_required_column(valid_statement):

    statement = valid_statement.drop(columns=["balance"])

    result = validate_statement_schema(statement)

    assert result["is_valid"] is False
    assert "balance" in result["missing_columns"]


def test_invalid_transaction_date(valid_statement):

    statement = valid_statement.copy()

    statement.loc[0, "transaction_date"] = "2026-45-99"

    result = validate_statement_schema(statement)

    assert result["is_valid"] is False

    issues = {
        issue["column"]: issue
        for issue in result["column_issues"]
    }

    assert (
        issues["transaction_date"]["invalid_type_or_value_count"]
        == 1
    )