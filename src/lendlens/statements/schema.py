import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "transaction_date",
    "description",
    "debit",
    "credit",
    "balance",
    "reference_number"
]

NUMERIC_COLUMNS = [
    "debit",
    "credit",
    "balance"
]

TEXT_COLUMNS = [
    "description",
    "reference_number"
]

DATE_COLUMN = "transaction_date"


def validate_required_columns(df):
    """Check that all required columns are present."""

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    return missing_columns


def validate_statement_schema(df):
    """
    Validate required columns and data types.

    Does not modify the original DataFrame.
    """

    issues = []

    # ST001: Check required columns
    missing_columns = validate_required_columns(df)

    if missing_columns:
        return {
            "rule_id": "ST001",
            "is_valid": False,
            "missing_columns": missing_columns,
            "column_issues": issues
        }

    # Check transaction dates
    dates = df[DATE_COLUMN]

    parsed_dates = pd.to_datetime(
    df[DATE_COLUMN],
    format="%Y-%m-%d",
    errors="coerce"
   )

    missing_dates = dates.isna()

    invalid_dates = (
        dates.notna()
        & parsed_dates.isna()
    )

    if missing_dates.any() or invalid_dates.any():
        issues.append({
            "column": DATE_COLUMN,
            "missing_count": int(missing_dates.sum()),
            "invalid_type_or_value_count": int(
                invalid_dates.sum()
            )
        })

    # Check numerical columns
    for col in NUMERIC_COLUMNS:

        values = df[col]

        converted = pd.to_numeric(
            values,
            errors="coerce"
        )

        missing_mask = values.isna()

        invalid_mask = (
            values.notna()
            & converted.isna()
        )

        non_finite_mask = (
            converted.notna()
            & ~np.isfinite(
                converted.astype("float64")
            )
        )

        if (
            missing_mask.any()
            or invalid_mask.any()
            or non_finite_mask.any()
        ):
            issues.append({
                "column": col,
                "missing_count": int(
                    missing_mask.sum()
                ),
                "invalid_type_or_value_count": int(
                    invalid_mask.sum()
                ),
                "non_finite_count": int(
                    non_finite_mask.sum()
                )
            })

    # Check text columns
    for col in TEXT_COLUMNS:

        values = df[col]

        missing_mask = (
            values.isna()
            | values.astype("string")
              .str.strip()
              .eq("")
              .fillna(False)
        )

        invalid_type_mask = (
            values.notna()
            & ~values.map(
                lambda value: isinstance(value, str)
            )
        )

        if missing_mask.any() or invalid_type_mask.any():
            issues.append({
                "column": col,
                "missing_or_blank_count": int(
                    missing_mask.sum()
                ),
                "invalid_type_count": int(
                    invalid_type_mask.sum()
                )
            })

    return {
        "rule_id": "ST001",
        "is_valid": len(issues) == 0,
        "missing_columns": [],
        "column_issues": issues
    }