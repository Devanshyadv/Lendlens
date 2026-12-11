import pandas as pd
import numpy as np
import pandas as pd


def detect_duplicate_references(df):

    if "reference_number" not in df.columns:
        return {
            "rule_id": "ST002",
            "has_duplicates": False,
            "error": "Missing reference_number column",
            "duplicate_groups": []
        }

    # Create a working DataFrame
    work = pd.DataFrame({
        "reference_number": df["reference_number"].astype("string"),
        "row_number": range(1, len(df) + 1)
    })

    # Ignore missing and blank references.
    # ST001 is responsible for reporting those.
    non_blank = (
        work["reference_number"].notna()
        & work["reference_number"].str.strip().ne("")
    )

    valid_refs = work.loc[non_blank].copy()

    # Identify every row belonging to a duplicate group
    duplicate_mask = valid_refs["reference_number"].duplicated(
        keep=False
    )

    duplicate_rows = valid_refs.loc[duplicate_mask]

    # Build details for each duplicate reference
    duplicate_groups = []

    for reference, group in duplicate_rows.groupby(
        "reference_number",
        sort=False
    ):

        duplicate_groups.append({
            "reference_number": reference,
            "occurrences": len(group),
            "row_numbers": group["row_number"].tolist()
        })

    # Number of extra occurrences beyond the first
    extra_duplicates = int(
        valid_refs["reference_number"].duplicated(
            keep="first"
        ).sum()
    )

    return {
        "rule_id": "ST002",
        "has_duplicates": len(duplicate_groups) > 0,
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_row_count": len(duplicate_rows),
        "extra_duplicate_count": extra_duplicates,
        "duplicate_groups": duplicate_groups
    }

def is_one_edit_apart(ref1, ref2):
    """
    Return True if two strings differ by exactly one
    insertion, deletion, or substitution.
    """

    if ref1 == ref2:
        return False

    if abs(len(ref1) - len(ref2)) > 1:
        return False

    # Case 1: Same length - check for one substitution
    if len(ref1) == len(ref2):

        differences = sum(
            char1 != char2
            for char1, char2 in zip(ref1, ref2)
        )

        return differences == 1

    # Case 2: Different lengths - check one insertion/deletion
    shorter, longer = sorted([ref1, ref2], key=len)

    i = 0
    j = 0
    edits = 0

    while i < len(shorter) and j < len(longer):

        if shorter[i] == longer[j]:
            i += 1
            j += 1

        else:
            edits += 1
            j += 1

        if edits > 1:
            return False

    # Account for an extra character at the end
    if j < len(longer):
        edits += 1

    return edits == 1


def detect_near_duplicate_references(df):

    required_columns = [
        "transaction_date",
        "description",
        "debit",
        "credit",
        "reference_number"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        return {
            "rule_id": "ST003",
            "has_candidates": False,
            "missing_columns": missing_columns,
            "candidate_pair_count": 0,
            "candidates": []
        }

    # Work on a copy. Never modify the original statement.
    work = df[required_columns].copy().reset_index(drop=True)

    # Preserve original row numbers for reporting
    work["row_number"] = range(1, len(work) + 1)

    # Normalize reference numbers
    work["reference_normalized"] = (
        work["reference_number"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    # Normalize transaction descriptions
    work["description_normalized"] = (
        work["description"]
        .astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
    )

    # Normalize dates and amounts
    work["date_normalized"] = pd.to_datetime(
        work["transaction_date"],
        format="%Y-%m-%d",
        errors="coerce"
    )

    work["debit_normalized"] = pd.to_numeric(
        work["debit"],
        errors="coerce"
    ).round(2)

    work["credit_normalized"] = pd.to_numeric(
        work["credit"],
        errors="coerce"
    ).round(2)

    # Remove incomplete records from near-duplicate comparison
    valid_rows = work[
        work["reference_normalized"].notna()
        & work["reference_normalized"].ne("")
        & work["description_normalized"].notna()
        & work["description_normalized"].ne("")
        & work["date_normalized"].notna()
        & work["debit_normalized"].notna()
        & work["credit_normalized"].notna()
    ].copy()

    # Group by transaction details first.
    # This avoids comparing every transaction with every other transaction.
    grouping_columns = [
        "date_normalized",
        "description_normalized",
        "debit_normalized",
        "credit_normalized"
    ]

    candidate_pairs = []

    for _, group in valid_rows.groupby(
        grouping_columns,
        sort=False
    ):

        # Compare reference numbers within matching transaction groups
        for i in range(len(group)):

            for j in range(i + 1, len(group)):

                first = group.iloc[i]
                second = group.iloc[j]

                ref1 = str(first["reference_normalized"])
                ref2 = str(second["reference_normalized"])

                # Exact duplicates belong to ST002
                if ref1 == ref2:
                    continue

                # Check for exactly one character edit
                if is_one_edit_apart(ref1, ref2):

                    candidate_pairs.append({
                        "row_number_1": int(first["row_number"]),
                        "row_number_2": int(second["row_number"]),
                        "reference_number_1": str(
                            first["reference_number"]
                        ),
                        "reference_number_2": str(
                            second["reference_number"]
                        ),
                        "transaction_date": (
                            first["date_normalized"].strftime("%Y-%m-%d")
                        ),
                        "description": str(first["description"]),
                        "debit": float(first["debit_normalized"]),
                        "credit": float(first["credit_normalized"]),
                        "reason": (
                            "References differ by one character, "
                            "while date, description, debit and credit match."
                        )
                    })

    return {
        "rule_id": "ST003",
        "has_candidates": len(candidate_pairs) > 0,
        "candidate_pair_count": len(candidate_pairs),
        "candidates": candidate_pairs
    }

import numpy as np
import pandas as pd


def check_balance_roll_forward(
    df,
    opening_balance,
    tolerance=0.01
):
    """
    Check whether transaction balances follow:

    Expected Balance = Previous Balance + Credit - Debit

    The input DataFrame must already be in statement order.
    """

    required_columns = ["debit", "credit", "balance"]

    # 1. Check required columns
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        return {
            "rule_id": "ST004",
            "is_valid": False,
            "error": "Missing required columns",
            "missing_columns": missing_columns,
            "mismatch_count": 0,
            "mismatches": []
        }

    # 2. Validate opening balance and tolerance
    try:
        opening_balance = float(opening_balance)
        tolerance = float(tolerance)
    except (TypeError, ValueError):
        return {
            "rule_id": "ST004",
            "is_valid": False,
            "error": "Opening balance and tolerance must be numeric",
            "mismatch_count": 0,
            "mismatches": []
        }

    if (
        not np.isfinite(opening_balance)
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        return {
            "rule_id": "ST004",
            "is_valid": False,
            "error": "Invalid opening balance or tolerance",
            "mismatch_count": 0,
            "mismatches": []
        }

    if df.empty:
        return {
            "rule_id": "ST004",
            "is_valid": False,
            "error": "Statement contains no transactions",
            "mismatch_count": 0,
            "mismatches": []
        }

    # 3. Convert financial columns into numeric arrays
    numeric_data = {}
    input_issues = []

    for col in required_columns:

        values = pd.to_numeric(
            df[col],
            errors="coerce"
        ).to_numpy(dtype=float, na_value=np.nan)

        invalid_positions = np.flatnonzero(
            ~np.isfinite(values)
        )

        if len(invalid_positions) > 0:
            input_issues.append({
                "column": col,
                "invalid_row_numbers": (
                    invalid_positions + 1
                ).tolist()
            })

        numeric_data[col] = values

    # Stop reconciliation if financial values are invalid
    if input_issues:
        return {
            "rule_id": "ST004",
            "is_valid": False,
            "error": "Invalid or missing financial values",
            "input_issues": input_issues,
            "mismatch_count": 0,
            "mismatches": []
        }

    # 4. Calculate expected balances
    previous_balance = opening_balance
    mismatches = []

    for i in range(len(df)):

        debit = numeric_data["debit"][i]
        credit = numeric_data["credit"][i]
        actual_balance = numeric_data["balance"][i]

        expected_balance = round(
            previous_balance + credit - debit,
            2
        )

        difference = round(
            actual_balance - expected_balance,
            2
        )

        # 5. Flag balance mismatches
        if abs(difference) > tolerance + 1e-9:

            mismatches.append({
                "row_number": i + 1,
                "previous_balance": round(previous_balance, 2),
                "debit": round(debit, 2),
                "credit": round(credit, 2),
                "expected_balance": expected_balance,
                "actual_balance": round(actual_balance, 2),
                "difference": difference
            })

        # Move to the next transaction using recorded balance
        previous_balance = actual_balance

    # 6. Return final result
    return {
        "rule_id": "ST004",
        "is_valid": len(mismatches) == 0,
        "opening_balance": opening_balance,
        "tolerance": tolerance,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches
    }

def detect_invalid_debit_credit(df):

    required_columns = ["debit", "credit"]

    # 1. Check required columns
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        return {
            "rule_id": "ST005",
            "is_valid": False,
            "error": "Missing required columns",
            "missing_columns": missing_columns,
            "invalid_transaction_count": 0,
            "issue_count": 0,
            "flagged_transactions": []
        }

    # 2. Convert values to numeric where possible
    debit_numeric = pd.to_numeric(
        df["debit"],
        errors="coerce"
    )

    credit_numeric = pd.to_numeric(
        df["credit"],
        errors="coerce"
    )

    flagged_transactions = []

    # 3. Check every transaction
    for i in range(len(df)):

        raw_debit = df["debit"].iloc[i]
        raw_credit = df["credit"].iloc[i]

        debit = debit_numeric.iloc[i]
        credit = credit_numeric.iloc[i]

        issues = []

        # Check debit
        if pd.isna(raw_debit) or (
            isinstance(raw_debit, str) and not raw_debit.strip()
        ):
            issues.append("MISSING_DEBIT")

        elif pd.isna(debit):
            issues.append("NON_NUMERIC_DEBIT")

        elif not np.isfinite(float(debit)):
            issues.append("NON_FINITE_DEBIT")

        # Check credit
        if pd.isna(raw_credit) or (
            isinstance(raw_credit, str) and not raw_credit.strip()
        ):
            issues.append("MISSING_CREDIT")

        elif pd.isna(credit):
            issues.append("NON_NUMERIC_CREDIT")

        elif not np.isfinite(float(credit)):
            issues.append("NON_FINITE_CREDIT")

        # Check business rules only if both values are valid
        values_are_valid = (
            not pd.isna(debit)
            and not pd.isna(credit)
            and np.isfinite(float(debit))
            and np.isfinite(float(credit))
        )

        if values_are_valid:

            if debit < 0:
                issues.append("NEGATIVE_DEBIT")

            if credit < 0:
                issues.append("NEGATIVE_CREDIT")

            if debit > 0 and credit > 0:
                issues.append("BOTH_DEBIT_AND_CREDIT_POSITIVE")

            elif debit == 0 and credit == 0:
                issues.append("BOTH_DEBIT_AND_CREDIT_ZERO")

        # 4. Record transactions that have issues
        if issues:

            flagged_transactions.append({
                "row_number": i + 1,
                "debit": str(raw_debit),
                "credit": str(raw_credit),
                "issues": issues
            })

    # 5. Calculate summary
    issue_count = sum(
        len(transaction["issues"])
        for transaction in flagged_transactions
    )

    return {
        "rule_id": "ST005",
        "is_valid": len(flagged_transactions) == 0,
        "invalid_transaction_count": len(flagged_transactions),
        "issue_count": issue_count,
        "flagged_transactions": flagged_transactions
    }
def detect_unusual_transaction_velocity(
    df,
    max_transactions_per_day=5
):
    """
    Detect unusually high transaction counts per calendar day.

    A day is flagged when its transaction count exceeds
    max_transactions_per_day.
    """

    # 1. Check required columns
    if "transaction_date" not in df.columns:
        return {
            "rule_id": "ST006",
            "has_unusual_velocity": False,
            "error": "Missing transaction_date column",
            "flagged_days": []
        }

    # 2. Validate threshold
    if (
        not isinstance(max_transactions_per_day, int)
        or isinstance(max_transactions_per_day, bool)
        or max_transactions_per_day < 1
    ):
        return {
            "rule_id": "ST006",
            "has_unusual_velocity": False,
            "error": "Threshold must be a positive integer",
            "flagged_days": []
        }

    # 3. Create a working DataFrame
    work = pd.DataFrame({
        "transaction_date": pd.to_datetime(
            df["transaction_date"],
            format="%Y-%m-%d",
            errors="coerce"
        ),
        "row_number": range(1, len(df) + 1)
    })

    # 4. Exclude invalid dates
    valid_rows = work[
        work["transaction_date"].notna()
    ].copy()

    invalid_date_count = int(
        work["transaction_date"].isna().sum()
    )

    # 5. Group transactions by date
    flagged_days = []

    for transaction_date, group in valid_rows.groupby(
        valid_rows["transaction_date"].dt.date,
        sort=True
    ):

        transaction_count = len(group)

        # 6. Flag days exceeding the threshold
        if transaction_count > max_transactions_per_day:

            flagged_days.append({
                "transaction_date": str(transaction_date),
                "transaction_count": transaction_count,
                "row_numbers": group["row_number"].tolist(),
                "reason": (
                    "Daily transaction count exceeds "
                    "the configured threshold."
                )
            })

    # 7. Calculate summary
    flagged_transaction_count = sum(
        day["transaction_count"]
        for day in flagged_days
    )

    return {
        "rule_id": "ST006",
        "has_unusual_velocity": len(flagged_days) > 0,
        "max_transactions_per_day": max_transactions_per_day,
        "flagged_day_count": len(flagged_days),
        "flagged_transaction_count": flagged_transaction_count,
        "invalid_date_count": invalid_date_count,
        "flagged_days": flagged_days
    }

def detect_unusually_large_debits(
    df,
    debit_threshold=15000.0
):
    """
    Identify debit transactions exceeding a configured threshold.

    This rule identifies candidates for manual review.
    It does not establish fraud.
    """

    # 1. Check required column
    if "debit" not in df.columns:
        return {
            "rule_id": "ST007",
            "has_candidates": False,
            "error": "Missing debit column",
            "candidate_count": 0,
            "candidates": []
        }

    # 2. Validate threshold
    try:
        debit_threshold = float(debit_threshold)
    except (TypeError, ValueError):
        return {
            "rule_id": "ST007",
            "has_candidates": False,
            "error": "Debit threshold must be numeric",
            "candidate_count": 0,
            "candidates": []
        }

    if (
        not np.isfinite(debit_threshold)
        or debit_threshold <= 0
    ):
        return {
            "rule_id": "ST007",
            "has_candidates": False,
            "error": "Debit threshold must be a positive finite number",
            "candidate_count": 0,
            "candidates": []
        }

    # 3. Convert debit values to numeric
    debit_numeric = pd.to_numeric(
        df["debit"],
        errors="coerce"
    )

    # 4. Identify finite values
    finite_mask = pd.Series(
        np.isfinite(
            debit_numeric.to_numpy(
                dtype=float,
                na_value=np.nan
            )
        ),
        index=df.index
    )

    # 5. Identify unusually large debit transactions
    large_debit_mask = (
        finite_mask
        & (debit_numeric > debit_threshold)
    )

    candidate_positions = np.flatnonzero(
        large_debit_mask.to_numpy()
    )

    candidates = []

    # 6. Collect transaction details
    for position in candidate_positions:

        row = df.iloc[position]

        candidate = {
            "row_number": position + 1,
            "debit_amount": round(
                float(debit_numeric.iloc[position]), 2
            ),
            "threshold": debit_threshold,
            "excess_amount": round(
                float(debit_numeric.iloc[position])
                - debit_threshold,
                2
            )
        }

        # Include useful transaction details when available
        if "transaction_date" in df.columns:
            candidate["transaction_date"] = str(
                row["transaction_date"]
            )

        if "description" in df.columns:
            candidate["description"] = str(
                row["description"]
            )

        if "reference_number" in df.columns:
            candidate["reference_number"] = str(
                row["reference_number"]
            )

        candidates.append(candidate)

    # 7. Identify debit values that could not be evaluated
    invalid_debit_rows = (
        np.flatnonzero(~finite_mask.to_numpy()) + 1
    ).tolist()

    return {
        "rule_id": "ST007",
        "has_candidates": len(candidates) > 0,
        "debit_threshold": debit_threshold,
        "candidate_count": len(candidates),
        "invalid_debit_rows": invalid_debit_rows,
        "candidates": candidates
    }

def detect_recurring_credit_candidates(
    df,
    min_occurrences=3,
    min_interval_days=25,
    max_interval_days=35,
    amount_tolerance_pct=5.0
):
    """
    Detect monthly-like recurring credit patterns.

    Conditions:
    1. At least min_occurrences transactions.
    2. Same normalized description.
    3. Consecutive transaction dates within the interval range.
    4. Credit amount spread within the configured percentage.

    Results are candidates for review, not confirmed income.
    """

    # 1. Check required columns
    required_columns = [
        "transaction_date",
        "description",
        "credit"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        return {
            "rule_id": "ST008",
            "has_candidates": False,
            "error": "Missing required columns",
            "missing_columns": missing_columns,
            "candidate_group_count": 0,
            "candidates": []
        }

    # 2. Validate configuration
    valid_configuration = (
        isinstance(min_occurrences, int)
        and not isinstance(min_occurrences, bool)
        and min_occurrences >= 2
        and isinstance(min_interval_days, int)
        and not isinstance(min_interval_days, bool)
        and isinstance(max_interval_days, int)
        and not isinstance(max_interval_days, bool)
        and min_interval_days >= 1
        and max_interval_days >= min_interval_days
    )

    try:
        amount_tolerance_pct = float(amount_tolerance_pct)
    except (TypeError, ValueError):
        amount_tolerance_pct = np.nan

    if (
        not valid_configuration
        or not np.isfinite(amount_tolerance_pct)
        or amount_tolerance_pct < 0
    ):
        return {
            "rule_id": "ST008",
            "has_candidates": False,
            "error": "Invalid rule configuration",
            "candidate_group_count": 0,
            "candidates": []
        }

    # 3. Create a working copy
    source = df[required_columns].reset_index(drop=True).copy()

    work = pd.DataFrame({
        "row_number": np.arange(1, len(source) + 1),

        "transaction_date": pd.to_datetime(
            source["transaction_date"],
            format="%Y-%m-%d",
            errors="coerce"
        ),

        "description": source["description"],

        "credit": pd.to_numeric(
            source["credit"],
            errors="coerce"
        )
    })

    # 4. Normalize descriptions
    work["description_normalized"] = (
        work["description"]
        .astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
    )

    # 5. Check invalid dates and credit values
    invalid_date_count = int(
        work["transaction_date"].isna().sum()
    )

    finite_credit_mask = np.isfinite(
        work["credit"].to_numpy(
            dtype=float,
            na_value=np.nan
        )
    )

    invalid_credit_count = int(
        (~finite_credit_mask).sum()
    )

    # 6. Keep only valid positive credit transactions
    valid_mask = (
        work["transaction_date"].notna()
        & work["description_normalized"].notna()
        & work["description_normalized"].ne("")
        & finite_credit_mask
        & (work["credit"] > 0)
    )

    valid_rows = work.loc[valid_mask].copy()

    # 7. Group transactions by normalized description
    candidate_groups = []

    for _, group in valid_rows.groupby(
        "description_normalized",
        sort=False
    ):

        group = group.sort_values(
            "transaction_date"
        )

        current_sequence = []

        for record in group.to_dict("records"):

            if not current_sequence:
                current_sequence = [record]
                continue

            previous_record = current_sequence[-1]

            # Calculate gap between consecutive transactions
            interval_days = (
                record["transaction_date"]
                - previous_record["transaction_date"]
            ).days

            proposed_amounts = [
                item["credit"]
                for item in current_sequence
            ] + [record["credit"]]

            median_amount = float(
                np.median(proposed_amounts)
            )

            amount_spread_pct = (
                (
                    max(proposed_amounts)
                    - min(proposed_amounts)
                )
                / median_amount
            ) * 100

            # Check monthly-like cadence and amount consistency
            valid_interval = (
                min_interval_days
                <= interval_days
                <= max_interval_days
            )

            similar_amounts = (
                amount_spread_pct
                <= amount_tolerance_pct
            )

            if valid_interval and similar_amounts:

                current_sequence.append(record)

            else:

                # Save the previous sequence if it qualifies
                if len(current_sequence) >= min_occurrences:
                    candidate_groups.append(
                        current_sequence
                    )

                # Start a new sequence
                current_sequence = [record]

        # Check the final sequence
        if len(current_sequence) >= min_occurrences:
            candidate_groups.append(current_sequence)

    # 8. Build candidate reports
    candidates = []

    for sequence in candidate_groups:

        amounts = [
            item["credit"]
            for item in sequence
        ]

        median_amount = float(np.median(amounts))

        spread_pct = (
            (max(amounts) - min(amounts))
            / median_amount
        ) * 100

        intervals = [
            (
                sequence[i]["transaction_date"]
                - sequence[i - 1]["transaction_date"]
            ).days
            for i in range(1, len(sequence))
        ]

        candidates.append({
            "description": str(
                sequence[0]["description"]
            ),

            "occurrences": len(sequence),

            "row_numbers": [
                int(item["row_number"])
                for item in sequence
            ],

            "transaction_dates": [
                item["transaction_date"].strftime("%Y-%m-%d")
                for item in sequence
            ],

            "credit_amounts": [
                round(float(item["credit"]), 2)
                for item in sequence
            ],

            "average_interval_days": round(
                sum(intervals) / len(intervals), 2
            ),

            "amount_spread_pct": round(spread_pct, 2),

            "median_credit_amount": round(
                median_amount, 2
            ),

            "reason": (
                "At least three positive credits have matching "
                "descriptions, monthly-like intervals and similar amounts."
            )
        })

    # 9. Return final result
    candidate_transaction_count = sum(
        candidate["occurrences"]
        for candidate in candidates
    )

    return {
        "rule_id": "ST008",
        "has_candidates": len(candidates) > 0,
        "min_occurrences": min_occurrences,
        "interval_days": [
            min_interval_days,
            max_interval_days
        ],
        "amount_tolerance_pct": amount_tolerance_pct,
        "candidate_group_count": len(candidates),
        "candidate_transaction_count": (
            candidate_transaction_count
        ),
        "invalid_date_count": invalid_date_count,
        "invalid_credit_count": invalid_credit_count,
        "candidates": candidates
    }