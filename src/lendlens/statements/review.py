from . import schema, rules


def review_statement(
    statement_df,
    opening_balance,
    *,
    balance_tolerance=0.01,
    max_transactions_per_day=5,
    debit_threshold=15000.0,
    min_occurrences=3,
    min_interval_days=25,
    max_interval_days=35,
    amount_tolerance_pct=5.0
):
    """
    Run all eight LendLens statement-review rules.

    This engine identifies data-quality issues and
    transactions requiring further review.

    It does not issue fraud verdicts.
    """

    # Validate input
    if not hasattr(statement_df, "columns"):
        raise TypeError("statement_df must be a pandas DataFrame")

    # Run all eight rules
    results = {
        "ST001": schema.validate_statement_schema(
            statement_df
        ),

        "ST002": rules.detect_duplicate_references(
            statement_df
        ),

        "ST003": rules.detect_near_duplicate_references(
            statement_df
        ),

        "ST004": rules.check_balance_roll_forward(
            statement_df,
            opening_balance=opening_balance,
            tolerance=balance_tolerance
        ),

        "ST005": rules.detect_invalid_debit_credit(
            statement_df
        ),

        "ST006": rules.detect_unusual_transaction_velocity(
            statement_df,
            max_transactions_per_day=max_transactions_per_day
        ),

        "ST007": rules.detect_unusually_large_debits(
            statement_df,
            debit_threshold=debit_threshold
        ),

        "ST008": rules.detect_recurring_credit_candidates(
            statement_df,
            min_occurrences=min_occurrences,
            min_interval_days=min_interval_days,
            max_interval_days=max_interval_days,
            amount_tolerance_pct=amount_tolerance_pct
        )
    }

    # Determine which rules have produced findings.
    findings = {
        "ST001": (
            not results["ST001"].get("is_valid", False)
        ),

        "ST002": (
            bool(results["ST002"].get("error"))
            or results["ST002"].get("has_duplicates", False)
        ),

        "ST003": (
            bool(results["ST003"].get("error"))
            or results["ST003"].get("has_candidates", False)
        ),

        "ST004": (
            bool(results["ST004"].get("error"))
            or not results["ST004"].get("is_valid", False)
        ),

        "ST005": (
            bool(results["ST005"].get("error"))
            or not results["ST005"].get("is_valid", False)
        ),

        "ST006": (
            bool(results["ST006"].get("error"))
            or results["ST006"].get("has_unusual_velocity", False)
        ),

        "ST007": (
            bool(results["ST007"].get("error"))
            or results["ST007"].get("has_candidates", False)
        ),

        "ST008": (
            bool(results["ST008"].get("error"))
            or results["ST008"].get("has_candidates", False)
        )
    }

    # Identify rules that need attention
    rules_with_findings = [
        rule_id
        for rule_id, has_finding in findings.items()
        if has_finding
    ]

    review_required = len(rules_with_findings) > 0

    # Consolidated result
    return {
        "project": "LendLens",

        "review_status": (
            "REVIEW_REQUIRED"
            if review_required
            else "NO_RULES_TRIGGERED"
        ),

        "summary": {
            "rules_executed": len(results),
            "rules_with_findings_count": len(
                rules_with_findings
            ),
            "rules_with_findings": rules_with_findings,
            "review_required": review_required
        },

        "rule_findings": findings,

        "rule_results": results
    }