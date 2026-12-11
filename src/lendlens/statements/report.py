import pandas as pd


def build_rule_summary(review_result):
    """
    Convert the complete review result into a
    concise, human-readable rule summary.
    """

    results = review_result["rule_results"]

    rows = []

    # ST001: Schema validation
    result = results["ST001"]

    schema_issue_count = sum(
        issue.get("missing_count", 0)
        + issue.get("invalid_type_or_value_count", 0)
        + issue.get("non_finite_count", 0)
        + issue.get("missing_or_blank_count", 0)
        + issue.get("invalid_type_count", 0)
        for issue in result.get("column_issues", [])
    )

    schema_findings = (
        len(result.get("missing_columns", []))
        + schema_issue_count
    )

    rows.append({
        "rule_id": "ST001",
        "rule_name": "Schema Validation",
        "status": "PASS" if result["is_valid"] else "REVIEW",
        "finding_count": schema_findings,
        "details": (
            "All required columns and values are valid."
            if result["is_valid"]
            else "Schema or column validation issues detected."
        )
    })

    # ST002: Exact duplicate references
    result = results["ST002"]

    status = (
        "ERROR" if result.get("error")
        else "REVIEW" if result.get("has_duplicates")
        else "PASS"
    )

    rows.append({
        "rule_id": "ST002",
        "rule_name": "Exact Duplicate References",
        "status": status,
        "finding_count": result.get("duplicate_group_count", 0),
        "details": (
            f"{result.get('duplicate_row_count', 0)} "
            "duplicate transaction rows."
        )
    })

    # ST003: Near-duplicate references
    result = results["ST003"]

    status = (
        "ERROR" if result.get("error") or result.get("missing_columns")
        else "REVIEW" if result.get("has_candidates")
        else "PASS"
    )

    rows.append({
        "rule_id": "ST003",
        "rule_name": "Near-Duplicate References",
        "status": status,
        "finding_count": result.get("candidate_pair_count", 0),
        "details": "Potentially mistyped reference pairs detected."
        if result.get("has_candidates")
        else "No near-duplicate reference pairs detected."
    })

    # ST004: Balance reconciliation
    result = results["ST004"]

    status = (
        "ERROR" if result.get("error")
        else "PASS" if result.get("is_valid")
        else "REVIEW"
    )

    rows.append({
        "rule_id": "ST004",
        "rule_name": "Balance Reconciliation",
        "status": status,
        "finding_count": result.get("mismatch_count", 0),
        "details": (
            f"{result.get('mismatch_count', 0)} "
            "balance mismatches detected."
        )
    })

    # ST005: Debit and credit validation
    result = results["ST005"]

    status = (
        "ERROR" if result.get("error")
        else "PASS" if result.get("is_valid")
        else "REVIEW"
    )

    rows.append({
        "rule_id": "ST005",
        "rule_name": "Debit/Credit Validation",
        "status": status,
        "finding_count": result.get("invalid_transaction_count", 0),
        "details": (
            f"{result.get('invalid_transaction_count', 0)} "
            "invalid transactions and "
            f"{result.get('issue_count', 0)} total issues."
        )
    })

    # ST006: Transaction velocity
    result = results["ST006"]

    status = (
        "ERROR" if result.get("error")
        else "REVIEW" if result.get("has_unusual_velocity")
        else "PASS"
    )

    rows.append({
        "rule_id": "ST006",
        "rule_name": "Transaction Velocity",
        "status": status,
        "finding_count": result.get("flagged_day_count", 0),
        "details": (
            f"{result.get('flagged_day_count', 0)} unusual days; "
            f"{result.get('flagged_transaction_count', 0)} "
            "transactions involved."
        )
    })

    # ST007: Large debit detection
    result = results["ST007"]

    status = (
        "ERROR" if result.get("error")
        else "REVIEW" if result.get("has_candidates")
        else "PASS"
    )

    rows.append({
        "rule_id": "ST007",
        "rule_name": "Large Debit Detection",
        "status": status,
        "finding_count": result.get("candidate_count", 0),
        "details": (
            f"{result.get('candidate_count', 0)} "
            "large-debit candidates detected."
        )
    })

    # ST008: Recurring credits
    result = results["ST008"]

    status = (
        "ERROR" if result.get("error")
        else "REVIEW" if result.get("has_candidates")
        else "PASS"
    )

    rows.append({
        "rule_id": "ST008",
        "rule_name": "Recurring Credit Detection",
        "status": status,
        "finding_count": result.get("candidate_group_count", 0),
        "details": (
            f"{result.get('candidate_group_count', 0)} "
            "recurring-credit candidate groups detected."
        )
    })

    return pd.DataFrame(rows)

def build_transaction_findings(review_result):
    """
    Extract transaction-level and group-level findings
    from all eight statement-review rules.
    """

    results = review_result["rule_results"]

    columns = [
        "rule_id",
        "rule_name",
        "finding_type",
        "row_numbers",
        "field_name",
        "transaction_date",
        "reference_number",
        "related_reference_number",
        "description",
        "debit",
        "credit",
        "expected_balance",
        "actual_balance",
        "difference",
        "finding_details"
    ]

    findings = []

    def add_finding(
        rule_id,
        rule_name,
        finding_type,
        row_numbers=None,
        field_name=None,
        transaction_date=None,
        reference_number=None,
        related_reference_number=None,
        description=None,
        debit=None,
        credit=None,
        expected_balance=None,
        actual_balance=None,
        difference=None,
        finding_details=""
    ):
        """Add one finding to the report."""

        if isinstance(row_numbers, (list, tuple)):
            row_numbers = ", ".join(
                str(value) for value in row_numbers
            )

        findings.append({
            "rule_id": rule_id,
            "rule_name": rule_name,
            "finding_type": finding_type,
            "row_numbers": row_numbers,
            "field_name": field_name,
            "transaction_date": transaction_date,
            "reference_number": reference_number,
            "related_reference_number": related_reference_number,
            "description": description,
            "debit": debit,
            "credit": credit,
            "expected_balance": expected_balance,
            "actual_balance": actual_balance,
            "difference": difference,
            "finding_details": finding_details
        })

    # ST001: Schema validation
    result = results["ST001"]

    for column in result.get("missing_columns", []):
        add_finding(
            "ST001",
            "Schema Validation",
            "MISSING_REQUIRED_COLUMN",
            field_name=column,
            finding_details=f"Required column '{column}' is missing."
        )

    for issue in result.get("column_issues", []):
        add_finding(
            "ST001",
            "Schema Validation",
            "COLUMN_VALIDATION_ISSUE",
            field_name=issue.get("column"),
            finding_details=str(issue)
        )

    # ST002: Exact duplicate references
    result = results["ST002"]

    for group in result.get("duplicate_groups", []):
        add_finding(
            "ST002",
            "Exact Duplicate References",
            "DUPLICATE_REFERENCE",
            row_numbers=group.get("row_numbers"),
            reference_number=group.get("reference_number"),
            finding_details=(
                f"Reference appears "
                f"{group.get('occurrences')} times."
            )
        )

    # ST003: Near-duplicate references
    result = results["ST003"]

    for candidate in result.get("candidates", []):
        add_finding(
            "ST003",
            "Near-Duplicate References",
            "NEAR_DUPLICATE_REFERENCE",
            row_numbers=[
                candidate.get("row_number_1"),
                candidate.get("row_number_2")
            ],
            transaction_date=candidate.get("transaction_date"),
            reference_number=candidate.get("reference_number_1"),
            related_reference_number=candidate.get(
                "reference_number_2"
            ),
            description=candidate.get("description"),
            debit=candidate.get("debit"),
            credit=candidate.get("credit"),
            finding_details=candidate.get("reason", "")
        )

    # ST004: Balance reconciliation
    result = results["ST004"]

    for mismatch in result.get("mismatches", []):
        add_finding(
            "ST004",
            "Balance Reconciliation",
            "BALANCE_MISMATCH",
            row_numbers=mismatch.get("row_number"),
            debit=mismatch.get("debit"),
            credit=mismatch.get("credit"),
            expected_balance=mismatch.get("expected_balance"),
            actual_balance=mismatch.get("actual_balance"),
            difference=mismatch.get("difference"),
            finding_details=(
                f"Previous balance: "
                f"{mismatch.get('previous_balance')}"
            )
        )

    # ST005: Debit and credit validation
    result = results["ST005"]

    for transaction in result.get("flagged_transactions", []):
        add_finding(
            "ST005",
            "Debit/Credit Validation",
            "INVALID_DEBIT_CREDIT",
            row_numbers=transaction.get("row_number"),
            debit=transaction.get("debit"),
            credit=transaction.get("credit"),
            finding_details=", ".join(
                transaction.get("issues", [])
            )
        )

    # ST006: Transaction velocity
    result = results["ST006"]

    for day in result.get("flagged_days", []):
        add_finding(
            "ST006",
            "Transaction Velocity",
            "HIGH_DAILY_TRANSACTION_COUNT",
            row_numbers=day.get("row_numbers"),
            transaction_date=day.get("transaction_date"),
            finding_details=(
                f"{day.get('transaction_count')} transactions "
                "occurred on this date."
            )
        )

    # ST007: Large debit detection
    result = results["ST007"]

    for candidate in result.get("candidates", []):
        add_finding(
            "ST007",
            "Large Debit Detection",
            "LARGE_DEBIT",
            row_numbers=candidate.get("row_number"),
            transaction_date=candidate.get("transaction_date"),
            reference_number=candidate.get("reference_number"),
            description=candidate.get("description"),
            debit=candidate.get("debit_amount"),
            finding_details=(
                f"Debit exceeds threshold by "
                f"{candidate.get('excess_amount')}."
            )
        )

    # ST008: Recurring-credit detection
    result = results["ST008"]

    for candidate in result.get("candidates", []):
        add_finding(
            "ST008",
            "Recurring Credit Detection",
            "RECURRING_CREDIT_CANDIDATE",
            row_numbers=candidate.get("row_numbers"),
            description=candidate.get("description"),
            credit=", ".join(
                str(amount)
                for amount in candidate.get("credit_amounts", [])
            ),
            finding_details=(
                f"{candidate.get('occurrences')} occurrences; "
                f"average interval: "
                f"{candidate.get('average_interval_days')} days; "
                f"amount spread: "
                f"{candidate.get('amount_spread_pct')}%."
            )
        )

    return pd.DataFrame(findings, columns=columns)

def build_review_report(review_result):
    """
    Combine the overall review status, rule summary,
    and transaction-level findings.
    """

    rule_summary = build_rule_summary(review_result)

    transaction_findings = build_transaction_findings(
        review_result
    )

    summary = review_result["summary"]

    overview = {
        "project": review_result.get("project", "LendLens"),
        "review_status": review_result["review_status"],
        "rules_executed": summary["rules_executed"],
        "rules_with_findings": (
            summary["rules_with_findings_count"]
        ),
        "finding_records": len(transaction_findings),
        "review_required": summary["review_required"]
    }

    return {
        "overview": overview,
        "rule_summary": rule_summary,
        "transaction_findings": transaction_findings
    }