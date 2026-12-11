import pandas as pd

from lendlens.statements.review import review_statement

from lendlens.statements.report import (
    build_rule_summary,
    build_transaction_findings,
    build_review_report,
)


def test_rule_summary_contains_eight_rules(valid_statement):
    review = review_statement(
        valid_statement,
        opening_balance=25000.0,
    )

    summary = build_rule_summary(review)

    assert len(summary) == 8
    assert summary["rule_id"].nunique() == 8
    assert (summary["status"] == "PASS").all()


def test_valid_statement_has_no_transaction_findings(valid_statement):
    review = review_statement(
        valid_statement,
        opening_balance=25000.0,
    )

    findings = build_transaction_findings(review)

    assert findings.empty
    assert "rule_id" in findings.columns


def test_duplicate_reference_appears_in_report(valid_statement):
    duplicate_statement = pd.concat(
        [
            valid_statement,
            valid_statement.iloc[[0]],
        ],
        ignore_index=True,
    )

    review = review_statement(
        duplicate_statement,
        opening_balance=25000.0,
    )

    findings = build_transaction_findings(review)

    assert not findings.empty
    assert "ST002" in findings["rule_id"].values
    assert "DUPLICATE_REFERENCE" in findings["finding_type"].values


def test_complete_review_report_structure(valid_statement):
    review = review_statement(
        valid_statement,
        opening_balance=25000.0,
    )

    report = build_review_report(review)

    assert set(report.keys()) == {
        "overview",
        "rule_summary",
        "transaction_findings",
    }

    assert report["overview"]["rules_executed"] == 8
    assert report["overview"]["review_required"] is False
    assert report["overview"]["finding_records"] == 0


def test_report_finding_count_matches_details(valid_statement):
    duplicate_statement = pd.concat(
        [
            valid_statement,
            valid_statement.iloc[[0]],
        ],
        ignore_index=True,
    )

    review = review_statement(
        duplicate_statement,
        opening_balance=25000.0,
    )

    report = build_review_report(review)

    assert (
        report["overview"]["finding_records"]
        == len(report["transaction_findings"])
    )