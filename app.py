
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from lendlens.risk import (
    load_risk_artifacts,
    predict_credit_risk,
)

from lendlens.statements.review import review_statement
from lendlens.statements.report import build_review_report

from lendlens.analytics.statement_analytics import (
    run_statement_analytics,
    REQUIRED_COLUMNS,
)


st.set_page_config(
    page_title="LendLens | Financial Review Workbench",
    page_icon="📊",
    layout="wide",
)


# --------------------------------------------------
# 2. Shared utilities
# --------------------------------------------------

@st.cache_resource
def get_risk_artifacts():
    return load_risk_artifacts()


def read_uploaded_csv(uploaded_file):
    """Read uploaded CSV safely."""
    try:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return None


def prepare_statement_dataframe(df):
    """
    Normalize date and amount columns while preserving
    invalid values as NaN/NaT for validation.
    """
    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    working_df = df.copy()

    working_df["transaction_date"] = pd.to_datetime(
        working_df["transaction_date"],
        errors="coerce",
    )

    for column in ["debit", "credit", "balance"]:
        working_df[column] = pd.to_numeric(
            working_df[column],
            errors="coerce",
        )

    return working_df


def render_download_button(df, filename, label):
    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


# --------------------------------------------------
# 3. Application header and navigation
# --------------------------------------------------

st.title("LendLens")
st.subheader("Explainable Credit Risk & Bank-Statement Review Workbench")

st.caption(
    "An educational fintech portfolio project combining "
    "machine learning, statement validation and SQL analytics."
)

st.sidebar.title("LendLens Navigation")

selected_module = st.sidebar.radio(
    "Choose a module",
    [
        "Credit Risk Analysis",
        "Bank Statement Review",
        "Financial Analytics",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Data governance: Home Credit data is not Indian "
    "or Finnable customer data. Synthetic statements "
    "are illustrative."
)


# --------------------------------------------------
# 4. MODULE A: CREDIT RISK ANALYSIS
# --------------------------------------------------

if selected_module == "Credit Risk Analysis":

    st.header("Credit Risk Analysis")

    st.info(
        "Upload applicant data containing the model's "
        "120 expected features. The saved pipeline "
        "handles numerical and categorical preprocessing."
    )

    st.warning(
        "Educational model only. Its risk scores and "
        "threshold classifications are not loan approval "
        "or rejection decisions."
    )

    try:
        model, metadata = get_risk_artifacts()

        threshold = float(metadata["threshold"])

        col1, col2 = st.columns(2)

        col1.metric(
            "Model",
            metadata["model_name"],
        )

        col2.metric(
            "Selected threshold",
            f"{threshold:.2%}",
        )

        st.caption(
            f"Dataset: {metadata['dataset']} | "
            f"Threshold selection: {metadata['threshold_selection']}"
        )

    except Exception as exc:
        st.error(f"Could not load model artifacts: {exc}")
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload applicant CSV",
        type=["csv"],
        key="risk_upload",
    )

    if uploaded_file is not None:

        applicant_df = read_uploaded_csv(uploaded_file)

        if applicant_df is not None:

            st.write(
                f"Uploaded dataset: "
                f"{len(applicant_df):,} applicants, "
                f"{len(applicant_df.columns)} columns"
            )

            with st.expander("Preview applicant data"):
                st.dataframe(
                    applicant_df.head(10),
                    use_container_width=True,
                )

            if st.button(
                "Generate Risk Scores",
                type="primary",
            ):

                try:
                    predictions = predict_credit_risk(
                        applicant_df=applicant_df,
                        model=model,
                        threshold=threshold,
                    )

                    st.session_state["risk_predictions"] = (
                        predictions
                    )

                    st.session_state["risk_source"] = (
                        uploaded_file.name
                    )

                except ValueError as exc:
                    message = str(exc)

                    if message.startswith("Missing model features:"):
                            st.error(
                                "Incompatible applicant CSV. Please upload "
                                "a Home Credit applicant dataset containing "
                                "the required model features."
                            )

                            with st.expander("Technical details"):
                                st.code(message)
                    else:
                            st.error(f"Prediction failed: {message}")

                except Exception as exc:
                        st.error(
                            f"Unexpected prediction error: {exc}"
                        )

    predictions = st.session_state.get("risk_predictions")

    if (
        predictions is not None
        and st.session_state.get("risk_source") ==
        (uploaded_file.name if uploaded_file else None)
    ):

        st.divider()
        st.subheader("Prediction Summary")

        total = len(predictions)

        above_threshold = int(
            predictions["threshold_prediction"].sum()
        )

        average_probability = (
            predictions["default_probability"].mean()
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Applicants processed", f"{total:,}")

        c2.metric(
            "Above selected threshold",
            f"{above_threshold:,}",
        )

        c3.metric(
            "Average predicted probability",
            f"{average_probability:.2%}",
        )

        st.subheader("Applicant Risk Predictions")

        display_df = predictions.copy()

        display_df["default_probability"] = (
            display_df["default_probability"].map(
                lambda value: f"{value:.2%}"
            )
        )

        st.dataframe(
            display_df,
            use_container_width=True,
        )

        render_download_button(
            predictions,
            "lendlens_risk_predictions.csv",
            "Download Risk Predictions",
        )

        st.caption(
            "Above/below threshold describes the model's "
            "classification at the selected threshold. "
            "It is not an automatic lending recommendation."
        )


# --------------------------------------------------
# 5. MODULE B: BANK STATEMENT REVIEW
# --------------------------------------------------

elif selected_module == "Bank Statement Review":

    st.header("Bank Statement Review")

    st.write(
        "Upload a bank statement to execute all eight "
        "configured data-quality and transaction-review rules."
    )

    st.info(
        "Rule flags identify candidates for manual review. "
        "They are not fraud findings."
    )

    uploaded_file = st.file_uploader(
        "Upload bank statement CSV",
        type=["csv"],
        key="review_upload",
    )

    opening_balance = st.number_input(
        "Opening balance before the first transaction (₹)",
        value=25000.0,
        step=500.0,
        help=(
            "The synthetic demo statement starts at ₹25,000. "
            "For any other statement, enter its actual opening balance."
        ),
    )

    if uploaded_file is not None:

        statement_df = read_uploaded_csv(uploaded_file)

        if statement_df is not None:

            st.write(
                f"Transactions uploaded: {len(statement_df):,}"
            )

            with st.expander("Preview uploaded statement"):
                st.dataframe(
                    statement_df.head(10),
                    use_container_width=True,
                )

            if st.button(
                "Run Statement Review",
                type="primary",
            ):

                try:
                    prepared_df = prepare_statement_dataframe(
                        statement_df
                    )

                    review_result = review_statement(
                        prepared_df,
                        opening_balance=float(opening_balance),
                    )

                    report = build_review_report(
                        review_result
                    )

                    st.session_state["statement_report"] = report
                    st.session_state["statement_source"] = (
                        uploaded_file.name
                    )

                except Exception as exc:
                    st.error(
                        f"Statement review failed: {exc}"
                    )

    report = st.session_state.get("statement_report")

    if (
        report is not None
        and st.session_state.get("statement_source") ==
        (uploaded_file.name if uploaded_file else None)
    ):

        st.divider()
        st.subheader("Review Overview")

        overview = report["overview"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Rules Executed",
            overview["rules_executed"],
        )

        c2.metric(
            "Rules with Findings",
            overview["rules_with_findings"],
        )

        c3.metric(
            "Finding Records",
            overview["finding_records"],
        )

        if overview["review_status"] == "NO_RULES_TRIGGERED":
            st.success(
                "NO RULES TRIGGERED — All configured checks passed."
            )
        else:
            st.warning(
                "REVIEW REQUIRED — One or more rules identified "
                "items requiring manual review."
            )

        st.subheader("Rule-Level Results")

        rule_summary = report["rule_summary"]

        st.dataframe(
            rule_summary,
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Transaction-Level Findings")

        findings = report["transaction_findings"]

        if findings.empty:
            st.success(
                "No transaction-level findings were generated "
                "by the configured checks."
            )
        else:
            st.dataframe(
                findings,
                use_container_width=True,
                hide_index=True,
            )

        render_download_button(
            rule_summary,
            "statement_review_summary.csv",
            "Download Rule Summary",
        )

        render_download_button(
            findings,
            "transaction_level_findings.csv",
            "Download Detailed Findings",
        )


# --------------------------------------------------
# 6. MODULE C: FINANCIAL ANALYTICS
# --------------------------------------------------

elif selected_module == "Financial Analytics":

    st.header("Financial Analytics")
    st.write(
        "Explore cash-flow trends, transaction activity "
        "and credit/debit patterns using DuckDB SQL."
    )

    uploaded_file = st.file_uploader(
        "Upload bank statement CSV",
        type=["csv"],
        key="analytics_upload",
    )

    if uploaded_file is not None:

        statement_df = read_uploaded_csv(uploaded_file)

        if statement_df is not None:

            st.write(
                f"Transactions uploaded: {len(statement_df):,}"
            )

            if st.button(
                "Run Financial Analytics",
                type="primary",
            ):

                try:
                    prepared_df = prepare_statement_dataframe(
                        statement_df
                    )

                    analytics = run_statement_analytics(
                        prepared_df
                    )

                    st.session_state["financial_analytics"] = (
                        analytics
                    )

                    st.session_state["analytics_source"] = (
                        uploaded_file.name
                    )

                except Exception as exc:
                    st.error(
                        f"Analytics execution failed: {exc}"
                    )

    analytics = st.session_state.get("financial_analytics")

    if (
        analytics is not None
        and st.session_state.get("analytics_source") ==
        (uploaded_file.name if uploaded_file else None)
    ):

        overview = analytics["overview"].iloc[0]

        st.divider()
        st.subheader("Financial Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Transactions",
            f"{overview['total_transactions']:,}",
        )

        c2.metric(
            "Total Inflow",
            f"₹{overview['total_credits']:,.2f}",
        )

        c3.metric(
            "Total Outflow",
            f"₹{overview['total_debits']:,.2f}",
        )

        c4.metric(
            "Net Cash Flow",
            f"₹{overview['net_cash_flow']:,.2f}",
        )

        st.caption(
            f"Period: {overview['first_transaction_date']} "
            f"to {overview['last_transaction_date']}"
        )

        # Monthly cash flow
        st.subheader("Monthly Cash Flow")

        monthly = analytics["monthly_cash_flow"]

        st.bar_chart(
            monthly.set_index("month")[
                ["total_inflow", "total_outflow"]
            ]
        )

        st.dataframe(
            monthly,
            use_container_width=True,
            hide_index=True,
        )

        # Daily activity
        st.subheader("Daily Transaction Activity")

        daily = analytics["daily_activity"]

        st.line_chart(
            daily.set_index("transaction_date")[
                ["daily_debits", "daily_credits"]
            ]
        )

        # Top debits
        st.subheader("Top 10 Debit Transactions")

        st.dataframe(
            analytics["top_debits"],
            use_container_width=True,
            hide_index=True,
        )

        # Credit analysis
        st.subheader("Credit Analysis by Description")

        st.dataframe(
            analytics["credit_analysis"],
            use_container_width=True,
            hide_index=True,
        )

        render_download_button(
            monthly,
            "monthly_cash_flow.csv",
            "Download Monthly Cash Flow",
        )

        render_download_button(
            daily,
            "daily_transaction_activity.csv",
            "Download Daily Activity",
        )

        render_download_button(
            analytics["top_debits"],
            "top_debit_transactions.csv",
            "Download Top Debits",
        )

        render_download_button(
            analytics["credit_analysis"],
            "credit_analysis.csv",
            "Download Credit Analysis",
        )


# --------------------------------------------------
# 7. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "LendLens | Educational portfolio project | "
    "Model outputs and statement flags require human review."
)
