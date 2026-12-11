import duckdb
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


def create_analytics_connection(statement_df):
    """
    Create an in-memory DuckDB database and load
    validated bank statement data into a table.
    """

    # 1. Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in statement_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if statement_df.empty:
        raise ValueError("Statement contains no transactions.")

    # 2. Work on a copy
    working_df = statement_df[REQUIRED_COLUMNS].copy()

    # 3. Validate dates
    working_df["transaction_date"] = pd.to_datetime(
        working_df["transaction_date"],
        format="%Y-%m-%d",
        errors="coerce"
    )

    if working_df["transaction_date"].isna().any():
        raise ValueError("Invalid transaction dates found.")

    # 4. Validate numeric columns
    for col in ["debit", "credit", "balance"]:

        working_df[col] = pd.to_numeric(
            working_df[col],
            errors="coerce"
        )

        values = working_df[col].to_numpy(
            dtype=float,
            na_value=np.nan
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid or non-finite values in {col}."
            )

    # 5. Create an in-memory database
    con = duckdb.connect(database=":memory:")

    # 6. Register Pandas DataFrame
    con.register("statement_input", working_df)

    # 7. Create DuckDB table
    con.execute("""
        CREATE TABLE bank_transactions AS

        SELECT
            CAST(transaction_date AS DATE) AS transaction_date,
            description,
            CAST(debit AS DOUBLE) AS debit,
            CAST(credit AS DOUBLE) AS credit,
            CAST(balance AS DOUBLE) AS balance,
            reference_number

        FROM statement_input
    """)

    con.unregister("statement_input")

    return con


def run_statement_analytics(statement_df):
    """
    Execute all financial analytics using DuckDB SQL.
    Returns a dictionary of Pandas DataFrames.
    """

    con = create_analytics_connection(statement_df)

    try:

        # QUERY 1: Overall transaction summary
        overview = con.execute("""
            SELECT
                COUNT(*) AS total_transactions,

                COUNT(DISTINCT transaction_date)
                    AS active_days,

                ROUND(SUM(debit), 2)
                    AS total_debits,

                ROUND(SUM(credit), 2)
                    AS total_credits,

                ROUND(SUM(credit) - SUM(debit), 2)
                    AS net_cash_flow,

                MIN(transaction_date)
                    AS first_transaction_date,

                MAX(transaction_date)
                    AS last_transaction_date

            FROM bank_transactions
        """).df()

        # QUERY 2: Monthly cash flow
        monthly_cash_flow = con.execute("""
            SELECT
                DATE_TRUNC(
                    'month',
                    transaction_date
                )::DATE AS month,

                COUNT(*) AS transaction_count,

                ROUND(SUM(credit), 2)
                    AS total_inflow,

                ROUND(SUM(debit), 2)
                    AS total_outflow,

                ROUND(SUM(credit) - SUM(debit), 2)
                    AS net_cash_flow

            FROM bank_transactions

            GROUP BY 1

            ORDER BY 1
        """).df()

        # QUERY 3: Daily transaction activity
        daily_activity = con.execute("""
            SELECT
                transaction_date,

                COUNT(*) AS transaction_count,

                ROUND(SUM(debit), 2)
                    AS daily_debits,

                ROUND(SUM(credit), 2)
                    AS daily_credits

            FROM bank_transactions

            GROUP BY transaction_date

            ORDER BY transaction_date
        """).df()

        # QUERY 4: Top 10 debit transactions
        top_debits = con.execute("""
            SELECT
                transaction_date,
                reference_number,
                description,
                ROUND(debit, 2) AS debit_amount

            FROM bank_transactions

            WHERE debit > 0

            ORDER BY debit DESC, transaction_date

            LIMIT 10
        """).df()

        # QUERY 5: Credit analysis by description
        credit_analysis = con.execute("""
            SELECT
                description,

                COUNT(*) AS credit_count,

                ROUND(SUM(credit), 2)
                    AS total_credit,

                ROUND(AVG(credit), 2)
                    AS average_credit

            FROM bank_transactions

            WHERE credit > 0

            GROUP BY description

            ORDER BY total_credit DESC
        """).df()

        return {
            "overview": overview,
            "monthly_cash_flow": monthly_cash_flow,
            "daily_activity": daily_activity,
            "top_debits": top_debits,
            "credit_analysis": credit_analysis
        }

    finally:
        con.close()