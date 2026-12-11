import numpy as np
import pandas as pd


def generate_synthetic_statement(
    n_transactions=60,
    opening_balance=25000.0,
    start_date="2026-01-01",
    seed=42
):

    if n_transactions <= 0:
        raise ValueError(
            "n_transactions must be positive"
        )

    if not np.isfinite(opening_balance):
        raise ValueError(
            "Opening balance must be finite"
        )

    rng = np.random.default_rng(seed)

    # Generate transaction dates
    date_offsets = rng.integers(
        0, 90,
        size=n_transactions
    )

    dates = (
        pd.to_datetime(start_date)
        + pd.to_timedelta(date_offsets, unit="D")
    )

    # Generate transaction direction
    is_credit = rng.random(
        n_transactions
    ) < 0.35

    # Generate transaction amounts
    amounts = np.round(
        rng.uniform(
            250,
            10000,
            size=n_transactions
        ),
        2
    )

    # Sort all transaction information by date
    order = np.argsort(
        dates.to_numpy(),
        kind="stable"
    )

    # Convert DatetimeIndex into a Pandas Series
    dates = pd.Series(
        dates[order]
    ).reset_index(drop=True)

    is_credit = is_credit[order]
    amounts = amounts[order]


    debit = np.where(
        is_credit,
        0.0,
        amounts
    )

    credit = np.where(
        is_credit,
        amounts,
        0.0
    )

    debit_descriptions = [
        "Grocery purchase",
        "Utility bill",
        "Fuel payment",
        "Rent payment",
        "ATM withdrawal"
    ]

    credit_descriptions = [
        "Transfer received",
        "Customer payment",
        "Refund received",
        "Interest credit"
    ]

    descriptions = [
        rng.choice(
            credit_descriptions if flag
            else debit_descriptions
        )
        for flag in is_credit
    ]

    # Reconcile running balances
    balance = (
        opening_balance
        + np.cumsum(credit - debit)
    )

    statement = pd.DataFrame({
        "transaction_date": dates,
        "description": descriptions,
        "debit": debit,
        "credit": credit,
        "balance": np.round(balance, 2),
        "reference_number": [
            f"TXN{i + 1:06d}"
            for i in range(n_transactions)
        ]
    })

    return statement, float(opening_balance)