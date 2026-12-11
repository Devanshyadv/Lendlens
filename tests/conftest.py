import pandas as pd
import pytest


@pytest.fixture
def valid_statement():

    data = {
        "transaction_date": [
            "2026-01-01",
            "2026-01-02"
        ],
        "description": [
            "Salary received",
            "ATM withdrawal"
        ],
        "debit": [
            0.0,
            500.0
        ],
        "credit": [
            1000.0,
            0.0
        ],
        "balance": [
            26000.0,
            25500.0
        ],
        "reference_number": [
            "TXN001",
            "TXN002"
        ]
    }

    return pd.DataFrame(data)