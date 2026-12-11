import numpy as np
import pandas as pd
import pytest

from lendlens.risk.predictor import (
    load_risk_artifacts,
    prepare_applicant_features,
    predict_credit_risk,
)


class DummyRiskModel:
    """Small mock model for testing prediction behaviour."""

    feature_names_in_ = np.array([
        "EMPLOYMENT_YEARS",
        "AMT_INCOME_TOTAL",
        "DAYS_EMPLOYED_ANOMALY",
    ])

    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        probabilities = [
            [0.90, 0.10],
            [0.75, 0.25],
        ]

        return np.array(probabilities[:len(X)])


def test_load_risk_artifacts():
    model, metadata = load_risk_artifacts()

    assert hasattr(model, "predict_proba")
    assert hasattr(model, "feature_names_in_")
    assert model.n_features_in_ == 120
    assert metadata["model_name"] == "Logistic Regression"
    assert metadata["threshold"] == pytest.approx(
        0.13883304222255546
    )


def test_employment_feature_engineering():
    applicant_df = pd.DataFrame({
        "DAYS_EMPLOYED": [-3652.5, -730.5],
        "AMT_INCOME_TOTAL": [50000, 60000],
    })

    original_df = applicant_df.copy()

    feature_names = [
        "EMPLOYMENT_YEARS",
        "AMT_INCOME_TOTAL",
        "DAYS_EMPLOYED_ANOMALY",
    ]

    result = prepare_applicant_features(
        applicant_df,
        feature_names,
    )

    assert list(result.columns) == feature_names

    assert result.loc[0, "EMPLOYMENT_YEARS"] == pytest.approx(10)
    assert result.loc[1, "EMPLOYMENT_YEARS"] == pytest.approx(2)

    assert result["DAYS_EMPLOYED_ANOMALY"].sum() == 0

    assert "DAYS_EMPLOYED" not in result.columns

    # Original input must remain unchanged.
    pd.testing.assert_frame_equal(
        applicant_df,
        original_df,
    )


def test_special_employment_value_is_handled():
    applicant_df = pd.DataFrame({
        "DAYS_EMPLOYED": [365243],
        "AMT_INCOME_TOTAL": [50000],
    })

    result = prepare_applicant_features(
        applicant_df,
        DummyRiskModel.feature_names_in_,
    )

    assert result.loc[0, "DAYS_EMPLOYED_ANOMALY"] == 1

    assert pd.isna(
        result.loc[0, "EMPLOYMENT_YEARS"]
    )


def test_missing_model_features_raise_error():
    applicant_df = pd.DataFrame({
        "AMT_INCOME_TOTAL": [50000],
    })

    with pytest.raises(ValueError, match="Missing model features"):
        prepare_applicant_features(
            applicant_df,
            DummyRiskModel.feature_names_in_,
        )


def test_non_numeric_employment_days_raise_error():
    applicant_df = pd.DataFrame({
        "DAYS_EMPLOYED": ["invalid"],
        "AMT_INCOME_TOTAL": [50000],
    })

    with pytest.raises(
        ValueError,
        match="DAYS_EMPLOYED contains non-numeric values",
    ):
        prepare_applicant_features(
            applicant_df,
            DummyRiskModel.feature_names_in_,
        )


def test_empty_applicant_data_raises_error():
    applicant_df = pd.DataFrame()

    with pytest.raises(
        ValueError,
        match="contains no records",
    ):
        prepare_applicant_features(
            applicant_df,
            DummyRiskModel.feature_names_in_,
        )


def test_duplicate_column_names_raise_error():
    applicant_df = pd.DataFrame(
        [[50000, 60000]],
        columns=[
            "AMT_INCOME_TOTAL",
            "AMT_INCOME_TOTAL",
        ],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate column names",
    ):
        prepare_applicant_features(
            applicant_df,
            DummyRiskModel.feature_names_in_,
        )


def test_credit_risk_predictions_use_threshold():
    applicant_df = pd.DataFrame({
        "SK_ID_CURR": [1001, 1002],
        "DAYS_EMPLOYED": [-3652.5, -730.5],
        "AMT_INCOME_TOTAL": [50000, 60000],
    })

    model = DummyRiskModel()

    result = predict_credit_risk(
        applicant_df,
        model,
        threshold=0.13883304222255546,
    )

    assert len(result) == 2

    assert result["SK_ID_CURR"].tolist() == [1001, 1002]

    assert result["default_probability"].tolist() == [
        pytest.approx(0.10),
        pytest.approx(0.25),
    ]

    assert result["threshold_prediction"].tolist() == [0, 1]

    assert result["threshold_assessment"].tolist() == [
        "Below selected threshold",
        "Above selected threshold",
    ]


def test_invalid_threshold_raises_error():
    applicant_df = pd.DataFrame({
        "DAYS_EMPLOYED": [-3652.5],
        "AMT_INCOME_TOTAL": [50000],
    })

    with pytest.raises(ValueError, match="between 0 and 1"):
        predict_credit_risk(
            applicant_df,
            DummyRiskModel(),
            threshold=1.5,
        )


def test_model_without_positive_class_raises_error():
    class InvalidClassModel(DummyRiskModel):
        classes_ = np.array([0, 2])

    applicant_df = pd.DataFrame({
        "DAYS_EMPLOYED": [-3652.5],
        "AMT_INCOME_TOTAL": [50000],
    })

    with pytest.raises(
        ValueError,
        match="positive class",
    ):
        predict_credit_risk(
            applicant_df,
            InvalidClassModel(),
            threshold=0.5,
        )