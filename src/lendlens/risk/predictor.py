import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def load_risk_artifacts(model_path=None, metadata_path=None):
    """
    Load the saved credit-risk pipeline and its metadata.
    """

    project_root = Path(__file__).resolve().parents[3]

    if model_path is None:
        model_path = (
            project_root
            / "models"
            / "lendlens_logistic_regression.joblib"
        )

    if metadata_path is None:
        metadata_path = (
            project_root
            / "models"
            / "model_metadata.json"
        )

    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    model = joblib.load(model_path)

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError(
            "Saved model does not support predict_proba()."
        )

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model does not contain expected feature names."
        )

    if len(model.feature_names_in_) != model.n_features_in_:
        raise ValueError(
            "Model feature metadata is inconsistent."
        )

    threshold = float(metadata["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid classification threshold.")

    return model, metadata


def prepare_applicant_features(applicant_df, feature_names):
    """
    Prepare applicant data using the same feature
    engineering logic used during model training.

    Returns exactly the expected model input columns
    in the correct order.
    """

    if not isinstance(applicant_df, pd.DataFrame):
        raise TypeError(
            "Applicant input must be a Pandas DataFrame."
        )

    if applicant_df.empty:
        raise ValueError(
            "Applicant dataset contains no records."
        )

    if applicant_df.columns.duplicated().any():
        raise ValueError(
            "Duplicate column names found in applicant data."
        )

    working_df = applicant_df.copy()

    # Reproduce the training-time employment transformations.
    if "DAYS_EMPLOYED" in working_df.columns:

        original_days = working_df["DAYS_EMPLOYED"]

        employment_days = pd.to_numeric(
            original_days,
            errors="coerce"
        )

        invalid_values = (
            original_days.notna()
            & employment_days.isna()
        )

        if invalid_values.any():
            raise ValueError(
                "DAYS_EMPLOYED contains non-numeric values."
            )

        special_value = 365243

        working_df["DAYS_EMPLOYED_ANOMALY"] = (
            employment_days.eq(special_value)
            .fillna(False)
            .astype("int8")
        )

        working_df["EMPLOYMENT_YEARS"] = (
            -employment_days.replace(
                special_value,
                np.nan
            ) / 365.25
        )

        working_df = working_df.drop(
            columns=["DAYS_EMPLOYED"]
        )

    # Check all expected features.
    feature_names = list(feature_names)

    missing_features = [
        column
        for column in feature_names
        if column not in working_df.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing model features: "
            f"{missing_features}"
        )

    # Keep only model features and preserve training order.
    model_input = working_df.loc[
        :, feature_names
    ].copy()

    return model_input


def predict_credit_risk(
    applicant_df,
    model,
    threshold
):
    """
    Generate default-risk probabilities and
    threshold-based model classifications.

    This is an educational decision-support output,
    not an automatic lending decision.
    """

    threshold = float(threshold)

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model feature names are unavailable."
        )

    model_input = prepare_applicant_features(
        applicant_df,
        model.feature_names_in_
    )

    classes = np.asarray(model.classes_)

    positive_class_positions = np.flatnonzero(
        classes == 1
    )

    if len(positive_class_positions) != 1:
        raise ValueError(
            "Model must contain exactly one positive class (1)."
        )

    positive_class_index = positive_class_positions[0]

    probabilities = model.predict_proba(
        model_input
    )[:, positive_class_index]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model generated invalid probability values."
        )

    # Use the original applicant identifier when available.
    results = pd.DataFrame(
        index=pd.RangeIndex(len(applicant_df))
    )

    if "SK_ID_CURR" in applicant_df.columns:
        results["SK_ID_CURR"] = (
            applicant_df["SK_ID_CURR"].to_numpy()
        )

    results["default_probability"] = probabilities

    results["selected_threshold"] = threshold

    results["threshold_prediction"] = (
        probabilities >= threshold
    ).astype("int8")

    results["threshold_assessment"] = np.where(
        results["threshold_prediction"] == 1,
        "Above selected threshold",
        "Below selected threshold"
    )

    return results