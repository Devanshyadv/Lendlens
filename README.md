# LendLens

### Explainable Credit Risk & Bank-Statement Review Workbench

LendLens is an educational fintech portfolio project that combines machine-learning-based credit-risk prediction, rule-based bank-statement review, and SQL-powered financial analytics in an interactive Streamlit application.

The project demonstrates an end-to-end workflow involving data preprocessing, model development, financial data validation, analytical reporting, automated testing, and application integration.

---

## Key Features

- Credit-risk prediction using a saved Scikit-learn pipeline.
- Eight configurable bank-statement review rules.
- DuckDB-powered financial analytics.
- Interactive Streamlit dashboard.
- Downloadable prediction results and financial reports.
- Automated tests for core functionality and Streamlit page navigation.

---

## Project Modules

### Module A — Credit Risk Prediction

**Dataset:** [Home Credit Default Risk — Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)

Implemented functionality:

- Exploratory Data Analysis (EDA).
- Missing-value and outlier investigation.
- Categorical and numerical feature preprocessing.
- Employment anomaly handling and feature engineering.
- Logistic Regression and Random Forest experimentation.
- Model evaluation and classification threshold selection.
- Model persistence using Joblib.
- Batch applicant risk prediction.

**Final model:** Logistic Regression inside a Scikit-learn Pipeline.

The saved pipeline includes numerical median imputation, standard scaling, categorical constant-value imputation, one-hot encoding, and logistic regression classification.

Two employment features are engineered before inference using the same transformations used during model training:

- `DAYS_EMPLOYED_ANOMALY`
- `EMPLOYMENT_YEARS`

**Selected classification threshold:** `0.138833`

The threshold was selected using the validation dataset with F1 as the optimization metric.

#### Holdout Test Performance

| Metric | Result |
|---|---:|
| Accuracy | 82.89% |
| Precision | 22.14% |
| Recall | 44.47% |
| F1 Score | 29.56% |
| ROC-AUC | 0.7471 |
| PR-AUC | 0.2255 |
| Brier Score | 0.0686 |
| Log Loss | 0.2496 |

The saved model is uncalibrated. Its individual probability estimates should not be interpreted as verified real-world default probabilities.

### Module B — Bank Statement Review

A rule-based review engine for identifying statement data-quality issues and transaction patterns that may require further investigation.

| Rule | Description |
|---|---|
| ST001 | Statement schema validation |
| ST002 | Exact duplicate reference detection |
| ST003 | Near-duplicate reference detection |
| ST004 | Balance roll-forward reconciliation |
| ST005 | Debit and credit validation |
| ST006 | Unusual daily transaction velocity |
| ST007 | Unusually large debit detection |
| ST008 | Recurring credit candidates |

Additional functionality:

- Synthetic bank-statement generation.
- Configurable review thresholds.
- Consolidated review status.
- Rule-level summary reports.
- Transaction-level findings.
- CSV report generation.

Rule flags are candidates for manual review. They do not establish fraud or financial misconduct.

### Module C — DuckDB Financial Analytics

Financial analytics are executed through SQL queries using DuckDB.

Implemented outputs:

1. Overall transaction summary.
2. Monthly cash-flow analysis.
3. Daily transaction activity.
4. Top 10 debit transactions.
5. Credit analysis grouped by transaction description.

The analytics module validates required columns, dates, and numeric values before loading statement data into an in-memory DuckDB database.

### Module D — Streamlit Application

An interactive application integrating all three modules.

**Credit Risk Analysis**
- Applicant CSV upload.
- Input feature validation.
- Batch risk prediction.
- Threshold-based classification.
- Downloadable prediction results.

**Bank Statement Review**
- Statement CSV upload.
- Eight-rule execution.
- Review overview and rule-level results.
- Transaction-level findings.
- Downloadable reports.

**Financial Analytics**
- Financial overview metrics.
- Monthly inflow and outflow charts.
- Daily transaction activity.
- Top debit transactions.
- Credit analysis.
- Downloadable analytical results.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Database / Analytics | DuckDB, SQL |
| Visualization | Matplotlib, Streamlit |
| Testing | Pytest, Streamlit AppTest |
| Development | Jupyter Notebook, VS Code |

---

## Project Structure

```text
LendLens/
│
├── app.py
├── requirements.txt
├── pytest.ini
├── README.md
├── .gitignore
│
├── data/
│   └── synthetic/
│       └── bank_statement_valid.csv
│
├── models/
│   ├── lendlens_logistic_regression.joblib
│   └── model_metadata.json
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_statement_review_engine_recovered.ipynb
│   └── 07_analytics.ipynb
│
├── reports/
│   ├── statement_review_summary.csv
│   └── transaction_level_findings.csv
│
├── src/
│   └── lendlens/
│       ├── risk/
│       │   ├── __init__.py
│       │   └── predictor.py
│       ├── statements/
│       │   ├── __init__.py
│       │   ├── generator.py
│       │   ├── schema.py
│       │   ├── rules.py
│       │   ├── review.py
│       │   └── report.py
│       └── analytics/
│           ├── __init__.py
│           └── statement_analytics.py
│
└── tests/
    ├── conftest.py
    ├── test_app.py
    ├── test_report.py
    ├── test_review.py
    ├── test_risk.py
    ├── test_rules.py
    ├── test_schema.py
    ├── test_statement_analytics.py
    └── test_statement_rules.py
```

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Devanshyadv/Lendlens.git
cd Lendlens
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Prepare the Home Credit dataset

Download the Home Credit Default Risk dataset from Kaggle and place `application_train.csv` in:

```text
data/raw/application_train.csv
```

The raw dataset is not included in the repository. The saved model artifact is provided separately, so model inference does not require retraining.

---

## Running the Application

From the project root, with the virtual environment activated:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, normally `http://localhost:8501`.

Use the sidebar to navigate between Credit Risk Analysis, Bank Statement Review, and Financial Analytics.

### Bank Statement Sample

The project includes a synthetic bank statement at:

```text
data/synthetic/bank_statement_valid.csv
```

For this sample, use an opening balance of ₹25,000 when running statement review.

### Applicant Data

Credit Risk Analysis accepts applicant CSV files containing the model's required input features. The application validates the input features before generating predictions. A 1,000-row sample from the Home Credit training dataset was used for local application testing.

---

## Running Automated Tests

Run the complete test suite:

```bash
python -m pytest -v
```

### Current Test Coverage

| Test Module | Tests |
|---|---:|
| Application navigation | 4 |
| Report generation | 5 |
| Statement review engine | 5 |
| Credit-risk predictor | 10 |
| Statement reference rules | 7 |
| Statement schema | 3 |
| DuckDB analytics | 11 |
| Additional statement-rule tests | 11 |
| **Total** | **56** |

**Latest verified result: 56 passed.**

Manual application testing also covered:

- A 1,000-applicant Home Credit sample.
- A 60-transaction synthetic bank statement.
- Incompatible CSV uploads to verify input validation and error handling.

---
## Requirements

- Python 3.12
- pip
- Windows, Linux, or macOS

## Important Limitations and Responsible Use

- LendLens is an educational portfolio project, not a production lending platform.
- The Home Credit dataset is not Indian customer data and is not Finnable customer data.
- The model is uncalibrated.
- The classification threshold was selected on validation data and may not generalize to different populations or lending environments.
- Model predictions are educational risk indicators, not automatic loan approval or rejection decisions.
- Applicant-level feature-attribution explanations (for example, SHAP reason codes) are not currently implemented.
- The bank-statement dataset is synthetic.
- Statement-review flags identify candidates for manual investigation; they are not confirmed fraud findings.
- Passing all configured statement checks does not prove that a statement is genuine or fraud-free.
- Financial analytics are descriptive and should be interpreted in the context of the underlying statement data.

---

## Future Improvements

- Applicant-level model explainability and feature attribution.
- Expanded model monitoring and calibration analysis.
- More configurable statement-review rules.
- Enhanced dashboard visualizations.
- Additional integration and edge-case tests.
- Improved report formatting and export options.

---

## Author

**Devansh Yadav**

LendLens — Explainable Credit Risk & Bank-Statement Review Workbench

An educational fintech portfolio project demonstrating machine learning, Python automation, financial data validation, SQL analytics, and application development.
