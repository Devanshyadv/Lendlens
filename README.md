@'
# LendLens

### Explainable Credit Risk & Bank-Statement Review Workbench

LendLens is an educational fintech analytics project combining credit-risk prediction, bank-statement review and financial data analytics.

## Modules

### Module A — Credit Risk Prediction
- Home Credit Default Risk dataset
- Exploratory Data Analysis
- Data preprocessing and feature engineering
- Logistic Regression and Random Forest
- Model evaluation and threshold selection
- Model persistence using Joblib

### Module B — Bank Statement Review
- Synthetic bank statement generation
- Schema and data-type validation
- Exact and near-duplicate reference detection
- Balance roll-forward reconciliation
- Debit/credit validation
- Transaction velocity detection
- Large debit detection
- Recurring credit detection
- Consolidated review reports

### Module C — SQL Analytics
Planned DuckDB-based financial analytics.

### Module D — Interactive Application
Planned Streamlit application.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, DuckDB, Streamlit, Pytest and SQL.

## Project Structure

- `data/` — Raw and synthetic datasets
- `notebooks/` — Exploratory analysis and experiments
- `src/lendlens/` — Reusable Python modules
- `models/` — Saved model and metadata
- `tests/` — Automated tests
- `reports/` — Generated analytical reports
- `apps/` — Application development

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
pip install -r requirements.txt