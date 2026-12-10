# Titanic Data Cleaning & Preprocessing

Data cleaning, exploratory visualization, outlier analysis, and leakage-free preprocessing on the Titanic dataset (891 rows, 12 columns).

## Project Structure

```text
Task-1-Data-Cleaning/
├── data/
│   ├── titanic.csv            # Raw dataset (891 rows x 12 columns)
│   └── titanic_cleaned.csv    # Cleaned output (0 missing values, Has_Cabin added)
├── notebooks/
│   └── data_cleaning.ipynb    # Full analysis & preprocessing pipeline
├── screenshots/
│   ├── 01_missing_values.png
│   ├── 02_numerical_distributions.png
│   ├── 03_categorical_distributions.png
│   ├── 04_outlier_boxplots.png
│   └── 05_before_after_comparison.png
├── requirements.txt
└── README.md
```

## Summary of Work

### Missing Values & Feature Engineering
- Verified 0 duplicate rows and 0 duplicate `PassengerId` values.
- Imputed `Age` (177 missing, 19.9%) with the median (28.0) due to right-skewness.
- Imputed `Embarked` (2 missing, 0.2%) with the mode (`'S'`).
- Converted `Cabin` (687 missing, 77.1%) into a binary `Has_Cabin` feature before dropping the raw column.

### Outlier Analysis
- Inspected `Age`, `Fare`, `SibSp`, and `Parch` with boxplots and IQR bounds.
- Avoided blind IQR filtering on `Parch` (IQR = 0.0, which would drop 213 family rows) and selectively filtered `Fare` > 65.63 (116 rows, 13.02%), reducing `Fare` skewness from 4.787 to 1.431 and max from 512.33 to 65.00.

### Leakage-Free ML Pipeline
- Dropped non-generalizing columns (`PassengerId`, `Name`, `Ticket`) and split 80/20 (stratified by `Survived`) before fitting `SimpleImputer`, `OneHotEncoder(drop="first")`, `StandardScaler`, and `MinMaxScaler` inside `ColumnTransformer` pipelines on `X_train` only.

## Visualizations

| Missing Values | Before & After Cleaning |
|---|---|
| ![Missing Values](screenshots/01_missing_values.png) | ![Before and After](screenshots/05_before_after_comparison.png) |

| Numerical Distributions | Categorical Distributions |
|---|---|
| ![Numerical Distributions](screenshots/02_numerical_distributions.png) | ![Categorical Distributions](screenshots/03_categorical_distributions.png) |

![Outlier Boxplots](screenshots/04_outlier_boxplots.png)

## Setup & Run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/data_cleaning.ipynb
```
