# Elevate Labs – AI & ML Internship: Task 1 (Data Cleaning & Preprocessing)

## 1. Project Introduction
This project completes **Task 1: Data Cleaning & Preprocessing** for the **Elevate Labs – AI & ML Internship**. Using the classic **Titanic** passenger dataset, it demonstrates an end-to-end, beginner-friendly data preparation workflow—turning raw tabular data with missing values, text categories, mixed feature scales, and extreme outliers into clean, Machine Learning–ready inputs.

---

## 2. Objective
- Inspect raw data structure, data types, missing values, and duplicate records.
- Clean missing numerical and categorical values with justified imputation strategies.
- Encode categorical variables numerically without introducing false ordinal relationships.
- Compare **Normalization (`MinMaxScaler`)** and **Standardization (`StandardScaler`)** while preventing **data leakage** via a train/test split.
- Detect, visualize, and selectively handle outliers using Seaborn boxplots and the **IQR (Interquartile Range)** method.
- Document findings with clear visualizations and reproducible code.

---

## 3. Dataset Information
- **File:** `data/titanic.csv`
- **Size:** `891 rows × 12 columns`
- **Target Variable:** `Survived` (`0` = Did Not Survive, `1` = Survived; `38.38%` survival rate)
- **Features:**
  - Numerical: `PassengerId`, `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`
  - Categorical / Text: `Name`, `Sex`, `Ticket`, `Cabin`, `Embarked`

---

## 4. Libraries Used
- **Python 3.11.7**
- **Pandas (`3.1.2`)** – data loading, inspection, cleaning, and encoding
- **NumPy (`2.4.6`)** – numerical computations
- **Matplotlib (`3.11.2`) & Seaborn (`0.13.2`)** – missingness heatmaps, distributions, countplots, and boxplots
- **Scikit-learn (`1.9.1`)** – `train_test_split`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `MinMaxScaler`
- **Jupyter (`1.1.1`) / IPykernel (`7.4.0`)** – interactive notebook execution

---

## 5. Project Structure
```text
Task-1-Data-Cleaning/
│
├── data/
│   └── titanic.csv
│
├── notebooks/
│   └── data_cleaning.ipynb
│
├── screenshots/
│   ├── 01_missing_values.png
│   ├── 02_numerical_distributions.png
│   ├── 03_categorical_distributions.png
│   ├── 04_outlier_boxplots.png
│   └── 05_before_after_comparison.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 6. Steps Performed
1. **Dataset Exploration:** Loaded `data/titanic.csv`, inspected `.head()`, `.shape`, `.info()`, `.describe()`, missing counts, and duplicate rows.
2. **Data Cleaning:**
   - Verified duplicate records (`0` exact duplicates, `0` duplicate `PassengerId`s).
   - Imputed `Age` (`177` missing / `19.87%`) with the **median** (`28.0`) because `Age` is right-skewed (`skew = 0.389`) and median is robust to extreme ages.
   - Imputed `Embarked` (`2` missing / `0.22%`) with the **mode** (`'S'`, Southampton).
   - Engineered **`Has_Cabin`** (`1` if recorded, `0` if missing) before dropping `Cabin` (`687` missing / `77.10%`), preserving survival signal (`66.67%` survived with recorded cabin vs. `29.99%` without) instead of inventing fake cabin numbers.
3. **Categorical Encoding:** Applied One-Hot Encoding (`pd.get_dummies(..., drop_first=True)` and `OneHotEncoder(drop="first")`) to `Sex` and `Embarked`, avoiding false ordering on nominal categories and preventing multicollinearity.
4. **Feature Scaling & Leakage Prevention:**
   - Split raw modeling features (`80%` train = `712`, `20%` test = `179`, stratified by `Survived`) **before** fitting preprocessing transformers.
   - Fit `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, and `MinMaxScaler` **only on `X_train`** (`.fit_transform()`), and applied `.transform()` to `X_test`.
5. **Outlier Detection & Handling:**
   - Plotted Seaborn boxplots and calculated IQR bounds (`[Q1 - 1.5*IQR, Q3 + 1.5*IQR]`) for `Age`, `Fare`, `SibSp`, and `Parch`.
   - Selectively applied IQR removal to `Fare` (`> 65.63`) while intentionally preserving `Age`, `SibSp`, and `Parch` (since `Parch` has `IQR = 0.00`, blind IQR removal would drop `213` family records).
6. **Visualization:** Generated and saved 5 high-resolution figures into `screenshots/`.

---

## 7. Results & Observations

### Summary of Data Transformations
- **Missing Values:** Reduced from `866` total missing entries (`Cabin`: 687, `Age`: 177, `Embarked`: 2) to **`0`** across all cleaned columns.
- **Train-Only Imputation Check:** `SimpleImputer` learned `Age` median `28.50` strictly from `X_train` (vs. `28.00` overall), confirming zero test-set leakage.
- **Scaling Comparison (`X_train`):**
  - `StandardScaler` produced `mean = 0.000`, `std = 1.001`, with `Fare` reaching `10.005`.
  - `MinMaxScaler` rescaled values to `[0.000, 1.000]`, compressing `Fare` to a mean of `0.062` due to extreme high-fare outliers.
- **Outlier Removal Impact on `Fare`:**
  - **Records:** `891` → `775` (`116` records / `13.02%` removed above IQR upper bound `65.63`)
  - **Mean:** `32.204` → `17.822`
  - **Median:** `14.454` → `13.000`
  - **Std Dev:** `49.693` → `13.578`
  - **Max:** `512.329` → `65.000`
  - **Skewness:** `4.787` → `1.431`

### Visualizations
| Missing Values | Before vs. After Cleaning & Outlier Removal |
|---|---|
| ![Missing Values](screenshots/01_missing_values.png) | ![Before and After](screenshots/05_before_after_comparison.png) |

| Numerical Distributions | Categorical Distributions |
|---|---|
| ![Numerical Distributions](screenshots/02_numerical_distributions.png) | ![Categorical Distributions](screenshots/03_categorical_distributions.png) |

![Outlier Boxplots](screenshots/04_outlier_boxplots.png)

---

## 8. How to Run the Project
1. **Open a terminal** inside `Task-1-Data-Cleaning/`:
   ```powershell
   cd Task-1-Data-Cleaning
   ```
2. **Create and activate a Python virtual environment** (Python 3.11 recommended):
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Run the notebook:**
   - Open `notebooks/data_cleaning.ipynb` in **VS Code** (select the `.venv` Python kernel) and click **Run All**, **or** run via terminal:
   ```powershell
   jupyter nbconvert --to notebook --execute --inplace notebooks/data_cleaning.ipynb
   ```

---

## 9. Key Learnings
- Raw datasets almost always require inspecting missingness, types, and skewness before choosing an imputation strategy.
- Even "missingness" itself can carry predictive value (e.g., `Has_Cabin`).
- Always split data into train and test sets **before** fitting imputers, encoders, or scalers to prevent **data leakage**.
- Statistical outlier rules like IQR should be paired with domain understanding—never delete rows blindly without checking what they represent.

---

## 10. Interview Preparation (Q&A)

1. **What are the different types of missing data?**
   - **MCAR (Missing Completely at Random):** Missingness has no relationship to any observed or unobserved data (e.g., a sensor randomly drops a reading).
   - **MAR (Missing at Random):** Missingness depends on *other observed features* (e.g., `Cabin` missingness on the Titanic strongly relates to `Pclass`).
   - **MNAR (Missing Not at Random):** Missingness depends on the *missing value itself* (e.g., high-income respondents refusing to report income).

2. **How do you handle categorical variables?**
   - **One-Hot Encoding** for nominal categories with no order (`Sex`, `Embarked`).
   - **Ordinal / Label Encoding** only when categories have a meaningful rank (`Low < Medium < High`).
   - **Frequency / Target Encoding** (fit strictly on training folds) for high-cardinality categories.

3. **What is the difference between normalization and standardization?**
   - **Normalization (Min-Max Scaling):** Rescales values to a fixed range, typically `[0, 1]`, using $(x - x_{\min}) / (x_{\max} - x_{\min})$. Sensitive to outliers.
   - **Standardization (Z-Score Scaling):** Centers values at `mean = 0` and `std = 1` using $(x - \mu) / \sigma$. Less affected by outliers and preferred for Logistic Regression, SVM, and PCA.

4. **How do you detect outliers?**
   - **Visual methods:** Boxplots, scatter plots, and histograms.
   - **Statistical methods:** **IQR rule** ($< Q_1 - 1.5\cdot\text{IQR}$ or $> Q_3 + 1.5\cdot\text{IQR}$), **Z-score** ($|z| > 3$ for roughly normal data), and model-based detectors like **Isolation Forest** or **DBSCAN**.

5. **Why is preprocessing important in ML?**
   - Most ML algorithms cannot handle `NaN`s or raw strings, and unscaled features cause large-magnitude columns (like `Fare`) to dominate distance/gradient calculations. Proper preprocessing improves convergence speed, numerical stability, and model accuracy.

6. **What is one-hot encoding vs. label encoding?**
   - **Label Encoding** assigns integers (`0, 1, 2, ...`) to categories in one column—compact, but introduces an artificial numeric order that misleads linear/distance models on nominal data.
   - **One-Hot Encoding** creates a binary `0/1` column per category—avoids false ordering, though it increases feature dimensionality for high-cardinality columns.

7. **How do you handle data imbalance?**
   - **Resampling (on training data only):** Undersampling the majority class, oversampling the minority class, or generating synthetic samples with **SMOTE**.
   - **Algorithmic adjustments:** Setting `class_weight="balanced"` in models like Logistic Regression / Random Forest, tuning decision thresholds, and evaluating with **F1-score, Precision-Recall AUC, or ROC-AUC** instead of raw accuracy.

8. **Can preprocessing affect model accuracy?**
   - **Yes—significantly.** Good preprocessing (handling outliers, encoding properly, scaling features for KNN/SVM/Logistic Regression, preventing data leakage) boosts generalization accuracy. Conversely, bad preprocessing (blindly dropping useful rows, label-encoding nominal features for linear models, or leaking test statistics) degrades performance or produces misleading scores.
