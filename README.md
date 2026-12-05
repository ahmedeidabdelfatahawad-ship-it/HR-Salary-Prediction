# Employee Salary Prediction Using Linear Regression

An end-to-end machine learning project that predicts employee salaries (`salary`) from HR and performance attributes using **Linear Regression** in Python.

## Dataset

- **File:** `hr_salary_data.csv`
- **Raw Dimensions:** 10,000 rows × 10 columns (9,965 rows after removing 35 duplicate records)
- **Target Variable:** `salary` (continuous numerical variable)

| Column | Type | Description |
|---|---|---|
| `department` | Nominal | Employee department |
| `job_level` | Ordinal | Seniority level (`Junior < Mid < Senior < Lead < Manager`) |
| `education_level` | Ordinal | Highest education (`High School < Diploma < Bachelor < Master < PhD`) |
| `years_experience` | Numerical | Total years of professional experience |
| `years_at_company` | Numerical | Years at the current company |
| `performance_rating` | Numerical | Performance rating |
| `overtime_hours` | Numerical | Average monthly overtime hours |
| `certifications` | Numerical | Number of professional certifications |
| `remote_work` | Nominal | Work arrangement (`On-site`, `Hybrid`, `Remote`) |
| `salary` | Target | Employee salary |

## Project Workflow

1. **Data Loading & Understanding:** Inspected shape, data types, descriptive statistics, and separated numerical vs. categorical columns.
2. **Data Quality Assessment:** Checked missing values across columns, removed 35 duplicate rows, and verified `salary` suitability for regression.
3. **Exploratory Data Analysis (EDA):** Visualized salary distribution, experience vs. salary trend, salary by department and job level, and numerical correlations.
4. **Train/Test Split:** Split data into 80% training (`7,972` rows) and 20% testing (`1,993` rows) with `random_state=42`.
5. **Leakage-Free Preprocessing:**
   - **Imputation:** `SimpleImputer(strategy="median")` for numerical features and `SimpleImputer(strategy="most_frequent")` for categorical features, fitted on training data only.
   - **Encoding:** `OrdinalEncoder` for ordered features (`job_level`, `education_level`) and `OneHotEncoder(handle_unknown="ignore")` for nominal features (`department`, `remote_work`).
   - **Scaling:** `StandardScaler` applied to numerical and ordinal features (fitted on training data only), leaving one-hot binary columns unscaled.
6. **Modeling & Evaluation:** Built a baseline `LinearRegression` model, evaluated with MAE, MSE, RMSE, R², and Adjusted R² (both Scikit-learn and manual NumPy implementations), and checked train vs. test generalization.
7. **Feature Selection & Final Model:** Analyzed feature correlations and multicollinearity, trained the final model on selected features, interpreted coefficients, plotted actual vs. predicted salaries, and predicted salaries for new hypothetical employees.

## Tech Stack

- Python 3
- `numpy`, `pandas`
- `matplotlib`, `seaborn`
- `scikit-learn`

## Repository Contents

- `HR_Salary.ipynb` — Complete Jupyter Notebook covering all analysis, preprocessing, modeling, and evaluation steps.
- `hr_salary_data.csv` — HR employee salary dataset.
- `README.md` — Project overview and documentation.
