# Diabetic Patient 30-Day Readmission Prediction

A machine learning classification project using **Logistic Regression** to predict whether diabetic patients will be readmitted to the hospital within 30 days (`diabetic_data.csv`).

## Key Steps
- **Data Cleaning:** Replaced `?` values with `NaN`, checked duplicates, and imputed missing values with the median.
- **Feature Engineering:** Created binary target `readmitted_30`, summed prior visits into `total_previous_visits`, grouped ICD-9 codes (`diag_1`) into `diagnosis_group`, and parsed numeric `age` values.
- **Preprocessing:** Stratified 80/20 train-test split, one-hot encoding (`gender`, `diagnosis_group`), and `StandardScaler`.
- **Model:** L2-regularized `LogisticRegression` (`C=1.0`, `max_iter=1000`).

## Results
- **Accuracy:** 88.70% | **Precision:** 51.02% | **Recall:** 1.42% | **F1 Score:** 2.77% | **ROC-AUC:** 63.55%

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## Run
Place `diabetic_data.csv` in the project folder and run the notebook in Jupyter Notebook or Google Colab.
```[cite: 6]
