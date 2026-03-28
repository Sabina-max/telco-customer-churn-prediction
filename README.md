# Telco Customer Churn Prediction

## Project Overview
This repository contains an end-to-end Machine Learning pipeline to predict customer attrition (churn) for a telecommunications company. The goal is to identify high-risk customers to enable proactive retention strategies.

## Key Features
*   **Advanced Feature Engineering:** Developed new metrics such as `AvgMonthlyRevenue` and `NumServices` to capture customer behavior.
*   **Robust Preprocessing:** Implemented `ColumnTransformer` for automated scaling of numerical data and one-hot encoding of categorical variables.
*   **Imbalance Handling:** Utilized XGBoost's `scale_pos_weight` to address class imbalance effectively without data leakage.
*   **Hyperparameter Tuning:** Optimized the model using `GridSearchCV` with a focus on the F1-score.

## Tech Stack
*   **Language:** Python 3.x
*   **Libraries:** Pandas, NumPy, Scikit-Learn, XGBoost
*   **Visualization:** Matplotlib, Seaborn

## Model Performance
The final model (XGBoost) achieved the following results on the test set:

*   **ROC-AUC Score:** 0.8406
*   **Recall (Class 1):** 0.81
*   **F1-Score (Class 1):** 0.62

*Insight: The model prioritizes Recall (0.81) to ensure that the majority of churning customers are identified, which is critical for business retention costs.*

## How to Run
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
