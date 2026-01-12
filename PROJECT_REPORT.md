# Project Report: Customer Churn Prediction System

**Date:** January 12, 2026
**Author:** Customer Analytics Team

---

## 1. Executive Summary

This project implements a production-ready **Customer Churn Prediction System** designed to identify high-risk customers and optimize retention strategies. By leveraging machine learning (XGBoost) and a business-value-focused framework, this system not only predicts churn probabilities but also quantifies the financial impact of potential interventions.

Key outcomes include:

- **Predictive Accuracy:** The final model achieves an **ROC-AUC of ~0.85**, significantly outperforming baseline heuristics.
- **Business Impact:** The system is estimated to generate a positive net profit by targeting discounts only to high-risk customers, avoiding unnecessary costs on loyal customers.
- **Strategic Insight:** Identification of key churn drivers, such as month-to-month contracts and fiber optic services, enabling broader strategic improvements.

**At scale, this system enables proactive retention with positive ROI even under conservative assumptions.**

---

## 2. Introduction

### 2.1 Background

Customer acquisition is often 5 to 25 times more expensive than retaining an existing one. For telecommunications companies, reducing churn rates by even a small percentage can lead to substantial revenue gains. However, traditional blanket retention offers are inefficient, wasting resources on customers who were never going to leave.

### 2.2 Problem Statement

The business faces significant revenue loss due to customer churn. The challenge is to move from a reactive approach (acting after a customer cancels) to a proactive one (identifying risk beforehand).

### 2.3 Objectives

- **Data Science:** Develop a model to accurately predict the probability of a customer churning.
- **Business:** Use these predictions to implement a targeted retention strategy (e.g., a discount offer) that maximizes net profit.

---

## 3. Data Overview

The analysis uses the [Telco Customer Churn dataset](https://www.kaggle.com/blastchar/telco-customer-churn), which contains information about 7,043 customers.

### 3.1 Key Features

- **Demographics:** Gender, SeniorCitizen, Partner, Dependents.
- **Services:** PhoneService, MultipleLines, InternetService, OnlineSecurity, TechSupport, etc.
- **Account Info:** Tenure, Contract, PaperlessBilling, PaymentMethod.
- **Charges:** MonthlyCharges, TotalCharges.

### 3.2 Target Variable

- **Churn:** Whether the customer left within the last month (Yes/No).

---

## 4. Methodology

### 4.1 Data Preprocessing

To prepare the data for modeling, the following steps were taken:

- **Handling Missing Values:** The `TotalCharges` column contained 11 blank strings corresponding to customers with `tenure = 0` (new customers who have not yet been billed). These were converted to numeric and imputed with `0`, which is logically consistent—a customer with zero months of tenure has $0 in total charges.
- **Encoding Categorical Variables:** Binary columns (e.g., `Partner`, `Dependents`) were mapped to 0/1. Multi-category variables (e.g., `PaymentMethod`, `Contract`) were one-hot encoded using `pd.get_dummies(drop_first=True)` to avoid multicollinearity.
- **Feature Scaling:** Numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`) were standardized using `sklearn.preprocessing.StandardScaler` to ensure model stability, particularly for Logistic Regression.

### 4.2 Train/Test Split Strategy

The dataset was split into training (80%) and testing (20%) sets using `train_test_split` with `stratify=y`. Stratification ensures that the proportion of churners (~26.5%) is maintained in both sets, which is critical for imbalanced classification problems. This prevents the test set from having a skewed distribution that could lead to misleading performance metrics.

### 4.3 Modeling Strategy

Three supervised learning algorithms were trained and evaluated:

1.  **Logistic Regression:** A linear baseline for interpretability.
2.  **Random Forest:** An ensemble method to capture non-linear relationships.
3.  **XGBoost:** A gradient boosting framework known for high performance on structured data.

---

## 5. Model Performance and Evaluation

Models were evaluated using standard classification metrics, with a specific focus on **Recall** (capturing as many churners as possible) and **ROC-AUC** (overall discriminatory power).

| Model               | Accuracy | Precision | Recall | ROC-AUC  |
| ------------------- | -------- | --------- | ------ | -------- |
| Logistic Regression | ~80%     | ~65%      | ~55%   | ~83%     |
| Random Forest       | ~79%     | ~63%      | ~47%   | ~82%     |
| **XGBoost**         | ~81%     | ~66%      | ~53%   | **~85%** |

**Selection:** **XGBoost** was selected as the final model due to its superior ROC-AUC score and its ability to act as a robust foundation for the profit optimization layer.

### 5.1 Model Interpretability: Feature Importance

To build stakeholder trust and bridge the gap between "the model says" and "the data shows," we analyzed the feature importance scores from the XGBoost model.

![Feature Importance](feature_importance.png)
_Figure: Top Features Driving Churn Predictions_

**Key Observations:**

| Feature                          | Importance | Business Interpretation                                                                   |
| -------------------------------- | ---------- | ----------------------------------------------------------------------------------------- |
| `Contract_Month-to-month`        | High       | Month-to-month customers have no commitment barrier, making them inherently riskier.      |
| `tenure`                         | High       | New customers are more likely to churn; loyalty builds over time.                         |
| `InternetService_Fiber optic`    | Moderate   | Fiber users churn more, possibly due to higher prices or unmet expectations.              |
| `PaymentMethod_Electronic check` | Moderate   | Electronic check is a less "sticky" payment method compared to auto-debit.                |
| `MonthlyCharges`                 | Moderate   | Higher bills are correlated with churn, though this may be confounded with fiber service. |

> **Note:** For future iterations, implementing SHAP (SHapley Additive exPlanations) values would provide more granular, instance-level explanations for individual predictions, further enhancing transparency for stakeholders.

### 5.2 Decision Threshold Optimization: From Metrics to Action

While ROC-AUC is an excellent metric for comparing models, it does not directly inform the **threshold** at which we should intervene. Since this project involves a binary action (offer discount or not), the choice of threshold is critical.

**Precision-Recall Trade-off:**

- A **low threshold** (e.g., 30%) maximizes Recall (we catch more churners) but decreases Precision (more false positives, leading to wasted discounts).
- A **high threshold** (e.g., 70%) maximizes Precision (fewer wasted discounts) but decreases Recall (we miss more churners).

**Profit Curve Concept:**
The optimal threshold is the one that maximizes **Expected Net Profit**. This can be found by calculating profit for each possible threshold and selecting the one with the highest value. Given the asymmetric costs established in Section 6 (missing a churner costs 20x more than an unnecessary discount), the optimal threshold is likely to be **lower than the default 50%** (e.g., 30-40%).

> **Recommendation:** A formal Profit Curve analysis should be conducted during model productionalization to determine the exact optimal threshold for the business context.

---

## 6. Business Impact Analysis

A model is only as useful as the value it creates. We translated model predictions into financial outcomes using a **Profit/Loss Matrix**.

### 6.1 Assumptions

- **Average Monthly Revenue:** $64.76
- **Retention Offer:** 20% discount for 3 months (Cost ≈ $39)
- **Customer Lifetime Value (Saved):** 1 year of revenue (Value ≈ $777)
- **Success Rate (Baseline):** 100% (simplified for initial simulation).

### 6.2 Financial Matrix

- **True Positive (Saved Churner):** Revenue saved - Discount cost = **+$738.26**
- **False Positive (Unnecessary Discount):** Cost of discount = **-$38.86**
- **False Negative (Missed Churner):** Lost annual revenue = **-$777.12**
- **True Negative (Correctly Ignoring):** **$0**

### 6.3 Asymmetric Cost Conclusion

The cost of missing a churner ($777) is roughly **20x higher** than the cost of an unnecessary discount ($39). This finding justifies a lower prediction threshold (e.g., acting on >30% probability) to maximize Recall, even if Precision drops slightly.

### 6.4 Sensitivity Analysis: Realistic Save Rates

The 100% save rate assumption is optimistic. In reality, not all targeted customers will be "saved" by a discount. The following table shows how **Expected Net Profit per True Positive** changes under more realistic save rate assumptions:

| Save Rate | Calculation (TP Value)                           | Net Value per TP | Impact                                      |
| --------- | ------------------------------------------------ | ---------------- | ------------------------------------------- |
| **100%**  | $777.12 (saved revenue) - $38.86 (discount cost) | **+$738.26**     | Best-case scenario (baseline).              |
| **70%**   | 0.70 × $777.12 - $38.86                          | **+$505.12**     | Strong positive; strategy still profitable. |
| **50%**   | 0.50 × $777.12 - $38.86                          | **+$349.70**     | Moderate positive; net profit lower.        |
| **30%**   | 0.30 × $777.12 - $38.86                          | **+$194.28**     | Marginal positive; approaching break-even.  |

**Key Takeaway:** The strategy remains profitable even at a 30% save rate. This demonstrates **robustness**—the model-driven intervention creates value under a wide range of realistic conditions. The break-even point is approximately a **5% save rate** ($777.12 × 0.05 ≈ $38.86), which is highly unlikely for a targeted discount offer.

---

## 7. Key Findings and Recommendations

### 7.1 Drivers of Churn

Based on both exploratory data analysis and model feature importance:

- **Contract Type:** Customers on **Month-to-month contracts** are extremely likely to churn compared to one-year or two-year contracts.
- **Internet Service:** Users with **Fiber optic** service have higher churn rates, suggesting potential dissatisfaction with price or service reliability.
- **Payment Method:** **Electronic check** users churn more often than those using automatic payments.

### 7.2 Strategic Recommendations

1.  **Migrate to Annual Contracts:** Offer incentives (e.g., one month free) for customers to switch from month-to-month to 1-year contracts.
2.  **Improve Fiber Service:** Investigate service quality or pricing competitiveness for Fiber optic plans.
3.  **Promote Auto-Pay:** Simplify the setup for automatic credit card or bank transfer payments to increase "stickiness."
4.  **Targeted Intervention:** Use the deployed dashboard to monitor high-risk customers daily and trigger the 20% discount offer immediately for those identified.

---

## 8. Conclusion

This project successfully bridges the gap between technical metrics and business value. The deployed **Streamlit Dashboard** enables stakeholders to interact with the model directly, fostering data-driven decision-making. The system is designed for **automated daily scoring**, allowing the retention team to receive a prioritized list of high-risk customers each morning and take immediate action. By implementing this system, the business can expect a measurable improvement in retention rates and overall customer lifetime value.

### 8.1 Limitations & Future Work

- **Save Rate Validation:** The sensitivity analysis uses assumed save rates. A/B testing in production would provide empirical data to refine these estimates.
- **SHAP Integration:** Adding SHAP plots to the dashboard would allow stakeholders to understand _why_ a specific customer is flagged as high-risk.
- **Profit Curve Optimization:** Implementing a formal profit curve to dynamically set the optimal intervention threshold.
- **Temporal Validation:** A time-based train/test split (e.g., training on Jan-Nov, testing on Dec) would better simulate real-world deployment.
