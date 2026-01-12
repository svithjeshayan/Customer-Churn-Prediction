# 🔄 Customer Churn Prediction System

A production-ready **Customer Churn Prediction** system with a strong focus on **business value**, not just model performance. This project simulates a real-world use case where data science directly supports revenue-impacting decisions.

> **At scale, this system enables proactive retention with positive ROI even under conservative assumptions.**

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📖 Full Documentation

For a detailed deep-dive into the methodology, model interpretation, and comprehensive business impact analysis, please refer to the **[Project Report](PROJECT_REPORT.md)**.

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Business Objectives](#-business-objectives)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Business Assumptions & ROI](#-business-assumptions--roi)
- [Model Performance](#-model-performance)
- [Dashboard Features](#-dashboard-features)
- [Key Findings](#-key-findings)

---

## 🎯 Problem Statement

### Business Problem

Customer churn leads to significant revenue loss. Instead of reacting after customers leave, the goal is to identify customers at high risk of churn in advance and take preventive action.

### Data Science Objective

Use historical customer data to predict whether a customer is likely to churn.

![Churn Distribution](churn_distribution.png)
_Figure 1: Distribution of Churn in the Dataset_

### Business Objective

Use model predictions to guide a targeted retention strategy (offering a discount) and quantify the expected profit or loss of that strategy.

---

## 💼 Business Objectives

This project delivers:

1. **Predictive Model** - Identifies customers at high risk of churning
2. **Business Value Quantification** - Translates predictions into dollar impact
3. **Actionable Recommendations** - Clear guidance for each customer
4. **Stakeholder Dashboard** - Decision-focused, non-technical interface

![Business Impact Analysis](business_impact.png)
_Figure 2: Analysis of Business Impact and Profitability_

---

## 📁 Project Structure

```
customer-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Dataset
├── notebooks/
│   └── Customer_Churn_Analysis.ipynb           # EDA & Modeling
├── app.py                                       # Streamlit Dashboard
├── model.pkl                                    # Trained XGBoost model
├── scaler.pkl                                   # Feature scaler
├── feature_names.pkl                            # Feature column names
├── business_params.pkl                          # Business assumptions
├── requirements.txt                             # Python dependencies
├── PROJECT_REPORT.md                            # Detailed Project Report
└── README.md                                    # This file
```

---

## 🚀 Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Setup

1. **Clone the repository**

   ```bash
   cd "e:\My Projects\Customer Churn Prediction"
   ```

2. **Create virtual environment (recommended)**

   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## ⚡ Quick Start

### Step 1: Run the Analysis Notebook

```bash
cd notebooks
jupyter notebook Customer_Churn_Analysis.ipynb
```

Run all cells to:

- Perform exploratory data analysis
- Train and compare models (Logistic Regression, Random Forest, XGBoost)
- Calculate business metrics
- Export the trained model

### Step 2: Launch the Dashboard

```bash
cd ..
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`

---

## 📊 Business Assumptions & ROI

These assumptions are clearly documented and used consistently:

| Parameter                    | Value     | Justification                     |
| ---------------------------- | --------- | --------------------------------- |
| **Average Monthly Revenue**  | $64.76    | Calculated from dataset           |
| **Discount Percentage**      | 20%       | Industry standard retention offer |
| **Customer Lifetime Target** | 12 months | Conservative 1-year retention     |
| **Discount Duration**        | 3 months  | Limited-time intervention         |

### Profit/Loss Matrix

| Prediction | Actual        | Outcome                 | Financial Impact |
| ---------- | ------------- | ----------------------- | ---------------- |
| Churn      | Churn (TP)    | ✅ Saved with discount  | +$738.26         |
| No Churn   | No Churn (TN) | ✅ No action            | $0               |
| Churn      | No Churn (FP) | ⚠️ Unnecessary discount | -$38.86          |
| No Churn   | Churn (FN)    | ❌ Lost customer        | -$777.12         |

> **Key Insight:** Missing a churner costs **20x more** than an unnecessary discount!

### Sensitivity Analysis

Our analysis shows the strategy offers **robust profitability**:

- Even with a conservative **30% save rate**, the system yields a positive net profit.
- It remains profitable as long as the intervention saves at least ~5% of targeted churners.

---

## 📈 Model Performance

Three models were trained and compared:

| Model               | Accuracy | Precision | Recall | ROC-AUC |
| ------------------- | -------- | --------- | ------ | ------- |
| Logistic Regression | ~80%     | ~65%      | ~55%   | ~83%    |
| Random Forest       | ~79%     | ~63%      | ~47%   | ~82%    |
| **XGBoost**         | ~81%     | ~66%      | ~53%   | ~85%    |

![Model Comparison](model_comparison.png)
_Figure 3: Comparison of ROC Curves across models_

### Why XGBoost?

- Highest ROC-AUC score
- Best balance of precision and recall
- Highest expected net profit in business simulation

![Confusion Matrices](confusion_matrices.png)
_Figure 4: Confusion Matrices for evaluated models_

---

## 🖥️ Dashboard Features

### 1. Key Metrics View

- Total customers and churn rate
- High-risk customer count
- Expected net profit vs no-intervention baseline
- Interactive visualizations

### 2. Model Performance View

- Confusion matrix analysis
- ROC curve visualization (Decision Threshold Optimization)
- Metric explanations

### 3. Customer Prediction

- Real-time churn probability
- Clear recommendation: **"Offer Discount"** or **"No Action Required"**
- Risk factor analysis
- Support for rapid decision-making

---

## 🔍 Key Findings

### High-Risk Indicators

1. **Month-to-month contract** - Highest churn rate (~43%)
2. **Fiber optic internet** - Higher churn than DSL
3. **Electronic check payment** - Correlated with churn
4. **Short tenure** - New customers churn more
5. **No tech support/security** - Higher risk segment

![Feature Importance](feature_importance.png)
_Figure 5: Feature Importance identifying key churn drivers_

### Additional Insights

![Charges Distribution](charges_distribution.png)
_Figure 6: Distribution of Monthly Charges by Churn Status_

### Business Recommendations

1. Promote annual contracts with incentives
2. Improve fiber optic service quality
3. Encourage automatic payment methods
4. Focus retention on first 12 months
5. Bundle tech support with internet services

---

## 📜 License

This project is licensed under the MIT License.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📞 Contact

For questions or feedback, please open an issue in this repository.

---

<div align="center">
  <b>Built with ❤️ for Business-Driven Data Science</b>
</div>
