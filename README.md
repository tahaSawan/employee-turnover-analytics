# Employee Turnover Analytics

A end-to-end Machine Learning project for **Portobello Tech** that predicts employee turnover, identifies key drivers of attrition, and recommends targeted HR retention strategies.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Methodology](#methodology)
  - [Step 1: Data Quality Checks](#step-1-data-quality-checks)
  - [Step 2: Exploratory Data Analysis](#step-2-exploratory-data-analysis-eda)
  - [Step 3: Employee Clustering](#step-3-employee-clustering)
  - [Step 4: Pre-processing & SMOTE](#step-4-data-pre-processing--smote)
  - [Step 5: Model Training](#step-5-model-training--cross-validation)
  - [Step 6: Model Evaluation](#step-6-model-evaluation--selection)
  - [Step 7: Retention Strategies](#step-7-retention-strategies)
- [Results Summary](#results-summary)
- [Key Findings](#key-findings)
- [Technologies Used](#technologies-used)
- [Future Improvements](#future-improvements)
- [References](#references)

---

## Overview

Employee turnover is costly — replacing a single employee can cost **6–9 months of their salary** in recruitment, onboarding, and lost productivity. Portobello Tech's HR department wants to use historical evaluation data to:

1. Understand **why** employees leave
2. **Predict** who is likely to leave next
3. Deploy **proactive retention strategies** before resignations happen

This project delivers a complete ML pipeline — from raw data exploration to actionable HR risk zones — implemented in a well-documented Jupyter Notebook.

---

## Problem Statement

| Aspect | Detail |
|--------|--------|
| **Company** | Portobello Tech |
| **Goal** | Predict employee turnover (`left = 1`) |
| **Type** | Binary classification |
| **Challenge** | Class imbalance (~16.6% turnover rate) |
| **Success Criteria** | High Recall — catch as many at-risk employees as possible |

---

## Dataset

**Source:** Modified from the [Kaggle HR Analytics Dataset](https://www.kaggle.com/liujiaqi/hr-comma-sepcsv)

| Column | Description |
|--------|-------------|
| `satisfaction_level` | Employee satisfaction score (0–1) |
| `last_evaluation` | Last performance evaluation score (0–1) |
| `number_project` | Number of projects worked on |
| `average_montly_hours` | Average monthly working hours |
| `time_spend_company` | Years spent at the company |
| `Work_accident` | 0 = no accident, 1 = accident during tenure |
| `left` | **Target** — 0 = stayed, 1 = left |
| `promotion_last_5years` | Promotions in the last 5 years |
| `sales` | Department (e.g., sales, IT, HR) |
| `salary` | Salary level (low / medium / high) |

**Dataset Stats (after deduplication):**
- **11,991** employee records
- **10** features + 1 target
- **0** missing values
- **16.60%** turnover rate

---

## Project Structure

```
Employee Turnover Analytics/
│
├── HR_comma_sep.csv                    # Raw dataset
├── Employee_Turnover_Analytics.ipynb   # Main analysis notebook
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation (this file)
│
└── screenshots/                        # Result visualizations for README
    ├── 01_turnover_distribution.png
    ├── 02_correlation_heatmap.png
    ├── 03_distribution_plots.png
    ├── 04_distributions_by_turnover.png
    ├── 05_project_count_analysis.png
    ├── 06_kmeans_clustering.png
    ├── 07_cv_f1_comparison.png
    ├── 08_classification_report_lr.png
    ├── 09_classification_report_rf.png
    ├── 10_classification_report_gb.png
    ├── 11_roc_curves.png
    ├── 12_confusion_matrices.png
    ├── 13_turnover_probability_distribution.png
    └── 14_risk_zone_distribution.png
```

---

## Setup & Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/<your-username>/employee-turnover-analytics.git
cd employee-turnover-analytics

# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install required packages
pip install -r requirements.txt
```

---

## How to Run

1. Open the project folder in VS Code or Jupyter Lab
2. Launch the notebook:

```bash
jupyter notebook Employee_Turnover_Analytics.ipynb
```

3. Run all cells sequentially (`Cell → Run All`)
4. Ensure `HR_comma_sep.csv` is in the same directory as the notebook

---

## Methodology

The project follows a structured 7-step pipeline. Each step is documented with Markdown explanations and commented code in the notebook.

---

### Step 1: Data Quality Checks

Verified data integrity before any analysis:
- Checked for **missing values** → None found
- Checked for **duplicate rows** → Removed duplicates (14,999 → 11,991 rows)
- Reviewed data types and summary statistics

![Turnover Distribution](screenshots/01_turnover_distribution.png)

*Figure 1: Class distribution showing imbalanced target variable (83.4% stayed vs 16.6% left)*

---

### Step 2: Exploratory Data Analysis (EDA)

#### 2.1 Correlation Matrix

A heatmap reveals linear relationships between numerical features and turnover.

![Correlation Heatmap](screenshots/02_correlation_heatmap.png)

*Figure 2: `satisfaction_level` has the strongest negative correlation with turnover*

**Top correlations with `left`:**
| Feature | Correlation |
|---------|-------------|
| `satisfaction_level` | **-0.39** (strong negative) |
| `time_spend_company` | +0.20 |
| `number_project` | +0.23 |
| `average_montly_hours` | +0.21 |

#### 2.2 Distribution Plots

![Distribution Plots](screenshots/03_distribution_plots.png)

*Figure 3: Distributions of satisfaction, evaluation, and working hours*

![Distributions by Turnover](screenshots/04_distributions_by_turnover.png)

*Figure 4: Employees who left tend to have lower satisfaction and longer working hours*

#### 2.3 Project Count Analysis

![Project Count Analysis](screenshots/05_project_count_analysis.png)

*Figure 5: Turnover peaks at 2 projects (under-challenged) and 6–7 projects (overloaded)*

**Inference:** Both extremes of project allocation — too few (2) or too many (6–7) — are associated with higher attrition. A moderate load of 3–5 projects correlates with better retention.

---

### Step 3: Employee Clustering

K-Means clustering (k=3) was applied **only to employees who left**, using `satisfaction_level` and `last_evaluation` as features.

![K-Means Clustering](screenshots/06_kmeans_clustering.png)

*Figure 6: Three distinct clusters of departing employees*

| Cluster | Count | Avg Satisfaction | Avg Evaluation | Profile |
|---------|-------|-----------------|----------------|---------|
| **0** | 902 | 0.41 | 0.52 | Dissatisfied & underperforming |
| **1** | 555 | 0.81 | 0.91 | Satisfied high performers leaving for external opportunities |
| **2** | 534 | 0.11 | 0.87 | Dissatisfied but high-performing — likely **burnout** |

**Key Insight:** Not all leavers are the same. Retention strategies must be tailored to each cluster.

---

### Step 4: Data Pre-processing & SMOTE

| Step | Action | Details |
|------|--------|---------|
| **4.1** | Encode categoricals | `pd.get_dummies()` on `sales` and `salary` |
| **4.2** | Train-test split | 80:20 stratified split, `random_state=123` |
| **4.3** | SMOTE | Upsampled minority class in training set only |

> **Important:** SMOTE is applied only on training data to prevent data leakage into the test set.

**Before SMOTE:** ~914 left / ~4,679 stayed (train)  
**After SMOTE:** ~4,679 left / ~4,679 stayed (balanced)

---

### Step 5: Model Training & Cross-Validation

Three classifiers were trained with **5-fold stratified cross-validation**:

| Model | Description |
|-------|-------------|
| Logistic Regression | Linear baseline classifier |
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Sequential boosting ensemble |

![CV F1 Comparison](screenshots/07_cv_f1_comparison.png)

*Figure 7: Mean 5-fold CV F1 scores across models*

#### Classification Reports

![Logistic Regression Report](screenshots/08_classification_report_lr.png)
*Figure 8a: Logistic Regression*

![Random Forest Report](screenshots/09_classification_report_rf.png)
*Figure 8b: Random Forest*

![Gradient Boosting Report](screenshots/10_classification_report_gb.png)
*Figure 8c: Gradient Boosting*

---

### Step 6: Model Evaluation & Selection

#### 6.1 ROC / AUC Curves

![ROC Curves](screenshots/11_roc_curves.png)

*Figure 9: ROC curves — Gradient Boosting achieves the highest AUC*

#### 6.2 Confusion Matrices

![Confusion Matrices](screenshots/12_confusion_matrices.png)

*Figure 10: Confusion matrices for all three models on the test set*

#### 6.3 Recall vs Precision — Which Matters More?

> **Recall is more critical** for this HR use case.

| Scenario | Cost |
|----------|------|
| **False Negative** (missed leaver) | High — lost employee, recruitment costs, knowledge drain |
| **False Positive** (false alarm) | Low — unnecessary retention conversation, employee feels valued |

The HR team's priority is catching **as many at-risk employees as possible**, making **Recall** and **AUC** the primary selection metrics.

---

### Step 7: Retention Strategies

The best model (**Gradient Boosting**) predicts turnover probability for each test-set employee. Employees are categorized into four risk zones:

| Zone | Probability | Color | Employees (Test Set) |
|------|------------|-------|---------------------|
| **Safe Zone** | < 20% | 🟢 Green | 1,851 |
| **Low-Risk Zone** | 20% – 60% | 🟡 Yellow | 150 |
| **Medium-Risk Zone** | 60% – 90% | 🟠 Orange | 59 |
| **High-Risk Zone** | > 90% | 🔴 Red | 339 |

![Turnover Probability Distribution](screenshots/13_turnover_probability_distribution.png)

*Figure 11: Distribution of predicted turnover probabilities with risk zone thresholds*

![Risk Zone Distribution](screenshots/14_risk_zone_distribution.png)

*Figure 12: Employee count per risk zone*

#### Retention Strategies by Zone

**🟢 Safe Zone (< 20%)**
- Maintain engagement with regular positive feedback
- Offer career development and mentorship programs
- Include in leadership pipeline planning

**🟡 Low-Risk Zone (20% – 60%)**
- Quarterly manager check-ins
- Review workload distribution
- Provide skill development opportunities
- Recognize contributions through awards/bonuses

**🟠 Medium-Risk Zone (60% – 90%)**
- Immediate HR one-on-one intervention
- Rebalance project load to prevent burnout
- Discuss promotion timeline and career path
- Offer salary review or compensation adjustment

**🔴 High-Risk Zone (> 90%)**
- Urgent retention package (counter-offer, promotion, bonus)
- Executive-level meeting to show company commitment
- Immediate workload reduction and mandatory time-off
- Fast-track promotion for high performers

---

## Results Summary

| Model | CV F1 (Mean) | AUC | Precision (Left) | Recall (Left) | F1 (Left) |
|-------|-------------|-----|-----------------|--------------|----------|
| Logistic Regression | 0.856 | 0.812 | 0.451 | 0.591 | 0.511 |
| Random Forest | 0.979 | 0.974 | 0.945 | 0.907 | 0.926 |
| **Gradient Boosting** ✅ | **0.966** | **0.979** | **0.871** | **0.917** | **0.893** |

**Best Model: Gradient Boosting Classifier**
- Highest AUC (0.979) — excellent discrimination ability
- Highest Recall for leavers (0.917) — catches 91.7% of employees who will leave
- Selected as the production model for retention risk scoring

---

## Key Findings

1. **Satisfaction is the #1 turnover driver** — employees with satisfaction below 0.5 are far more likely to leave
2. **Workload extremes cause attrition** — both under-assignment (2 projects) and overload (6–7 projects) spike turnover
3. **Long hours signal burnout** — employees working 200+ hours/month have significantly higher leave rates
4. **Three distinct leaver profiles** exist — requiring different retention approaches (burnout vs. disengagement vs. external pull)
5. **Gradient Boosting** outperforms other models with 97.9% AUC and 91.7% recall
6. **398 employees** in the test set fall into Medium/High risk zones and need proactive HR intervention

---

## Technologies Used

| Category | Tools |
|----------|-------|
| **Language** | Python 3 |
| **Data Manipulation** | pandas, numpy |
| **Visualization** | matplotlib, seaborn |
| **Machine Learning** | scikit-learn |
| **Imbalance Handling** | imbalanced-learn (SMOTE) |
| **Environment** | Jupyter Notebook |

---

## Future Improvements

- [ ] Hyperparameter tuning with `GridSearchCV` or `Optuna`
- [ ] Feature importance analysis with SHAP values
- [ ] Deploy model as a REST API for real-time HR scoring
- [ ] Build an interactive dashboard (Streamlit / Dash)
- [ ] Incorporate additional features (manager ratings, team size, remote work status)
- [ ] A/B test retention strategies and measure impact over time

---

## References

- [Kaggle HR Analytics Dataset](https://www.kaggle.com/liujiaqi/hr-comma-sepcsv)
- [SMOTE: Synthetic Minority Over-sampling Technique](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)

---

## Author

**Machine Learning Project — Employee Turnover Analytics**  
Portobello Tech HR Analytics | 2026

---

> If you found this project useful, consider giving it a ⭐ on GitHub!
