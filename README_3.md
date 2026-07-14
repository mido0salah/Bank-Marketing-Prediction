# 🏦 Bank Marketing Prediction — Term Deposit Subscription

A machine learning project that predicts whether a bank customer will subscribe to a
**term deposit** based on a telemarketing campaign dataset. The notebook covers the full
pipeline: data acquisition, cleaning, exploratory data analysis, visualization, outlier
detection, handling class imbalance, and training several classification models.

## 🎯 Problem

The target (`y` / `Subscribed`) is highly imbalanced — only about **12%** of customers
subscribe. The goal is to identify likely subscribers so the marketing team can focus
their calls more effectively.

## 🔬 Workflow

1. **Get Data** — download and extract the telemarketing dataset.
2. **Data Cleaning & EDA** — handle missing values, fix data types, standardize/normalize features.
3. **Data Analysis & Visualization** — explore relationships between customer attributes and subscription.
4. **Outlier Detection** — inspect and treat outliers (e.g. balance, duration, campaign).
5. **Modelling** — train and compare classifiers.
6. **Feature Importance Analysis** — identify the strongest predictors and refit models on them.
7. **Threshold Tuning** — adjust the decision threshold to trade off precision vs recall for the minority class.

## 🤖 Models

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

Class imbalance is addressed with **RandomUnderSampler** (imbalanced-learn), and models
are evaluated using precision, recall, F1-score, confusion matrices, and ROC / AUC.

> **Note on evaluation:** the `duration` feature is known to leak information about the
> outcome (it's only known *after* a call ends), so very high scores that rely on it are
> not realistic for a real campaign. For deployment, models should be evaluated without it.

## 📁 Files

| File | Description |
|---|---|
| `Bank_Marketing_Prediction.ipynb` | The full analysis and modeling notebook |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Ignores data files and notebook checkpoints |
| `README.md` | This file |

## 🚀 How to run

```bash
# 1. Clone the repo
git clone https://github.com/USERNAME/Bank-Marketing-Prediction.git
cd Bank-Marketing-Prediction

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the notebook
jupyter notebook Bank_Marketing_Prediction.ipynb
```

> The notebook was originally developed in Google Colab. If you run it locally, replace the
> Colab-specific data-download / `google.colab` cells with a local path to the dataset.

## 🛠️ Built with

Python · pandas · NumPy · scikit-learn · imbalanced-learn · matplotlib · seaborn
