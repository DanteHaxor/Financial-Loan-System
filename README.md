# 💰 Financial Loan System

An end-to-end Machine Learning project that predicts whether a loan application should be **Approved or Rejected** using applicant financial, demographic, and credit data.

This system simulates a real-world banking scenario and demonstrates how ML can improve decision-making in loan approvals.

---

## 🚀 Problem Statement

Traditional loan approval systems rely on manual verification, which is:

* ⏳ Time-consuming
* ⚠️ Inconsistent
* ❌ Prone to human bias

### Challenges:

* Good applicants may get rejected → loss of business
* High-risk applicants may get approved → financial losses

---

## 🎯 Objective

To build an intelligent ML system that:

* Predicts loan approval decisions
* Reduces manual effort and bias
* Improves decision accuracy
* Compares multiple models to find the best performer

---

## 📊 Dataset Overview

Each row represents a loan applicant with features such as:

* Income (Applicant & Co-applicant)
* Credit Score
* Employment Status
* Savings & Existing Loans
* Loan Amount & Term
* Property Area & Education

🎯 Target Variable:

* `Loan_Approved` → 1 (Approved), 0 (Rejected)

---

## 🧠 ML Pipeline

1. Data Loading
2. Handling Missing Values
3. Exploratory Data Analysis (EDA)
4. Feature Encoding (Label + OneHot)
5. Train-Test Split
6. Feature Scaling
7. Model Training & Evaluation
8. Feature Engineering
9. Re-training & Comparison

---

## 📁 Project Structure

```text id="finalstruct"
Financial-Loan-System/
│
├── data/
│   ├── raw/
│   │   └── loan_approval_data.csv
│   ├── processed/
│   │   └── cleaned_data.csv
│   └── .ipynb_checkpoints/
│
├── models/
│   ├── baseline_best_model.pkl
│   └── engineered_best_model.pkl
│
├── notebooks/
│   ├── CreditWise_Loan_System.ipynb
│   └── .ipynb_checkpoints/
│
├── src/
│   ├── data_preprocessing.py
│   ├── evaluate.py
│   ├── feature_encoding.py
│   ├── feature_engineering.py
│   ├── train_test_split.py
│   ├── utils.py
│   ├── __pycache__/
│   └── .ipynb_checkpoints/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🛠️ Tech Stack

* Python 🐍
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn

---

## ⚙️ How to Run

### 1️⃣ Clone the repository

```bash
git clone https://github.com/your-username/Financial-Loan-System.git
cd Financial-Loan-System
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run the project

```bash
python main.py
```

---

## 📈 Model Performance

### 🔹 Baseline Models

| Model               | Precision  | Accuracy | Recall | F1     |
| ------------------- | ---------- | -------- | ------ | ------ |
| Logistic Regression | 0.7833     | 0.865    | 0.7704 | 0.7768 |
| KNN                 | 0.6750     | 0.765    | 0.4426 | 0.5346 |
| Naive Bayes         | **0.8036** | 0.865    | 0.7377 | 0.7692 |

✅ **Best Baseline Model:** Naive Bayes

---

### 🔹 After Feature Engineering

| Model               | Precision  | Accuracy | Recall | F1     |
| ------------------- | ---------- | -------- | ------ | ------ |
| Logistic Regression | **0.7903** | 0.875    | 0.8032 | 0.7967 |
| KNN                 | 0.7560     | 0.800    | 0.5081 | 0.6078 |
| Naive Bayes         | 0.7833     | 0.865    | 0.7704 | 0.7768 |

✅ **Best Engineered Model:** Logistic Regression

---

## 📉 Key Insight

Feature engineering did not improve overall precision:

```text
Baseline Precision: 0.8036  
Engineered Precision: 0.7903  
Change: -0.0132
```

### 🔍 Why?

* Naive Bayes assumes feature independence and Gaussian distribution
* Squared features affected this assumption
* Logistic Regression improved, but Naive Bayes performance decreased

---

## 🧠 Conclusion

* Feature engineering is model-dependent
* Transformations do not always improve performance
* Model selection should align with business goals

---

## 👨‍💻 Author

Abhay Singh
AI/ML Engineer
