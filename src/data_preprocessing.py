import pandas as pd
from sklearn.impute import SimpleImputer


def load_data():
    loan_data = pd.read_csv("data/raw/loan_approval_data.csv")
    return loan_data


def preprocess_data(loan_data):
    categorical_cols = loan_data.select_dtypes(include=["object"]).columns
    numerical_cols = loan_data.select_dtypes(include=["number"]).columns
    num_imp = SimpleImputer(strategy="mean")
    cat_imp = SimpleImputer(strategy="most_frequent")
    loan_data[categorical_cols] = cat_imp.fit_transform(loan_data[categorical_cols])
    loan_data[numerical_cols] = num_imp.fit_transform(loan_data[numerical_cols])
    loan_data = loan_data.drop("Applicant_ID", axis=1)
    return loan_data


def save_processed_data(loan_data):
    loan_data.to_csv("data/processed/cleaned_data.csv", index=False)
