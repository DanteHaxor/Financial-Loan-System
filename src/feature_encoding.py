import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


def encode_features(data: pd.DataFrame) -> pd.DataFrame:
    loan_data = data.copy()
    le = LabelEncoder()
    loan_data["Education_Level"] = le.fit_transform(loan_data["Education_Level"])
    loan_data["Loan_Approved"] = le.fit_transform(loan_data["Loan_Approved"])

    cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    encoded = ohe.fit_transform(loan_data[cols])
    encoded_loan_data = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(cols), index=loan_data.index)
    loan_data = pd.concat([loan_data.drop(columns=cols), encoded_loan_data], axis=1)
    return loan_data
