def add_engineered_features(data):
    loan_data = data.copy()
    loan_data["DTI_Ratio_sq"] = loan_data["DTI_Ratio"] ** 2
    loan_data["Credit_Score_sq"] = loan_data["Credit_Score"] ** 2
    loan_data = loan_data.drop(columns=["Credit_Score", "DTI_Ratio"])
    return loan_data
