from src.data_preprocessing import load_data, preprocess_data, save_processed_data
from src.evaluate import train_and_evaluate_models
from src.feature_encoding import encode_features
from src.feature_engineering import add_engineered_features
from src.train_test_split import split_and_scale
from src.utils import train_and_select_best_model


def main():
    loan_data = load_data()
    loan_data = preprocess_data(loan_data)
    loan_data = encode_features(loan_data)
    save_processed_data(loan_data)

    print("\n" + "="*60)
    print("BASELINE MODEL EVALUATION")
    print("="*60)
    X_train_scaled, X_test_scaled, y_train, y_test = split_and_scale(loan_data)
    train_and_evaluate_models(X_train_scaled, X_test_scaled, y_train, y_test)
    baseline_best = train_and_select_best_model(X_train_scaled, X_test_scaled, y_train, y_test, "baseline_best_model.pkl")

    print("\n" + "="*60)
    print("FEATURE ENGINEERED MODEL EVALUATION")
    print("="*60)
    loan_data = add_engineered_features(loan_data)
    X_train_scaled, X_test_scaled, y_train, y_test = split_and_scale(loan_data)
    train_and_evaluate_models(X_train_scaled, X_test_scaled, y_train, y_test)
    engineered_best = train_and_select_best_model(X_train_scaled, X_test_scaled, y_train, y_test, "engineered_best_model.pkl")

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Baseline Best Model: {baseline_best['model_name']} (Precision: {baseline_best['precision']:.4f})")
    print(f"Engineered Best Model: {engineered_best['model_name']} (Precision: {engineered_best['precision']:.4f})")
    print(f"Precision Improvement: {(engineered_best['precision'] - baseline_best['precision']):.4f}")


if __name__ == "__main__":
    main()
