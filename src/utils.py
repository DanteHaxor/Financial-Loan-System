import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import precision_score


def train_and_select_best_model(X_train_scaled, X_test_scaled, y_train, y_test, model_name="best_model.pkl"):
    """
    Train all three models, evaluate by precision score, and save the best model as pkl.
    
    Returns:
        dict: Contains model name, precision score, and model object
    """
    models = {
        "Logistic Regression": LogisticRegression(),
        "KNN": KNeighborsClassifier(n_neighbors=11),
        "Naive Bayes": GaussianNB()
    }
    
    best_model = None
    best_precision = -1
    best_model_name = None
    results = {}
    
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        precision = precision_score(y_test, y_pred)
        
        results[name] = {
            "model": model,
            "precision": precision,
            "y_pred": y_pred
        }
        
        if precision > best_precision:
            best_precision = precision
            best_model = model
            best_model_name = name
    
    # Save the best model as pkl file
    pkl_path = os.path.join("models", model_name)
    os.makedirs("models", exist_ok=True)
    
    with open(pkl_path, "wb") as f:
        pickle.dump(best_model, f)
    
    print(f"\n✓ Best Model: {best_model_name} with Precision: {best_precision:.4f}")
    print(f"✓ Model saved to: {pkl_path}")
    
    return {
        "model_name": best_model_name,
        "precision": best_precision,
        "model": best_model,
        "pkl_path": pkl_path,
        "all_results": results
    }
