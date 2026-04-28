from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate(y_test, y_pred):
    print("Precision:", precision_score(y_test, y_pred))
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("CM:", confusion_matrix(y_test, y_pred))


def train_and_evaluate_models(X_train_scaled, X_test_scaled, y_train, y_test):
    # Logistic Regression
    print("\nLogistic Regression")
    log_model = LogisticRegression()
    log_model.fit(X_train_scaled, y_train)
    y_pred = log_model.predict(X_test_scaled)
    evaluate(y_test, y_pred)

    # KNN
    print("\nKNN")
    knn_model = KNeighborsClassifier(n_neighbors=11)
    knn_model.fit(X_train_scaled, y_train)
    y_pred = knn_model.predict(X_test_scaled)
    evaluate(y_test, y_pred)

    # Naive Bayes
    print("\nNaive Bayes")
    nb_model = GaussianNB()
    nb_model.fit(X_train_scaled, y_train)
    y_pred = nb_model.predict(X_test_scaled)
    evaluate(y_test, y_pred)