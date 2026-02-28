from src.preprocess import load_data
from sklearn.linear_model import LogisticRegression

X_train, X_test, y_train, y_test = load_data()

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Model trained.")
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
import joblib

joblib.dump(model, "models/logistic_model.pkl")
print("Model saved to models/logistic_model.pkl")