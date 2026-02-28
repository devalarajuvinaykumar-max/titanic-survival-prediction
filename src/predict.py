import joblib
import pandas as pd

model = joblib.load("models/logistic_model.pkl")

passenger = pd.DataFrame([{
    "Pclass": 3,
    "Sex": 0,
    "Age": 22,
    "SibSp": 1,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked_Q": 0,
    "Embarked_S": 1
}])

prediction = model.predict(passenger)
probability = model.predict_proba(passenger)[0][1]

print("Survived:", "Yes" if prediction[0] == 1 else "No")
print("Survival Probability:", round(probability, 2))