# Titanic Survival Prediction

A machine learning classification project to predict passenger survival on the Titanic.

## Tech Stack
- Python, scikit-learn, pandas, numpy, joblib

## Model
- Logistic Regression
- Test Accuracy: 81% | F1 Score: 0.76

## Project Structure
```
titanic-survival-prediction/
├── data/              # Raw dataset
├── src/
│   ├── preprocess.py  # Data cleaning and encoding
│   ├── train.py       # Model training and evaluation
│   └── predict.py     # Predict on new input
├── models/            # Saved model
└── requirements.txt
```

## How to Run

Install dependencies:
pip install -r requirements.txt

Train the model:
python -m src.train

Predict:
python src/predict.py

## Results
| Metric    | Score |
|-----------|-------|
| Accuracy  | 0.81  |
| Precision | 0.79  |
| Recall    | 0.74  |
| F1 Score  | 0.76  |