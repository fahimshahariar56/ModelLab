
from ml_engine.training.predictor import predict, predict_proba

model_path = "artifacts/models/logistic_regression.joblib"

sample = {
    "Age": 30,
    "Salary": 45000,
    "Gender": "Male",
    "City": "Dhaka"
}

result = predict(model_path, sample)
probability = predict_proba(model_path, sample)

print("Prediction:", result)
print("Probability:", probability)

assert len(result) == 1
assert probability.shape == (1, 2)

print("Prediction test passed!")