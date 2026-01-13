import pickle
import numpy as np

MODEL_PATH = "models/model.pkl"

def predict(age, income, spending_score):
    with open(MODEL_PATH, "rb") as f:
        artifacts = pickle.load(f)

    model = artifacts["model"]
    scaler = artifacts["scaler"]

    data = np.array([[age, income, spending_score]])
    data_scaled = scaler.transform(data)

    cluster = model.predict(data_scaled)
    return cluster[0]

if __name__ == "__main__":
    cluster = predict(age=25, income=20, spending_score=80)
    print(f"🧠 Customer belongs to Cluster: {cluster}")

