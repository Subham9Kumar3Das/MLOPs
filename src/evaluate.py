import pandas as pd
from sklearn.metrics import silhouette_score
import pickle

DATA_PATH = "data/data.csv"
MODEL_PATH = "models/model.pkl"

def evaluate():
    df = pd.read_csv(DATA_PATH)
    X = df[["Age", "Annual_Income_kUSD", "Spending_Score"]]

    with open(MODEL_PATH, "rb") as f:
        artifacts = pickle.load(f)

    model = artifacts["model"]
    scaler = artifacts["scaler"]

    X_scaled = scaler.transform(X)
    labels = model.predict(X_scaled)

    score = silhouette_score(X_scaled, labels)
    print(f"📊 Silhouette Score: {score:.3f}")

if __name__ == "__main__":
    evaluate()

