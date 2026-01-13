#Loads data → preprocess → train KMeans → save model
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pickle
import os

DATA_PATH = "data/data.csv"
MODEL_PATH = "models/model.pkl"

def train():
    # Load data
    df = pd.read_csv(DATA_PATH)

    # Feature selection
    X = df[["Age", "Annual_Income_kUSD", "Spending_Score"]]

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # KMeans model
    model = KMeans(n_clusters=3, random_state=42)
    model.fit(X_scaled)

    # Save model + scaler
    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler}, f)

    print("✅ Model trained and saved as model.pkl")

if __name__ == "__main__":
    train()
