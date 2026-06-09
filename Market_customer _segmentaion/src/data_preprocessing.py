import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_and_preprocess_data(filepath):
    
    # Load Dataset
    df = pd.read_csv(filepath)

    # Encode Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Features for clustering
    features = [
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    X = df[features]

    # Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return df, X_scaled