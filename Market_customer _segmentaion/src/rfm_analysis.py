import pandas as pd
import numpy as np


def create_rfm_features(df):

    np.random.seed(42)

    rfm = pd.DataFrame()

    rfm["CustomerID"] = df["CustomerID"]

    # Simulated RFM Features

    rfm["Recency"] = np.random.randint(
        1,
        100,
        size=len(df)
    )

    rfm["Frequency"] = np.random.randint(
        1,
        20,
        size=len(df)
    )

    rfm["Monetary"] = (
        df["Annual Income (k$)"] *
        df["Spending Score (1-100)"]
    )

    return rfm