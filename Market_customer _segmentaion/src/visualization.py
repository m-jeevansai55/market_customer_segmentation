import pandas as pd
import matplotlib.pyplot as plt


def plot_customer_clusters(df, output_path):

    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        df["Annual Income (k$)"],
        df["Spending Score (1-100)"],
        c=df["Cluster"],
        cmap="viridis"
    )

    plt.title("Customer Segments")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")

    plt.colorbar(scatter)

    plt.savefig(output_path)
    plt.close()


def plot_pca_clusters(pca_features, labels, output_path):

    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        pca_features[:, 0],
        pca_features[:, 1],
        c=labels,
        cmap="viridis"
    )

    plt.title("PCA Customer Clusters")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.colorbar(scatter)

    plt.savefig(output_path)
    plt.close()


def generate_cluster_report(df, output_path):

    report = df.groupby("Cluster").agg({
        "Age": "mean",
        "Annual Income (k$)": "mean",
        "Spending Score (1-100)": "mean"
    })

    report = report.round(2)

    report.to_csv(output_path)

    return report