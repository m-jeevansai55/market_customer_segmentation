import os

from src.data_preprocessing import load_and_preprocess_data
from src.rfm_analysis import create_rfm_features
from src.pca_analysis import apply_pca
from src.clustering import find_optimal_clusters, perform_clustering
from src.visualization import (
    plot_customer_clusters,
    plot_pca_clusters,
    generate_cluster_report
)


def main():

    # Create outputs folder if it doesn't exist
    os.makedirs("outputs", exist_ok=True)

    print("Loading dataset...")
    df, X_scaled = load_and_preprocess_data(
        "dataset/Mall_Customers.csv"
    )

    print("Creating RFM features...")
    rfm_df = create_rfm_features(df)

    print("Applying PCA...")
    pca_features = apply_pca(X_scaled)

    print("Finding optimal clusters...")
    find_optimal_clusters(
        X_scaled,
        "outputs/elbow_method.png"
    )

    print("Performing K-Means clustering...")
    labels, kmeans = perform_clustering(
        X_scaled,
        n_clusters=5
    )

    # Add cluster labels to dataframe
    df["Cluster"] = labels

    print("Generating customer cluster visualization...")
    plot_customer_clusters(
        df,
        "outputs/customer_clusters.png"
    )

    print("Generating PCA cluster visualization...")
    plot_pca_clusters(
        pca_features,
        labels,
        "outputs/pca_clusters.png"
    )

    print("Generating cluster report...")
    report = generate_cluster_report(
        df,
        "outputs/cluster_report.csv"
    )

    print("\n===== CLUSTER REPORT =====")
    print(report)

    print("\nProject Completed Successfully!")
    print("Check the outputs folder.")


if __name__ == "__main__":
    main()