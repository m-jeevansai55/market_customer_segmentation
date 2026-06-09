import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


def find_optimal_clusters(X, output_path):

    wcss = []

    # Test K values from 1 to 10
    for k in range(1, 11):

        kmeans = KMeans(
            n_clusters=k,
            init="k-means++",
            random_state=42,
            n_init=10
        )

        kmeans.fit(X)

        wcss.append(kmeans.inertia_)

    # Plot Elbow Curve
    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, 11),
        wcss,
        marker="o"
    )

    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")

    plt.grid(True)

    plt.savefig(output_path)
    plt.close()

    return wcss


def perform_clustering(X, n_clusters=5):

    kmeans = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X)

    return labels, kmeans