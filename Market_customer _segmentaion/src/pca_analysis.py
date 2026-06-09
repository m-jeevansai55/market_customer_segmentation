from sklearn.decomposition import PCA


def apply_pca(X_scaled):

    pca = PCA(n_components=2)

    pca_features = pca.fit_transform(X_scaled)

    return pca_features