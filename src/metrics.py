import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def evaluate_clustering(X, labels, exclude_noise=True):
    """
    Calculate clustering evaluation metrics:
    - Silhouette Score (higher is better, -1 to 1)
    - Davies-Bouldin Index (lower is better)
    - Calinski-Harabasz Index (higher is better)

    Handles fewer than 2 clusters by returning NaN.
    Optionally excludes noise points labeled -1 (useful for DBSCAN).
    """
    X = np.asarray(X)
    labels = np.asarray(labels)

    if exclude_noise:
        mask = labels != -1
        X_eval = X[mask]
        labels_eval = labels[mask]
    else:
        X_eval = X
        labels_eval = labels

    unique_labels = np.unique(labels_eval)

    if len(unique_labels) < 2 or len(labels_eval) <= len(unique_labels):
        return {
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
            "n_clusters": int(len(unique_labels)),
            "n_noise": int(np.sum(labels == -1)),
        }

    return {
        "silhouette": float(silhouette_score(X_eval, labels_eval)),
        "davies_bouldin": float(davies_bouldin_score(X_eval, labels_eval)),
        "calinski_harabasz": float(calinski_harabasz_score(X_eval, labels_eval)),
        "n_clusters": int(len(unique_labels)),
        "n_noise": int(np.sum(labels == -1)),
    }
