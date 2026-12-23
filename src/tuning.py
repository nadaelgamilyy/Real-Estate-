import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin, clone
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV


class ClusteringWrapper(BaseEstimator, ClusterMixin):
    """
    Small wrapper so estimators that only expose fit_predict()
    (such as DBSCAN and AgglomerativeClustering) work smoothly with GridSearchCV.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y=None):
        self.estimator_ = clone(self.estimator)
        self.labels_ = self.estimator_.fit_predict(X)
        return self

    def fit_predict(self, X, y=None):
        self.fit(X, y)
        return self.labels_


def make_silhouette_scorer(exclude_noise=True):
    """
    Custom GridSearchCV scorer using Silhouette Score.
    - Returns -1.0 for invalid configs (fewer than 2 clusters).
    - Optionally excludes noise points labeled -1 (for DBSCAN).
    """

    def scorer(estimator, X, y=None):
        labels = getattr(estimator, "labels_", None)
        if labels is None:
            labels = estimator.fit_predict(X)
        labels = np.asarray(labels)
        X_arr = np.asarray(X)

        if exclude_noise:
            mask = labels != -1
            X_eval = X_arr[mask]
            labels_eval = labels[mask]
        else:
            X_eval = X_arr
            labels_eval = labels

        unique_labels = np.unique(labels_eval)
        if len(unique_labels) < 2 or len(labels_eval) <= len(unique_labels):
            return -1.0

        return float(silhouette_score(X_eval, labels_eval))

    return scorer


def tune_clustering(estimator, param_grid, X, exclude_noise=True, n_jobs=-1):
    """
    Run GridSearchCV on a clustering estimator using a single full-data split
    cv=[(all_idx, all_idx)] and a Silhouette Score objective.

    Works with KMeans, GMM, DBSCAN, and AgglomerativeClustering.

    Example:
    --------
    from sklearn.cluster import KMeans, DBSCAN
    from src.tuning import tune_clustering

    # K-Means
    grid_km = tune_clustering(
        KMeans(random_state=42),
        param_grid={"n_clusters": [2, 3, 4], "init": ["k-means++", "random"]},
        X=X_scaled,
    )
    print(grid_km.best_params_, grid_km.best_score_)

    # DBSCAN (only has fit_predict)
    grid_db = tune_clustering(
        DBSCAN(),
        param_grid={"eps": [0.5, 1.0], "min_samples": [5, 10]},
        X=X_scaled,
        exclude_noise=True,
    )
    print(grid_db.best_params_, grid_db.best_score_)
    """
    all_idx = np.arange(len(X))
    single_split_cv = [(all_idx, all_idx)]

    wrapped_estimator = ClusteringWrapper(estimator)
    wrapped_grid = {f"estimator__{k}": v for k, v in param_grid.items()}

    grid = GridSearchCV(
        estimator=wrapped_estimator,
        param_grid=wrapped_grid,
        scoring=make_silhouette_scorer(exclude_noise=exclude_noise),
        cv=single_split_cv,
        refit=True,
        n_jobs=n_jobs,
    )
    grid.fit(X)
    return grid
