from abc import ABC, abstractmethod

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


class ClusteringClassifier(ABC):
    """Abstract base class for clustering-based classifiers.

    Follows the scikit-learn fit/predict/score interface. Concrete subclasses
    must implement fit and predict; score is provided here via majority-label
    assignment derived from the fitted clustering.
    """

    def __init__(self, n_clusters: int = 2, random_seed: int = 42):
        self.n_clusters = n_clusters
        self.random_seed = random_seed
        self.model = None
        self.centroid_labels: dict | None = None

    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        pass

    @abstractmethod
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        pass

    def score(self, X_test: np.ndarray, y_test: np.ndarray) -> float:
        """Return fraction of correctly predicted labels."""
        y_pred = self.predict(X_test)
        return float(np.mean(y_pred == y_test))

    # ------------------------------------------------------------------
    # Shared helper
    # ------------------------------------------------------------------

    def _majority_labels(
        self, cluster_assignments: np.ndarray, y_train: np.ndarray
    ) -> dict:
        """Map each cluster id to the most common label among its members."""
        labels: dict = {}
        for cluster_id in np.unique(cluster_assignments):
            members = np.array(y_train)[cluster_assignments == cluster_id]
            if len(members) > 0:
                unique, counts = np.unique(members, return_counts=True)
                labels[cluster_id] = unique[np.argmax(counts)]
            else:
                labels[cluster_id] = -1
        return labels


class KMeansClassifier(ClusteringClassifier):
    """K-Means majority-label estimator.

    Clusters the training data with K-Means, then assigns each cluster the
    most common class label observed among its members. At inference time,
    an unseen point is assigned to its nearest centroid and inherits that
    centroid's majority label.
    """

    def __init__(self, n_clusters: int = 2, random_seed: int = 42):
        super().__init__(n_clusters, random_seed)
        self.model = KMeans(n_clusters=n_clusters, random_state=random_seed)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train)
        self.centroid_labels = self._majority_labels(self.model.labels_, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        assignments = self.model.predict(X_test)
        return np.array([self.centroid_labels.get(c, -1) for c in assignments])


class GMMClassifier(ClusteringClassifier):
    """Gaussian Mixture Model majority-label estimator.

    Fits a full-covariance GMM on the training data and assigns each mixture
    component the majority label of its members. Predictions are made by
    selecting the most probable component for each test point.
    """

    def __init__(self, n_clusters: int = 2, random_seed: int = 42):
        super().__init__(n_clusters, random_seed)
        self.model = GaussianMixture(
            n_components=n_clusters,
            random_state=random_seed,
            covariance_type="full",
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train)
        assignments = self.model.predict(X_train)
        self.centroid_labels = self._majority_labels(assignments, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        assignments = self.model.predict(X_test)
        return np.array([self.centroid_labels.get(c, -1) for c in assignments])
