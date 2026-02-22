import numpy as np
import pytest

from src.classifier import KMeansClassifier


def test_kmeans_classifier():
    X_train = np.array([[1, 1], [1, 2], [2, 1], [6, 6], [6, 7], [7, 6]])
    y_train = np.array([0, 0, 0, 1, 1, 1])

    clf = KMeansClassifier(n_clusters=2, random_seed=42)
    clf.fit(X_train, y_train)

    assert clf.centroid_labels is not None
    assert len(clf.centroid_labels) == 2

    X_test = np.array([[1, 1], [7, 7]])
    y_pred = clf.predict(X_test)
    assert y_pred[0] == 0
    assert y_pred[1] == 1

    X_val = np.array([[1, 1], [2, 2], [6, 6], [7, 7]])
    y_val = np.array([0, 0, 1, 1])
    assert clf.score(X_val, y_val) == 1.0


if __name__ == "__main__":
    pytest.main([__file__])
