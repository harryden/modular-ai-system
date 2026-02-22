import os
import pickle
import shutil

from sklearn.model_selection import train_test_split

from src.classifier import GMMClassifier, KMeansClassifier
from src.data_loader import load_data
from src.utils.config import Config


def train() -> None:
    config = Config()
    method = config.cluster_method
    seed = config.random_seed
    n_clusters = config.n_clusters

    X_train, y_train, _, _ = load_data()

    # Hold out 50 % of the training cities data for validation
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.5, random_state=seed
    )

    if method == "kmeans":
        classifier = KMeansClassifier(n_clusters=n_clusters, random_seed=seed)
    elif method == "gmm":
        classifier = GMMClassifier(n_clusters=n_clusters, random_seed=seed)
    else:
        raise ValueError(f"Unknown clustering method: {method!r}")

    print(f"Training {method} with {n_clusters} clusters...")
    classifier.fit(X_tr, y_tr)

    train_acc = classifier.score(X_tr, y_tr)
    val_acc = classifier.score(X_val, y_val)

    log_dir = os.path.join("logs", method)
    model_dir = os.path.join("models", method)
    shutil.rmtree(log_dir, ignore_errors=True)
    shutil.rmtree(model_dir, ignore_errors=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    with open(os.path.join(log_dir, "results.txt"), "w") as f:
        f.write(f"Train Accuracy:      {train_acc:.5f}\n")
        f.write(f"Validation Accuracy: {val_acc:.5f}\n")

    with open(os.path.join(model_dir, "model.pkl"), "wb") as f:
        pickle.dump(classifier, f)

    print(f"Model saved to {model_dir}/model.pkl")
    print(f"Train acc: {train_acc:.4f}  |  Val acc: {val_acc:.4f}")


if __name__ == "__main__":
    train()
