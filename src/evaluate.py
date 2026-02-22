import os
import pickle

from src.data_loader import load_data
from src.utils.config import Config


def evaluate() -> None:
    config = Config()
    method = config.cluster_method

    model_path = os.path.join("models", method, "model.pkl")
    with open(model_path, "rb") as f:
        classifier = pickle.load(f)

    _, _, X_test, y_test = load_data()

    test_acc = classifier.score(X_test, y_test)

    log_dir = os.path.join("logs", method)
    os.makedirs(log_dir, exist_ok=True)

    with open(os.path.join(log_dir, "results.txt"), "a") as f:
        f.write(f"Test Accuracy (held-out cities): {test_acc:.5f}\n")

    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Results appended to {log_dir}/results.txt")


if __name__ == "__main__":
    evaluate()
