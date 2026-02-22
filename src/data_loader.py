import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils.config import Config

_config = Config()
TRAIN_CITIES: list[str] = _config.train_cities
TEST_CITIES: list[str] = _config.test_cities

DATA_DIR = os.path.join("data", "Cities")
LABEL_COLUMN = "PM_HIGH"


def _load_city(city: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{city}_labeled.csv")
    return pd.read_csv(path)


def load_data(
    train_cities: list[str] | None = None,
    test_cities: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and preprocess city air-quality data.

    Training features are fit with a StandardScaler; the same scaler is
    applied to test features to prevent data leakage.

    Parameters
    ----------
    train_cities:
        City names used for training. Defaults to the list in config.json.
    test_cities:
        City names used for evaluation. Defaults to the list in config.json.

    Returns
    -------
    X_train, y_train, X_test, y_test — all as numpy arrays.
    """
    train_cities = train_cities or TRAIN_CITIES
    test_cities = test_cities or TEST_CITIES

    df_train = pd.concat([_load_city(c) for c in train_cities], ignore_index=True)
    df_test = pd.concat([_load_city(c) for c in test_cities], ignore_index=True)

    X_train = df_train.drop(columns=[LABEL_COLUMN])
    y_train = df_train[LABEL_COLUMN].to_numpy()

    X_test = df_test.drop(columns=[LABEL_COLUMN])
    y_test = df_test[LABEL_COLUMN].to_numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, y_train, X_test_scaled, y_test
