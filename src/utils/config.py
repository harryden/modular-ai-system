import json
import numpy as np
import random
from sklearn.utils import check_random_state

class Config:
    def __init__(self, config_file="config.json"):
        self.config_file = config_file
        self.load_config()

    def load_config(self):
        with open(self.config_file, "r") as f:
            config = json.load(f)

        self.cluster_method = config["cluster_method"]
        self.random_seed = config["random_seed"]
        self.n_clusters = config["n_clusters"]
        self.train_cities = config["train_cities"]
        self.test_cities = config["test_cities"]

        np.random.seed(self.random_seed)
        random.seed(self.random_seed)
        self.rng = check_random_state(self.random_seed)
