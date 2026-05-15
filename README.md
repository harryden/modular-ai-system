# modular-ai-system

A modular, scikit-learn–compatible implementation of clustering-based classifiers applied to urban air-quality data from five Chinese cities. The project demonstrates how unsupervised clustering algorithms (K-Means, GMM) can be adapted for supervised classification via majority-label assignment, and explores how model generalisation degrades across geographically distinct distributions.

**Partner credit:** This project was completed in collaboration with Elvina Fahlgren.
**Technical report:** See [`docs/report.pdf`](docs/report.pdf) for the full write-up.

---

## Problem

Given hourly pollution measurements (PM2.5, SO₂, NO₂, CO, O₃, temperature, humidity, wind speed, etc.) collected across five Chinese cities — Beijing, Shenyang, Chengdu, Guangzhou, and Shanghai — the task is to predict whether PM2.5 concentration is **high** (`PM_HIGH = 1`) or **low** (`PM_HIGH = 0`).

**Training cities:** Beijing, Shenyang
**Test cities:** Guangzhou, Shanghai

This deliberate geographic split tests out-of-distribution generalisation, not just in-sample accuracy.

---

## Approach

### Clustering as Classification

Standard clustering is unsupervised — it finds structure in feature space without using labels. The key idea here is to use the training labels *after* clustering to give each cluster a class identity:

1. **Fit** a clustering model (K-Means or GMM) on the training features only.
2. For each cluster, find the **majority label** among the training points that were assigned to it.
3. **Predict** by assigning an unseen point to its nearest cluster, then returning that cluster's majority label.

This produces a classifier that follows the standard `fit` / `predict` / `score` interface inherited from `ClusteringClassifier`.

### K-Means

K-Means partitions the feature space into `k` Voronoi regions by minimising within-cluster sum of squares:

$$\underset{\mathbf{C}}{\arg\min} \sum_{i=1}^{k} \sum_{\mathbf{x} \in C_i} \|\mathbf{x} - \boldsymbol{\mu}_i\|^2$$

where $\boldsymbol{\mu}_i$ is the centroid of cluster $C_i$. Cluster boundaries are linear (perpendicular bisectors of centroids), so the model works best when classes form compact, roughly spherical blobs.

### Gaussian Mixture Model (GMM)

A GMM models the data as a weighted sum of $k$ Gaussian components:

$$p(\mathbf{x}) = \sum_{j=1}^{k} \pi_j \, \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)$$

Component assignments are made via maximum posterior probability (hard assignment of the E-step). Using full covariance matrices ($\boldsymbol{\Sigma}_j$) allows the model to capture elliptical cluster shapes, making it more flexible than K-Means.

---

## Generalisation in ML Systems

A recurring challenge in production ML is **covariate shift**: the input distribution $p(\mathbf{x})$ changes between training and deployment, even when the conditional $p(y \mid \mathbf{x})$ stays the same.

In this project, training on Beijing and Shenyang (northern, heavily industrialised cities) and testing on Guangzhou and Shanghai (southern, coastal cities) introduces a real-world covariate shift. Northern cities tend to have higher baseline PM2.5 due to coal heating in winter; southern cities have different seasonal and industrial patterns. The clustering model learns structure that is specific to the northern climate regime, so its cluster boundaries may not align well with the southern data — leading to lower test accuracy even if the classifier is well-fitted to its training distribution.

This is a canonical example of why held-out test sets should be drawn from the *deployment* distribution, not the same one used for training.

---

## Design Reflections

Inspired by *Hidden Technical Debt in Machine Learning Systems* (Sculley et al., 2015):

- **Entanglement:** A model that bakes data loading, preprocessing, and inference into a single script becomes impossible to test or swap out. Here, `data_loader.py`, `classifier.py`, and `evaluate.py` are kept strictly separate — the classifier never touches file I/O, and the data loader never knows what model will consume its output.
- **Glue code:** The original codebase used `os.system()` to chain scripts, creating invisible runtime dependencies. Replacing this with direct Python imports makes the control flow explicit and testable.
- **Configuration debt:** Hard-coded city lists and random seeds were moved to `config.json`, making experiments reproducible and easy to change without touching source code.

---

## Project Structure

```
pollution-cluster-classifier/
├── config/
│   └── config.json          # Hyperparameters and city splits
├── data/
│   └── Cities/              # Place {City}_labeled.csv files here
├── docs/
│   └── report.pdf           # Technical report
├── src/
│   ├── classifier.py        # ClusteringClassifier ABC + KMeans/GMM implementations
│   ├── data_loader.py       # City-aware data loading and preprocessing
│   ├── evaluate.py          # Loads trained model and reports test accuracy
│   ├── train.py             # Fits and serialises the chosen classifier
│   ├── main.py              # Entry point: train then evaluate
│   └── utils/
│       └── config.py        # Config dataclass
├── test/
│   └── test_kmeans_classifier.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Place the city CSV files in data/Cities/

# Train and evaluate (reads config.json)
PYTHONPATH=$(pwd) python src/main.py

# Or run stages separately
PYTHONPATH=$(pwd) python src/train.py
PYTHONPATH=$(pwd) python src/evaluate.py

# Run tests
PYTHONPATH=$(pwd) pytest test/
```

### config.json

```json
{
    "random_seed": 42,
    "n_clusters": 2,
    "scaling": "StandardScaler",
    "train_cities": ["Beijing", "Shenyang"],
    "test_cities":  ["Guangzhou", "Shanghai"],
    "cluster_method": "kmeans"
}
```

Set `"cluster_method"` to `"gmm"` to switch to the Gaussian Mixture Model classifier.

---

## Results

| Split | Cities | Accuracy |
|---|---|---|
| Train | Beijing, Shenyang | — |
| Validation | Beijing, Shenyang (50% hold-out) | — |
| Test | Guangzhou, Shanghai | — |

*(Run the pipeline to populate this table with your results.)*

---

## Requirements

- Python 3.10+
- numpy, pandas, scikit-learn, pytest (see `requirements.txt`)
