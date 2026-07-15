"""
train_model.py
---------------
Trains the K-Means customer segmentation model ONCE and saves every artifact
the Streamlit app needs (model, scaler, cluster names, validation metrics)
to the models/ folder using joblib.

This directly reuses the preprocessing, Elbow Method, Silhouette validation,
and final clustering logic from the original notebook — only reorganized
into a script, plus one deliberate improvement: features are scaled with
StandardScaler before clustering (industry best practice for K-Means,
and required so we can save/reuse a fitted scaler for new predictions).

Run once (and again any time you want to retrain on new data):
    python train_model.py

The Streamlit app (app.py) NEVER calls this file — it only loads the
artifacts this script produces.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from utils import build_cluster_info, compute_cluster_metrics, compute_dbscan_eps

DATA_PATH = "data/Mall_Customers.csv"
MODELS_DIR = "models"
FINAL_K = 5  # chosen from Elbow Method + Silhouette Score agreement (see notebook)
DBSCAN_MIN_SAMPLES = 5  # rule of thumb for 2D data: 2 * n_features (=4), rounded up


def load_data(path: str) -> pd.DataFrame:
    """Same loading step as the notebook's 'data collection and analysis' section."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def preprocess(df: pd.DataFrame):
    """
    Same feature selection as the notebook (Annual Income, Spending Score —
    columns index 3 and 4), with StandardScaler added on top. K-Means is
    distance-based, so scaling makes the two features comparable and is
    standard practice for a production model.
    """
    features = ["Annual Income (k$)", "Spending Score (1-100)"]
    X = df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X, X_scaled, scaler, features


def elbow_method(X_scaled, k_range=range(1, 11)):
    """Identical to the notebook's WCSS elbow loop."""
    wcss = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
    return list(k_range), wcss


def silhouette_validation(X_scaled, k_range=range(2, 11)):
    """Identical to the notebook's silhouette validation loop."""
    scores = []
    for k in k_range:
        kmeans_temp = KMeans(n_clusters=k, init="k-means++", random_state=42)
        labels_temp = kmeans_temp.fit_predict(X_scaled)
        scores.append(silhouette_score(X_scaled, labels_temp))
    best_k = list(k_range)[int(np.argmax(scores))]
    return list(k_range), scores, best_k


def train_final_model(X_scaled, k: int):
    """Identical to the notebook's final training cell (kmeans = KMeans(n_clusters=5, ...))."""
    kmeans = KMeans(n_clusters=k, init="k-means++", random_state=0)
    labels = kmeans.fit_predict(X_scaled)
    return kmeans, labels


def train_dbscan_model(X_scaled, min_samples: int):
    """
    Trains DBSCAN as a second, independent clustering algorithm on the same
    scaled features K-Means used. Unlike K-Means, DBSCAN does not need the
    number of clusters specified upfront — it discovers them from density,
    and can flag genuine outliers as noise (label -1).

    `eps` is picked automatically via the k-distance graph knee method
    (see utils.compute_dbscan_eps) so this never needs manual tuning.
    """
    eps_value, k_distances, knee_index = compute_dbscan_eps(X_scaled, min_samples)
    dbscan = DBSCAN(eps=eps_value, min_samples=min_samples)
    labels = dbscan.fit_predict(X_scaled)
    return dbscan, labels, eps_value, k_distances, knee_index


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Step 1/6 — Loading data...")
    df = load_data(DATA_PATH)

    print("Step 2/6 — Preprocessing (feature selection + scaling)...")
    X, X_scaled, scaler, features = preprocess(df)

    print("Step 3/6 — Running Elbow Method (k=1 to 10)...")
    elbow_k_range, wcss = elbow_method(X_scaled)

    print("Step 4/6 — Running Silhouette validation (k=2 to 10)...")
    sil_k_range, sil_scores, best_k_by_silhouette = silhouette_validation(X_scaled)
    for k, s in zip(sil_k_range, sil_scores):
        print(f"    k={k}: silhouette={s:.4f}")
    print(f"    Best k by silhouette: {best_k_by_silhouette}")

    print(f"Step 5/6 — Training final K-Means model with k={FINAL_K}...")
    kmeans, labels = train_final_model(X_scaled, FINAL_K)
    final_silhouette = silhouette_score(X_scaled, labels)
    print(f"    Final K-Means silhouette score: {final_silhouette:.4f}")

    print(f"Step 5b/6 — Training DBSCAN model (min_samples={DBSCAN_MIN_SAMPLES})...")
    dbscan, dbscan_labels, eps_value, k_distances, knee_index = train_dbscan_model(
        X_scaled, DBSCAN_MIN_SAMPLES
    )
    dbscan_n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    dbscan_n_noise = int(np.sum(dbscan_labels == -1))
    print(f"    DBSCAN found {dbscan_n_clusters} clusters, eps={eps_value:.4f}, "
          f"noise points={dbscan_n_noise} ({dbscan_n_noise / len(df) * 100:.1f}%)")

    # NearestNeighbors fitted on the same training features — this is how
    # predict.py assigns a brand-new customer to a DBSCAN cluster later,
    # since DBSCAN itself has no .predict() method (see utils.predict_dbscan_cluster).
    dbscan_nn = NearestNeighbors(n_neighbors=1).fit(X_scaled)

    print("Step 6/6 — Building cluster names, comparison metrics + saving artifacts...")
    df["Cluster"] = labels
    df["DBSCAN_Cluster"] = dbscan_labels

    cluster_stats = df.groupby("Cluster")[features].mean()
    cluster_info = build_cluster_info(cluster_stats, df)
    for cid, info in cluster_info.items():
        print(f"    K-Means Cluster {cid}: {info['name']}")

    # Cluster naming for DBSCAN — same logic, but noise (-1) is excluded
    # since it has no meaningful average and isn't a real segment.
    dbscan_real = df[df["DBSCAN_Cluster"] != -1]
    if dbscan_n_clusters > 0:
        dbscan_cluster_stats = dbscan_real.groupby("DBSCAN_Cluster")[features].mean()
        dbscan_cluster_info = build_cluster_info(dbscan_cluster_stats, df)
    else:
        dbscan_cluster_stats = pd.DataFrame(columns=features)
        dbscan_cluster_info = {}
    for cid, info in dbscan_cluster_info.items():
        print(f"    DBSCAN Cluster {cid}: {info['name']}")

    df["Segment"] = df["Cluster"].map(lambda c: cluster_info[c]["name"])
    df["DBSCAN_Segment"] = df["DBSCAN_Cluster"].map(
        lambda c: dbscan_cluster_info[c]["name"] if c != -1 else "Noise / Outlier"
    )

    # Distance stats (needed at prediction time for the K-Means confidence
    # score, identical to the notebook's min_distance / max_distance calc)
    all_distances = kmeans.transform(X_scaled)
    nearest_distances = np.min(all_distances, axis=1)
    min_distance = float(nearest_distances.min())
    max_distance = float(nearest_distances.max())

    # Validation metrics for BOTH algorithms, so the app can show a
    # side-by-side comparison table (see notebook's comparison section)
    kmeans_extra_metrics = compute_cluster_metrics(X_scaled, labels)
    dbscan_metrics = compute_cluster_metrics(X_scaled, dbscan_labels)

    # ---- Save everything the app needs ----
    joblib.dump(kmeans, f"{MODELS_DIR}/kmeans.pkl")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
    joblib.dump(cluster_info, f"{MODELS_DIR}/cluster_info.pkl")
    joblib.dump(dbscan, f"{MODELS_DIR}/dbscan.pkl")
    joblib.dump(dbscan_nn, f"{MODELS_DIR}/dbscan_nn.pkl")
    joblib.dump(dbscan_labels, f"{MODELS_DIR}/dbscan_labels.pkl")
    joblib.dump(dbscan_cluster_info, f"{MODELS_DIR}/dbscan_cluster_info.pkl")

    cluster_stats_display = cluster_stats.copy()
    cluster_stats_display["Count"] = df.groupby("Cluster").size()
    cluster_stats_display["Segment Name"] = cluster_stats_display.index.map(
        lambda c: cluster_info[c]["name"]
    )
    cluster_stats_display.to_csv(f"{MODELS_DIR}/cluster_stats.csv")

    if dbscan_n_clusters > 0:
        dbscan_stats_display = dbscan_cluster_stats.copy()
        dbscan_stats_display["Count"] = dbscan_real.groupby("DBSCAN_Cluster").size()
        dbscan_stats_display["Segment Name"] = dbscan_stats_display.index.map(
            lambda c: dbscan_cluster_info[c]["name"]
        )
        dbscan_stats_display.to_csv(f"{MODELS_DIR}/dbscan_cluster_stats.csv")

    df.to_csv(f"{MODELS_DIR}/labeled_customers.csv", index=False)

    metrics = {
        "algorithm": "K-Means Clustering",
        "learning_type": "Unsupervised Learning",
        "features_used": features,
        "dataset_size": int(len(df)),
        "final_k": FINAL_K,
        "final_silhouette_score": round(final_silhouette, 4),
        "elbow_k_range": elbow_k_range,
        "elbow_wcss": wcss,
        "silhouette_k_range": sil_k_range,
        "silhouette_scores": sil_scores,
        "best_k_by_silhouette": best_k_by_silhouette,
        "min_centroid_distance": min_distance,
        "max_centroid_distance": max_distance,
        "income_mean": float(df["Annual Income (k$)"].mean()),
        "spending_mean": float(df["Spending Score (1-100)"].mean()),

        # ---- K-Means extra validation metrics ----
        "kmeans_davies_bouldin": kmeans_extra_metrics["davies_bouldin"],
        "kmeans_calinski_harabasz": kmeans_extra_metrics["calinski_harabasz"],

        # ---- DBSCAN (second algorithm) ----
        "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
        "dbscan_eps": round(eps_value, 4),
        "dbscan_n_clusters": dbscan_n_clusters,
        "dbscan_n_noise": dbscan_n_noise,
        "dbscan_noise_pct": round(dbscan_n_noise / len(df) * 100, 2),
        "dbscan_k_distance_curve": [round(float(d), 5) for d in k_distances],
        "dbscan_knee_index": knee_index,
        "dbscan_silhouette": dbscan_metrics["silhouette"],
        "dbscan_davies_bouldin": dbscan_metrics["davies_bouldin"],
        "dbscan_calinski_harabasz": dbscan_metrics["calinski_harabasz"],
    }
    with open(f"{MODELS_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nDone. Saved to models/:")
    print("  kmeans.pkl, scaler.pkl, cluster_info.pkl, cluster_stats.csv,")
    print("  dbscan.pkl, dbscan_nn.pkl, dbscan_labels.pkl, dbscan_cluster_info.pkl,")
    print("  dbscan_cluster_stats.csv, labeled_customers.csv, metrics.json")


if __name__ == "__main__":
    main()