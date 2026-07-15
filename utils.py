"""
utils.py
--------
Pure business-logic helpers shared by train_model.py and predict.py.

Kept deliberately free of any Streamlit / UI code and free of any
model-training code, so it can be imported anywhere (training script,
prediction module, a future FastAPI service, tests, etc.) without pulling
in unrelated dependencies.

This is a direct port of the labeling / confidence / recommendation logic
from the original notebook's "Customer Prediction Module" cell — the logic
itself is unchanged, just reorganized into reusable functions.
"""

from datetime import datetime

import numpy as np
import pandas as pd

# --------------------------------------------------------------------- #
# Cluster naming (identical logic to the notebook's label_cluster function)
# --------------------------------------------------------------------- #


def label_cluster(row: pd.Series, income_mean: float, income_std: float,
                   spending_mean: float, spending_std: float,
                   z_threshold: float = 0.35) -> dict:
    """
    Assigns a business-friendly name + membership tier + offers to a cluster,
    based on how far its average Income/Spending sit from the OVERALL
    customer base's mean (in standard deviations), not just a 4-quadrant
    median split.

    A "dead zone" around 0 (controlled by z_threshold) is what lets a
    genuine 'Average Customers' segment exist — without it, a cluster that's
    only slightly above the median on both features would get lumped in
    with 'Premium', even though it isn't really a premium segment. This is
    a deliberate improvement over the notebook's original 4-bucket median
    split, which could double-label two different clusters as identical
    segments when there are 5+ clusters.

    This is intentionally DYNAMIC (not a hardcoded cluster-id -> name
    mapping), so it self-corrects if the model is retrained and cluster ids
    shuffle.
    """
    z_income = (row["Annual Income (k$)"] - income_mean) / income_std
    z_spending = (row["Spending Score (1-100)"] - spending_mean) / spending_std

    high_income = z_income >= z_threshold
    low_income = z_income <= -z_threshold
    high_spending = z_spending >= z_threshold
    low_spending = z_spending <= -z_threshold

    if high_income and high_spending:
        return {
            "name": "Premium Customers",
            "membership": "Platinum Membership",
            "offer": "VIP Events, Luxury Products, Early Access",
        }
    elif high_income and low_spending:
        return {
            "name": "High Income - Low Spending",
            "membership": "Exclusive Membership",
            "offer": "Personalized Recommendations, Premium Coupons",
        }
    elif low_income and high_spending:
        return {
            "name": "Potential Loyalists",
            "membership": "Gold Membership",
            "offer": "Reward Points, Seasonal Discounts",
        }
    elif low_income and low_spending:
        return {
            "name": "Budget Shoppers",
            "membership": "Silver Membership",
            "offer": "Coupons, Cashback, Festival Discounts",
        }
    else:
        # Near the overall average on at least one axis, and not strongly
        # extreme on the other -> genuinely a "middle" segment.
        return {
            "name": "Average Customers",
            "membership": "Standard Membership",
            "offer": "General Promotions, Seasonal Bundles",
        }


def build_cluster_info(cluster_stats: pd.DataFrame, df: pd.DataFrame) -> dict:
    """
    cluster_stats: DataFrame indexed by cluster id, with columns
    'Annual Income (k$)' and 'Spending Score (1-100)' (cluster averages).
    df: the full labeled customer dataframe (used to compute the overall
    mean/std that cluster averages are compared against).

    Returns {cluster_id: {"name":..., "membership":..., "offer":...}}
    """
    income_mean = df["Annual Income (k$)"].mean()
    income_std = df["Annual Income (k$)"].std()
    spending_mean = df["Spending Score (1-100)"].mean()
    spending_std = df["Spending Score (1-100)"].std()
    return {
        cid: label_cluster(row, income_mean, income_std, spending_mean, spending_std)
        for cid, row in cluster_stats.iterrows()
    }


# --------------------------------------------------------------------- #
# Confidence scoring (identical logic to the notebook)
# --------------------------------------------------------------------- #


def confidence_level_from_score(confidence: float) -> str:
    if confidence >= 85:
        return "Very High"
    elif confidence >= 70:
        return "High"
    elif confidence >= 50:
        return "Moderate"
    else:
        return "Low"


def compute_confidence(assigned_distance: float, min_distance: float, max_distance: float) -> float:
    """
    Normalizes the distance-to-assigned-centroid into a 0-100% confidence
    score, using the min/max "nearest centroid distance" observed across the
    ENTIRE training set as the reference range. A customer sitting almost
    exactly on a centroid (distance ~= min_distance) gets ~100% confidence;
    one sitting near the boundary of the training data's spread gets ~0%.
    """
    distance_range = max_distance - min_distance
    if distance_range == 0:
        distance_range = 1e-9  # guard against divide-by-zero on degenerate data
    confidence = (1 - (assigned_distance - min_distance) / distance_range) * 100
    return float(np.clip(confidence, 0, 100))


# --------------------------------------------------------------------- #
# Business interpretation text (new — required by the web app spec)
# --------------------------------------------------------------------- #


def generate_business_interpretation(income: float, spending: float, segment_name: str,
                                      income_mean: float, spending_mean: float) -> str:
    """Returns a short business summary for display in the web app."""
    income_text = "Above-average annual income" if income >= income_mean else "Below-average annual income"
    spending_text = "High spending behaviour" if spending >= spending_mean else "Low spending behaviour"

    summaries = {
        "Premium Customers": "• High-value customer\n• Strong purchasing potential",
        "High Income - Low Spending": "• Untapped purchasing potential\n• Opportunity to increase engagement",
        "Potential Loyalists": "• Active buyer\n• Likely to become a loyal customer",
        "Budget Shoppers": "• Price-sensitive customer\n• Responds well to discounts",
        "Average Customers": "• Balanced purchasing behaviour\n• Suitable for regular campaigns",
    }

    return (
        f"• {income_text}\n"
        f"• {spending_text}\n"
        f"{summaries.get(segment_name, '• Standard customer profile')}"
    )


def generate_marketing_strategy(segment_name: str) -> str:
    """Returns short marketing recommendations."""
    strategies = {
        "Premium Customers": "• VIP membership\n• Early access to products\n• Focus on retention",
        "High Income - Low Spending": "• Personalized recommendations\n• Premium product promotions\n• Moderate discounts",
        "Potential Loyalists": "• Reward points\n• Seasonal offers\n• Encourage repeat purchases",
        "Budget Shoppers": "• Coupons and cashback\n• Festival discounts\n• Value-focused campaigns",
        "Average Customers": "• General promotions\n• Bundle offers\n• Increase engagement",
    }
    return strategies.get(segment_name, "• General marketing campaign")


# --------------------------------------------------------------------- #
# Prediction history record (used by the Streamlit app for the history table)
# --------------------------------------------------------------------- #


def new_history_record(income: float, spending: float, segment_name: str,
                        confidence: float, membership: str) -> dict:
    return {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Income (k$)": income,
        "Spending Score": spending,
        "Predicted Segment": segment_name,
        "Confidence (%)": round(confidence, 2),
        "Recommended Membership": membership,
    }


# --------------------------------------------------------------------- #
# DBSCAN helpers (second algorithm — used for comparison + validation
# against K-Means, both at training time and at prediction time)
# --------------------------------------------------------------------- #


def compute_dbscan_eps(X_scaled: np.ndarray, min_samples: int):
    """
    Automatically picks a good `eps` for DBSCAN using the k-distance graph
    "knee" method:
      1. For every point, find the distance to its `min_samples`-th nearest
         neighbour.
      2. Sort those distances ascending -> this is the k-distance curve.
      3. Find the point of maximum curvature ("knee") on that curve: draw a
         straight line from the curve's first point to its last point, and
         find the point on the curve farthest from that line.

    This is the same idea as the Elbow Method for K-Means, just applied to
    a different curve, so it doesn't require eyeballing a plot.

    Returns
    -------
    eps_value : float
    k_distances : np.ndarray            (sorted curve, for plotting)
    knee_index : int                    (index of the chosen point, for plotting)
    """
    from sklearn.neighbors import NearestNeighbors

    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors.fit(X_scaled)
    distances, _ = neighbors.kneighbors(X_scaled)
    k_distances = np.sort(distances[:, min_samples - 1])

    n_points = len(k_distances)
    all_coords = np.vstack((np.arange(n_points), k_distances)).T
    first_point = all_coords[0]
    line_vec = all_coords[-1] - first_point
    line_vec_norm = line_vec / np.sqrt(np.sum(line_vec ** 2))

    vec_from_first = all_coords - first_point
    scalar_proj = np.dot(vec_from_first, line_vec_norm)
    vec_along_line = np.outer(scalar_proj, line_vec_norm)
    vec_to_line = vec_from_first - vec_along_line
    dist_to_line = np.sqrt(np.sum(vec_to_line ** 2, axis=1))

    knee_index = int(np.argmax(dist_to_line))
    eps_value = float(k_distances[knee_index])
    return eps_value, k_distances, knee_index


def compute_cluster_metrics(X_scaled: np.ndarray, labels: np.ndarray) -> dict:
    """
    Computes Silhouette, Davies-Bouldin, and Calinski-Harabasz scores for a
    set of cluster labels.

    If `labels` contains DBSCAN noise points (label == -1), those are
    excluded before scoring, since noise doesn't belong to any cluster and
    would distort all three metrics. Returns None-valued metrics if fewer
    than 2 real clusters remain (metrics are undefined for < 2 clusters).
    """
    from sklearn.metrics import (
        calinski_harabasz_score,
        davies_bouldin_score,
        silhouette_score,
    )

    labels = np.asarray(labels)
    mask = labels != -1
    X_valid = X_scaled[mask]
    labels_valid = labels[mask]

    if len(set(labels_valid)) < 2:
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}

    return {
        "silhouette": float(silhouette_score(X_valid, labels_valid)),
        "davies_bouldin": float(davies_bouldin_score(X_valid, labels_valid)),
        "calinski_harabasz": float(calinski_harabasz_score(X_valid, labels_valid)),
    }


def predict_dbscan_cluster(new_point_scaled: np.ndarray, nn_model, dbscan_labels: np.ndarray,
                            eps_value: float):
    """
    DBSCAN has no native .predict() for brand-new points — a new point might
    fall in a region whose density wasn't part of the original fit. The
    standard practical workaround, used here:
      1. Find the new point's nearest neighbour among the training points
         DBSCAN already clustered (`nn_model` is a NearestNeighbors(n=1)
         fitted on the same scaled training features).
      2. If that neighbour is within `eps` distance AND belongs to a real
         cluster (not noise), assign the new point to that cluster.
      3. Otherwise, treat the new point as noise/outlier.

    Returns (cluster_id, nearest_distance, is_noise). cluster_id is -1 when
    is_noise is True.
    """
    dist, idx = nn_model.kneighbors(new_point_scaled)
    nearest_distance = float(dist[0][0])
    nearest_label = int(dbscan_labels[idx[0][0]])

    if nearest_distance <= eps_value and nearest_label != -1:
        return nearest_label, nearest_distance, False
    return -1, nearest_distance, True