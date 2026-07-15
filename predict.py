"""
predict.py
----------
Loads the artifacts saved by train_model.py (model, scaler, cluster info,
metrics) and exposes a single function, predict_customer_segment(), that
the Streamlit app calls on every prediction.

IMPORTANT: This module NEVER calls KMeans(...).fit(...) — it only loads an
already-trained model and calls .predict()/.transform() on it. If the
model/scaler files are missing, it raises a clear error telling you to run
train_model.py first, instead of silently retraining (which would violate
the "train once" requirement and also be slow for a live web app).
"""

import json
import os

import joblib
import numpy as np

from utils import (
    compute_confidence,
    confidence_level_from_score,
    generate_business_interpretation,
    generate_marketing_strategy,
    predict_dbscan_cluster,
)

MODELS_DIR = "models"

_REQUIRED_FILES = [
    "kmeans.pkl", "scaler.pkl", "cluster_info.pkl", "metrics.json",
    "dbscan.pkl", "dbscan_nn.pkl", "dbscan_labels.pkl", "dbscan_cluster_info.pkl",
]


class ModelNotTrainedError(RuntimeError):
    pass


def _check_artifacts_exist():
    missing = [f for f in _REQUIRED_FILES if not os.path.exists(os.path.join(MODELS_DIR, f))]
    if missing:
        raise ModelNotTrainedError(
            f"Missing model artifact(s): {missing}. "
            f"Run `python train_model.py` first to train and save the model."
        )


def load_artifacts():
    """
    Loads all saved artifacts from disk. Streamlit's @st.cache_resource
    (used in app.py) makes sure this only actually runs once per app
    session, not on every prediction click.

    Returns (kmeans, scaler, cluster_info, metrics, dbscan_bundle), where
    dbscan_bundle is itself a dict of everything needed to predict with the
    second algorithm (DBSCAN has no native .predict(), so we also need the
    fitted NearestNeighbors helper and the training labels — see
    predict_customer_segment_dbscan() below).
    """
    _check_artifacts_exist()
    kmeans = joblib.load(os.path.join(MODELS_DIR, "kmeans.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    cluster_info = joblib.load(os.path.join(MODELS_DIR, "cluster_info.pkl"))
    with open(os.path.join(MODELS_DIR, "metrics.json")) as f:
        metrics = json.load(f)

    dbscan_bundle = {
        "dbscan": joblib.load(os.path.join(MODELS_DIR, "dbscan.pkl")),
        "nn_model": joblib.load(os.path.join(MODELS_DIR, "dbscan_nn.pkl")),
        "labels": joblib.load(os.path.join(MODELS_DIR, "dbscan_labels.pkl")),
        "cluster_info": joblib.load(os.path.join(MODELS_DIR, "dbscan_cluster_info.pkl")),
        "eps": metrics["dbscan_eps"],
    }

    return kmeans, scaler, cluster_info, metrics, dbscan_bundle


def predict_customer_segment(income: float, spending: float, kmeans, scaler, cluster_info, metrics) -> dict:
    """
    Predicts the segment for ONE new customer.

    This is the same logic as the notebook's predict_customer_segment()
    function, adapted to (a) apply the saved scaler before predicting, since
    the model was trained on scaled features, and (b) use the min/max
    centroid distances that were computed once at training time and saved
    to metrics.json, instead of recomputing them from the raw dataset on
    every single prediction.
    """
    new_customer_raw = np.array([[income, spending]])
    new_customer_scaled = scaler.transform(new_customer_raw)

    predicted_cluster = int(kmeans.predict(new_customer_scaled)[0])

    distances = kmeans.transform(new_customer_scaled)[0]
    sorted_distances = np.sort(distances)
    assigned_distance = float(sorted_distances[0])
    second_nearest = float(sorted_distances[1])

    confidence = compute_confidence(
        assigned_distance,
        metrics["min_centroid_distance"],
        metrics["max_centroid_distance"],
    )
    confidence_level = confidence_level_from_score(confidence)

    info = cluster_info[predicted_cluster]

    interpretation = generate_business_interpretation(
        income, spending, info["name"],
        metrics["income_mean"], metrics["spending_mean"],
    )
    strategy = generate_marketing_strategy(info["name"])

    return {
        "cluster": predicted_cluster,
        "segment_name": info["name"],
        "membership": info["membership"],
        "offer": info["offer"],
        "assigned_distance": assigned_distance,
        "second_nearest_distance": second_nearest,
        "confidence": confidence,
        "confidence_level": confidence_level,
        "business_interpretation": interpretation,
        "marketing_strategy": strategy,
    }


def predict_customer_segment_dbscan(income: float, spending: float, scaler, dbscan_bundle: dict) -> dict:
    """
    Predicts the segment for ONE new customer using DBSCAN (the second,
    density-based algorithm) as a cross-check against K-Means.

    DBSCAN has no native .predict() for unseen points, so this uses the
    same nearest-trained-point workaround from the notebook
    (utils.predict_dbscan_cluster): find the nearest neighbour among the
    points DBSCAN already clustered; if it's within `eps` and isn't noise,
    adopt that neighbour's cluster, else flag this customer as an outlier.
    """
    new_customer_raw = np.array([[income, spending]])
    new_customer_scaled = scaler.transform(new_customer_raw)

    cluster_id, nearest_distance, is_noise = predict_dbscan_cluster(
        new_customer_scaled,
        dbscan_bundle["nn_model"],
        dbscan_bundle["labels"],
        dbscan_bundle["eps"],
    )

    if is_noise:
        return {
            "cluster": -1,
            "is_noise": True,
            "segment_name": "Noise / Outlier",
            "membership": "N/A",
            "offer": "N/A",
            "nearest_distance": nearest_distance,
        }

    info = dbscan_bundle["cluster_info"][cluster_id]
    return {
        "cluster": cluster_id,
        "is_noise": False,
        "segment_name": info["name"],
        "membership": info["membership"],
        "offer": info["offer"],
        "nearest_distance": nearest_distance,
    }


def compare_algorithms(kmeans_result: dict, dbscan_result: dict) -> dict:
    """
    Cross-validates one customer's K-Means prediction against its DBSCAN
    prediction. Two outcomes matter for the user:
      - DBSCAN agrees this is a real, dense segment (whether or not the
        segment NAME matches K-Means exactly) -> higher confidence.
      - DBSCAN flags the customer as noise/outlier -> K-Means was forced to
        assign a segment anyway (it always assigns every point to the
        nearest centroid), so that assignment deserves extra caution.
    """
    if dbscan_result["is_noise"]:
        agreement = False
        verdict = (
            "DBSCAN considers this customer an OUTLIER (not part of any dense group), "
            "while K-Means was forced to assign them to the nearest cluster regardless. "
            "Treat the K-Means segment assignment with extra caution for this customer."
        )
    elif dbscan_result["segment_name"] == kmeans_result["segment_name"]:
        agreement = True
        verdict = (
            "Both algorithms independently agree this customer belongs to the "
            f"'{kmeans_result['segment_name']}' segment. This agreement gives high "
            "confidence in the assignment."
        )
    else:
        agreement = True
        verdict = (
            "DBSCAN also places this customer in a real, dense cluster (though its "
            f"segment naming differs: '{dbscan_result['segment_name']}'). The customer "
            "is not an outlier, which supports the K-Means assignment, though the two "
            "algorithms group the data slightly differently near this point."
        )

    return {"agreement": agreement, "verdict": verdict}
