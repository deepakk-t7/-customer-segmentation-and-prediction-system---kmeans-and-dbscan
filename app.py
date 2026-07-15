"""
app.py
------
Customer Segmentation & Marketing Recommendation System — Streamlit frontend.

This file contains ONLY UI code. All ML logic lives in predict.py (loading
the trained model + running predictions) and utils.py (business-logic
helpers). The model is trained exactly once by train_model.py — this app
only ever loads the saved artifacts and calls .predict()/.transform() on
them, so it stays fast even with many users.

Run:
    streamlit run app.py
"""

from datetime import datetime
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from predict import (
    ModelNotTrainedError,
    compare_algorithms,
    load_artifacts,
    predict_customer_segment,
    predict_customer_segment_dbscan,
)

# --------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------- #

st.set_page_config(
    page_title="Customer Segmentation & Marketing Recommendation System",
    page_icon="🛍️",
    layout="wide",
)

CLUSTER_COLORS = {
    "Premium Customers": "#2ecc71",
    "High Income - Low Spending": "#e74c3c",
    "Potential Loyalists": "#3498db",
    "Budget Shoppers": "#f1c40f",
    "Average Customers": "#9b59b6",
}
DEFAULT_COLOR = "#7f8c8d"
NEW_CUSTOMER_COLOR = "#000000"


def color_for(segment_name: str) -> str:
    return CLUSTER_COLORS.get(segment_name, DEFAULT_COLOR)


# --------------------------------------------------------------------- #
# Cached artifact loading — only runs ONCE per app session, never retrains
# --------------------------------------------------------------------- #

@st.cache_resource
def get_model_artifacts():
    return load_artifacts()


@st.cache_data
def get_labeled_dataset():
    df = pd.read_csv("models/labeled_customers.csv")
    return df


# --------------------------------------------------------------------- #
# Load everything up front
# --------------------------------------------------------------------- #

try:
    kmeans, scaler, cluster_info, metrics, dbscan_bundle = get_model_artifacts()
    labeled_df = get_labeled_dataset()
except ModelNotTrainedError as e:
    st.error(str(e))
    st.info("From the project root, run:  `python train_model.py`")
    st.stop()

labeled_df["Segment"] = labeled_df["Cluster"].map(lambda c: cluster_info[c]["name"])

# Session state for prediction history (resets when the app restarts;
# downloadable as CSV at any time so nothing is lost mid-session)
if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_input" not in st.session_state:
    st.session_state.last_input = None
if "last_dbscan_result" not in st.session_state:
    st.session_state.last_dbscan_result = None
if "last_verdict" not in st.session_state:
    st.session_state.last_verdict = None

# --------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------- #

st.sidebar.title("🛍️ Segmentation System")

sidebar_section = st.sidebar.radio(
    "Navigate", ["🏠 Home", "🔮 Predict"]
)

# ============================================================
# PAGE: HOME
# ============================================================
if sidebar_section == "🏠 Home":
    st.title("🛍️ Customer Segmentation & Marketing Recommendation System")
    st.write(
        "This system segments mall customers into behaviourally distinct groups "
        "using **two independent clustering algorithms — K-Means and DBSCAN** — "
        "and generates a targeted marketing recommendation for each new customer "
        "based on their predicted segment. Running both algorithms lets us "
        "cross-validate the segments and flag potential outliers that K-Means "
        "would otherwise be forced to squeeze into the nearest cluster."
    )

    st.markdown("### Model Information")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Algorithms", "K-Means + DBSCAN")
    c2.metric("Learning Type", "Unsupervised")
    c3.metric("K-Means Clusters", metrics["final_k"])
    c4.metric("DBSCAN Clusters", metrics["dbscan_n_clusters"])
    c5.metric("Dataset Size", metrics["dataset_size"])

    st.markdown("### Validation Methods Used")
    v1, v2 = st.columns(2)
    with v1:
        st.markdown("**Elbow Method**")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(metrics["elbow_k_range"], metrics["elbow_wcss"], marker="o", color="teal")
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel("WCSS")
        ax.set_title("Elbow Method")
        st.pyplot(fig)
    with v2:
        st.markdown("**Silhouette Score**")
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        ax2.plot(metrics["silhouette_k_range"], metrics["silhouette_scores"], marker="o", color="darkorange")
        ax2.axvline(x=metrics["best_k_by_silhouette"], color="red", linestyle="--",
                    label=f"Best k = {metrics['best_k_by_silhouette']}")
        ax2.set_xlabel("Number of clusters (k)")
        ax2.set_ylabel("Silhouette Score")
        ax2.set_title("Silhouette Validation")
        ax2.legend()
        st.pyplot(fig2)

    st.success(
        f"Both methods agree on **k = {metrics['final_k']}** clusters "
        f"(final silhouette score: {metrics['final_silhouette_score']})."
    )

    st.markdown("### DBSCAN Validation — K-Distance Graph")
    st.write(
        "DBSCAN doesn't need the number of clusters specified upfront — instead it needs "
        "an `eps` (neighbourhood radius), which is picked automatically here using the "
        "**k-distance graph knee method**: the point of maximum curvature on this curve "
        "(same idea as the Elbow Method, applied to a different curve)."
    )
    k_dist = metrics["dbscan_k_distance_curve"]
    knee_idx = metrics["dbscan_knee_index"]
    fig_k, ax_k = plt.subplots(figsize=(9, 3.5))
    ax_k.plot(k_dist, color="steelblue", label=f"{metrics['dbscan_min_samples']}-th NN distance")
    ax_k.axhline(y=metrics["dbscan_eps"], color="red", linestyle="--",
                 label=f"Chosen eps = {metrics['dbscan_eps']:.2f}")
    ax_k.axvline(x=knee_idx, color="red", linestyle=":", alpha=0.5)
    ax_k.set_xlabel("Points sorted by distance")
    ax_k.set_ylabel("Distance")
    ax_k.set_title("K-Distance Graph (DBSCAN eps selection)")
    ax_k.legend()
    st.pyplot(fig_k)

    st.info(
        f"DBSCAN found **{metrics['dbscan_n_clusters']} clusters** with "
        f"**{metrics['dbscan_n_noise']} noise/outlier points** "
        f"({metrics['dbscan_noise_pct']}% of customers), using "
        f"eps={metrics['dbscan_eps']} and min_samples={metrics['dbscan_min_samples']}."
    )

    st.markdown("### ⚖️ Algorithm Comparison — K-Means vs DBSCAN")
    st.write(
        "Two independently trained models on the same data let us cross-validate the "
        "segments: broad agreement between them increases confidence that the segments "
        "are a real pattern in the data, not an artifact of one algorithm's assumptions."
    )

    def _fmt(v):
        return "N/A" if v is None else f"{v:.3f}"

    comparison_df = pd.DataFrame(
        {
            "K-Means": [
                _fmt(metrics["final_silhouette_score"]),
                metrics["final_k"],
                0,
            ],
            "DBSCAN": [
                _fmt(metrics["dbscan_silhouette"]),
                metrics["dbscan_n_clusters"],
                metrics["dbscan_n_noise"],
            ],
        },
        index=[
            "Silhouette Score (higher better)",
            "Number of Clusters",
            "Noise Points",
        ],
    )
    st.dataframe(comparison_df, use_container_width=True)

    st.markdown("### Discovered Customer Segments")
    tab_km_seg, tab_db_seg = st.tabs(["K-Means Segments", "DBSCAN Segments"])

    with tab_km_seg:
        seg_cols = st.columns(len(cluster_info))
        for col, (cid, info) in zip(seg_cols, cluster_info.items()):
            with col:
                color = color_for(info["name"])
                st.markdown(
                    f"""<div style="padding:12px;border-radius:10px;background-color:{color}22;
                    border-left:5px solid {color};">
                    <b style="color:{color};">{info['name']}</b><br>
                    <span style="font-size:13px;">{info['membership']}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

    with tab_db_seg:
        if dbscan_bundle["cluster_info"]:
            seg_cols_db = st.columns(len(dbscan_bundle["cluster_info"]))
            for col, (cid, info) in zip(seg_cols_db, dbscan_bundle["cluster_info"].items()):
                with col:
                    color = color_for(info["name"])
                    st.markdown(
                        f"""<div style="padding:12px;border-radius:10px;background-color:{color}22;
                        border-left:5px solid {color};">
                        <b style="color:{color};">{info['name']}</b><br>
                        <span style="font-size:13px;">{info['membership']}</span>
                        </div>""",
                        unsafe_allow_html=True,
                    )
        else:
            st.warning("DBSCAN did not find any real clusters (only noise) on this dataset/eps.")
        st.caption(
            f"DBSCAN additionally flags {metrics['dbscan_n_noise']} customers as "
            "**Noise / Outliers** — these don't fit neatly into any dense segment."
        )

    st.markdown("---")
    st.markdown("### 📊 Explore All Customer Segments")

    tab_km_plot, tab_db_plot = st.tabs(["K-Means View", "DBSCAN View"])

    with tab_km_plot:
        fig, ax = plt.subplots(figsize=(9, 7))
        for cid, info in cluster_info.items():
            subset = labeled_df[labeled_df["Cluster"] == cid]
            ax.scatter(
                subset["Annual Income (k$)"], subset["Spending Score (1-100)"],
                s=45, color=color_for(info["name"]), label=info["name"], alpha=0.75,
            )
        centroids_original = scaler.inverse_transform(kmeans.cluster_centers_)
        ax.scatter(centroids_original[:, 0], centroids_original[:, 1],
                   s=220, c="black", marker="X", label="Centroids", edgecolors="white")
        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")
        ax.set_title("All Customers by Segment — K-Means")
        ax.legend(fontsize=8)
        st.pyplot(fig)

        st.markdown("#### Segment Profile Table (K-Means)")
        cluster_stats = pd.read_csv("models/cluster_stats.csv")
        st.dataframe(cluster_stats, use_container_width=True, hide_index=True)

    with tab_db_plot:
        fig_db, ax_db = plt.subplots(figsize=(9, 7))
        for label in sorted(labeled_df["DBSCAN_Cluster"].unique()):
            subset = labeled_df[labeled_df["DBSCAN_Cluster"] == label]
            if label == -1:
                ax_db.scatter(
                    subset["Annual Income (k$)"], subset["Spending Score (1-100)"],
                    s=45, c="grey", marker="x", label="Noise", alpha=0.75,
                )
            else:
                seg_name = dbscan_bundle["cluster_info"][label]["name"]
                ax_db.scatter(
                    subset["Annual Income (k$)"], subset["Spending Score (1-100)"],
                    s=45, color=color_for(seg_name), label=seg_name, alpha=0.75,
                )
        ax_db.set_xlabel("Annual Income (k$)")
        ax_db.set_ylabel("Spending Score (1-100)")
        ax_db.set_title(
            f"All Customers by Segment — DBSCAN "
            f"({metrics['dbscan_n_clusters']} clusters, {metrics['dbscan_n_noise']} noise)"
        )
        ax_db.legend(fontsize=8)
        st.pyplot(fig_db)

        st.markdown("#### Segment Profile Table (DBSCAN)")
        try:
            dbscan_cluster_stats = pd.read_csv("models/dbscan_cluster_stats.csv")
            st.dataframe(dbscan_cluster_stats, use_container_width=True, hide_index=True)
        except FileNotFoundError:
            st.warning("No DBSCAN cluster profile table available (DBSCAN found only noise).")

    st.markdown("#### Raw Labeled Dataset")
    st.dataframe(labeled_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download full labeled dataset (CSV)",
        labeled_df.to_csv(index=False),
        file_name="labeled_customers.csv", mime="text/csv",
    )


# ============================================================
# PAGE: PREDICT
# ============================================================
elif sidebar_section == "🔮 Predict":
    st.title("🔮 Predict Customer Segment")

    col_input, col_result = st.columns([1, 1.4])

    with col_input:
        st.subheader("Customer Input")
        income = st.number_input("Annual Income (k$)", min_value=0, max_value=500, value=60, step=1)
        spending = st.slider("Spending Score (1-100)", min_value=1, max_value=100, value=50)

        b1, b2 = st.columns(2)
        predict_clicked = b1.button("🔍 Predict Customer Segment", type="primary", use_container_width=True)
        reset_clicked = b2.button("🔄 Reset", use_container_width=True)

        if reset_clicked:
            st.session_state.last_result = None
            st.session_state.last_input = None
            st.session_state.last_dbscan_result = None
            st.session_state.last_verdict = None
            st.rerun()

        if predict_clicked:
            result = predict_customer_segment(income, spending, kmeans, scaler, cluster_info, metrics)
            dbscan_result = predict_customer_segment_dbscan(income, spending, scaler, dbscan_bundle)
            verdict = compare_algorithms(result, dbscan_result)

            st.session_state.last_result = result
            st.session_state.last_dbscan_result = dbscan_result
            st.session_state.last_verdict = verdict
            st.session_state.last_input = {"income": income, "spending": spending}
            st.session_state.history.append({
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Income (k$)": income,
                "Spending Score": spending,
                "Predicted Segment (K-Means)": result["segment_name"],
                "Predicted Segment (DBSCAN)": dbscan_result["segment_name"],
                "Confidence (%)": round(result["confidence"], 2),
                "Recommended Membership": result["membership"],
            })

    with col_result:
        if st.session_state.last_result is None:
            st.info("👈 Enter customer details and click **Predict Customer Segment**.")
        else:
            result = st.session_state.last_result
            inp = st.session_state.last_input
            color = color_for(result["segment_name"])

            st.markdown(
                f"""<div style="padding:18px;border-radius:12px;background-color:{color}22;
                border-left:6px solid {color};">
                <h3 style="margin-top:0;color:{color};">{result['segment_name']}</h3>
                <p><b>Predicted Cluster:</b> {result['cluster']}</p>
                </div>""",
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Distance to Centroid", f"{result['assigned_distance']:.3f}")
            m2.metric("2nd Closest Distance", f"{result['second_nearest_distance']:.3f}")
            m3.metric("Confidence", f"{result['confidence']:.1f}% ({result['confidence_level']})")

            st.markdown("#### Business Interpretation")
            st.markdown(result["business_interpretation"])

            st.markdown("#### Marketing Recommendation")
            rc1, rc2 = st.columns(2)
            rc1.markdown(f"**Recommended Membership**  \n{result['membership']}")
            rc2.markdown(f"**Recommended Offers**  \n{result['offer']}")
            st.markdown("**Marketing Strategy**")
            st.markdown(result["marketing_strategy"])

    # ---- Cross-Validation with DBSCAN (second algorithm) ----
    if st.session_state.last_result is not None:
        st.markdown("---")
        st.subheader("✅ Prediction Validation")
        st.caption(
            "The prediction is validated by comparing the K-Means result with the DBSCAN clustering result."
        )

        result = st.session_state.last_result
        dbscan_result = st.session_state.last_dbscan_result
        verdict = st.session_state.last_verdict

        cv1, cv2 = st.columns(2)
        with cv1:
            color = color_for(result["segment_name"])
            st.markdown(
                f"""<div style="padding:14px;border-radius:10px;background-color:{color}22;
                border-left:5px solid {color};">
                <b>K-Means</b><br>
                <span style="color:{color};font-size:17px;">{result['segment_name']}</span><br>
                <span style="font-size:13px;">Cluster {result['cluster']} · confidence {result['confidence']:.1f}%</span>
                </div>""",
                unsafe_allow_html=True,
            )
        with cv2:
            if dbscan_result["is_noise"]:
                st.markdown(
                    """<div style="padding:14px;border-radius:10px;background-color:#95a5a622;
                    border-left:5px solid #7f8c8d;">
                    <b>DBSCAN</b><br>
                    <span style="color:#7f8c8d;font-size:17px;">Noise / Outlier</span><br>
                    <span style="font-size:13px;">Doesn't fit any dense segment</span>
                    </div>""",
                    unsafe_allow_html=True,
                )
            else:
                color_db = color_for(dbscan_result["segment_name"])
                st.markdown(
                    f"""<div style="padding:14px;border-radius:10px;background-color:{color_db}22;
                    border-left:5px solid {color_db};">
                    <b>DBSCAN</b><br>
                    <span style="color:{color_db};font-size:17px;">{dbscan_result['segment_name']}</span><br>
                    <span style="font-size:13px;">Cluster {dbscan_result['cluster']}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

        if dbscan_result["is_noise"]:
            st.warning(
                "⚠️ DBSCAN identified this customer as an outlier. The K-Means prediction should be interpreted with caution."
            )
        elif verdict["agreement"] and dbscan_result["segment_name"] == result["segment_name"]:
            st.success(
                "✅ Both K-Means and DBSCAN support this customer classification."
            )
        else:
            st.info(
                f"ℹ️ The algorithms produced different segments. K-Means classified the customer as '{result['segment_name']}', while DBSCAN grouped it as '{dbscan_result['segment_name']}'. This difference occurs because DBSCAN groups customers based on data density rather than a fixed number of clusters."
            )

    # ---- Visualization (only shown once a prediction has been made) ----
    if st.session_state.last_result is not None:
        st.markdown("---")
        st.subheader("📈 Cluster Visualization")
        result = st.session_state.last_result
        dbscan_result = st.session_state.last_dbscan_result
        inp = st.session_state.last_input

        viz1, viz2 = st.columns(2)

        with viz1:
            fig, ax = plt.subplots(figsize=(7, 6))
            for cid, info in cluster_info.items():
                subset = labeled_df[labeled_df["Cluster"] == cid]
                ax.scatter(
                    subset["Annual Income (k$)"], subset["Spending Score (1-100)"],
                    s=45, color=color_for(info["name"]), label=info["name"], alpha=0.55,
                )

            # Centroids — inverse-transform back to the original (unscaled) units
            centroids_original = scaler.inverse_transform(kmeans.cluster_centers_)
            ax.scatter(
                centroids_original[:, 0], centroids_original[:, 1],
                s=160, c="black", marker="X", label="Centroids", edgecolors="white",
            )

            # The predicted customer — large star marker, distinct color
            ax.scatter(
                inp["income"], inp["spending"],
                s=400, c=NEW_CUSTOMER_COLOR, marker="*", label="New Customer",
                edgecolors="white", linewidths=1.5, zorder=5,
            )

            ax.set_xlabel("Annual Income (k$)")
            ax.set_ylabel("Spending Score (1-100)")
            ax.set_title("K-Means: New Customer's Location")
            ax.legend(loc="best", fontsize=7)
            st.pyplot(fig)

        with viz2:
            fig_db, ax_db = plt.subplots(figsize=(7, 6))
            for label in sorted(labeled_df["DBSCAN_Cluster"].unique()):
                subset = labeled_df[labeled_df["DBSCAN_Cluster"] == label]
                if label == -1:
                    ax_db.scatter(
                        subset["Annual Income (k$)"], subset["Spending Score (1-100)"],
                        s=45, c="grey", marker="x", label="Noise", alpha=0.6,
                    )
                else:
                    seg_name = dbscan_bundle["cluster_info"][label]["name"]
                    ax_db.scatter(
                        subset["Annual Income (k$)"], subset["Spending Score (1-100)"],
                        s=45, color=color_for(seg_name), label=seg_name, alpha=0.7,
                    )

            new_customer_marker_color = "#7f8c8d" if dbscan_result["is_noise"] else NEW_CUSTOMER_COLOR
            ax_db.scatter(
                inp["income"], inp["spending"],
                s=400, c=new_customer_marker_color, marker="*",
                label="New Customer (outlier)" if dbscan_result["is_noise"] else "New Customer",
                edgecolors="white", linewidths=1.5, zorder=5,
            )

            ax_db.set_xlabel("Annual Income (k$)")
            ax_db.set_ylabel("Spending Score (1-100)")
            ax_db.set_title("DBSCAN: New Customer's Location")
            ax_db.legend(loc="best", fontsize=7)
            st.pyplot(fig_db)

        # ---- Downloads ----
        st.markdown("#### Download This Prediction")
        d1, d2 = st.columns(2)

        report_df = pd.DataFrame([{
            "Income (k$)": inp["income"],
            "Spending Score": inp["spending"],
            "Predicted Cluster (K-Means)": result["cluster"],
            "Segment (K-Means)": result["segment_name"],
            "Confidence (%)": round(result["confidence"], 2),
            "DBSCAN Segment": "Noise / Outlier" if dbscan_result["is_noise"] else dbscan_result["segment_name"],
            "Algorithms Agree": not dbscan_result["is_noise"],
            "Recommended Membership": result["membership"],
            "Recommended Offers": result["offer"],
        }])
        d1.download_button(
            "⬇️ Download as CSV", report_df.to_csv(index=False),
            file_name="prediction_report.csv", mime="text/csv", use_container_width=True,
        )

        def sanitize_for_pdf(text: str) -> str:
            """
            fpdf2's default core fonts (Helvetica etc.) only support the
            Latin-1 character set. Any character outside that range (smart
            quotes, em-dashes, emoji, rupee symbol, etc.) will either raise
            an encoding error or the confusing 'not enough horizontal space'
            error. Replace common offenders and strip anything else that
            doesn't fit, so PDF generation never crashes regardless of what
            ends up in the business-interpretation / strategy text.
            """
            replacements = {
                "\u2014": "-", "\u2013": "-",   # em dash, en dash
                "\u2018": "'", "\u2019": "'",   # curly single quotes
                "\u201c": '"', "\u201d": '"',   # curly double quotes
                "\u2026": "...",                 # ellipsis
                "\u20b9": "Rs.",                 # rupee symbol
            }
            for bad, good in replacements.items():
                text = text.replace(bad, good)
            # Drop any remaining character that Latin-1 can't encode
            return text.encode("latin-1", errors="ignore").decode("latin-1")

        def build_pdf_report() -> bytes:
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 16)
            pdf.cell(0, 10, "Customer Segment Prediction Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_font("Helvetica", "", 11)
            pdf.ln(4)
            lines = [
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "",
                f"Annual Income: {inp['income']} k$",
                f"Spending Score: {inp['spending']}",
                f"Predicted Cluster: {result['cluster']}",
                f"Segment: {result['segment_name']}",
                f"Distance to Centroid: {result['assigned_distance']:.3f}",
                f"Second Closest Distance: {result['second_nearest_distance']:.3f}",
                f"Confidence: {result['confidence']:.1f}% ({result['confidence_level']})",
                "",
                "DBSCAN Cross-Validation:",
                f"DBSCAN Segment: {'Noise / Outlier' if dbscan_result['is_noise'] else dbscan_result['segment_name']}",
                st.session_state.last_verdict["verdict"],
                "",
                f"Recommended Membership: {result['membership']}",
                f"Recommended Offers: {result['offer']}",
                "",
                "Business Interpretation:",
                result["business_interpretation"],
                "",
                "Marketing Strategy:",
                result["marketing_strategy"],
            ]
            for line in lines:
                pdf.multi_cell(0, 7, sanitize_for_pdf(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            return bytes(pdf.output())

        d2.download_button(
            "⬇️ Download as PDF", build_pdf_report(),
            file_name="prediction_report.pdf", mime="application/pdf", use_container_width=True,
        )

    # ---- Prediction History (merged into the Predict page, below Predict) ----
    st.markdown("---")
    st.subheader("🕘 Prediction History")
    st.caption(
        "Every prediction made in this session is logged here. "
        "History resets when the app restarts — download it as CSV to keep a record."
    )

    if not st.session_state.history:
        st.info("No predictions made yet this session. Make one above to see it here.")
    else:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        hc1, hc2 = st.columns(2)
        hc1.download_button(
            "⬇️ Download History as CSV", history_df.to_csv(index=False),
            file_name="prediction_history.csv", mime="text/csv", use_container_width=True,
        )
        if hc2.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()