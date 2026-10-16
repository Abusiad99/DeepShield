"""
dashboard.py
------------
Professional Streamlit dashboard for the DeepShield project.

Reads prediction history from SQLite (via src.db) and reads existing
training/evaluation plots from outputs/. Does not touch the training,
preprocessing, or prediction pipeline in any way -- purely a read-only
visualization layer on top of what those pipelines already produce.

Run with:
    streamlit run dashboard.py
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

import json

from src import config, db

st.set_page_config(
    page_title="DeepShield Dashboard",
    page_icon="🛡️",
    layout="wide",
)


def _history_to_dataframe(records) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(
            columns=["id", "timestamp", "filename", "predicted_class",
                     "confidence", "risk_score", "should_alert"]
        )
    return pd.DataFrame([r.__dict__ for r in records])


def render_header() -> None:
    st.title("🛡️ DeepShield — Network Intrusion Detection Dashboard")
    st.caption(
        "LSTM-based intrusion detection on CIC-IDS-2017 — live prediction "
        "history, model evaluation, and training diagnostics."
    )


def load_manifest():
    """Reads the trained model's manifest (no TensorFlow needed). None if no model."""
    try:
        with open(config.MANIFEST_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def render_model_status(manifest) -> None:
    st.subheader("Trained model")
    if not manifest:
        st.error(
            "No trained model in models/ — the web app will not make predictions. "
            "Train once with `python -m src.train` after placing the CIC-IDS-2017 CSVs in "
            "`datasets/CIC-IDS-2017/` (or pull the trained files of models/ from Git)."
        )
        return
    m = manifest.get("metrics", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model version", manifest.get("model_version", "?"))
    c2.metric("Test accuracy", f"{m.get('test_accuracy', 0):.4f}" if m.get("test_accuracy") is not None else "n/a")
    c3.metric("Attack detection rate (test)",
              f"{m['test_attack_detection_rate'] * 100:.2f} %" if m.get("test_attack_detection_rate") is not None else "n/a")
    c4.metric("False-positive rate (test)",
              f"{m['test_false_positive_rate'] * 100:.2f} %" if m.get("test_false_positive_rate") is not None else "n/a")
    st.caption(
        f"Trained {manifest.get('created_at', '?')} on {manifest.get('training', {}).get('data', {}).get('total_rows', 0):,} "
        f"rows · {len(manifest.get('features', {}).get('model_features', []))} features · attack threshold "
        f"{manifest.get('decision', {}).get('attack_threshold', 0):.3f} (calibrated on validation data). "
        "Metrics are from the held-out test split of CIC-IDS-2017; they are not live-traffic accuracy."
    )
    if m.get("weak_classes"):
        st.warning("Weak classes on the test split: " + ", ".join(m["weak_classes"]))


def render_kpis(stats: dict) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Files analysed", f"{stats['total_predictions']:,}")
    col2.metric("Files flagged as attack", f"{stats['total_attacks']:,}")
    col3.metric("High-Risk Alerts Triggered", f"{stats['total_alerts']:,}")
    normal = stats["total_predictions"] - stats["total_attacks"]
    col4.metric("Files classified Normal", f"{normal:,}")


def render_live(stats: dict, rows: list) -> None:
    st.subheader("Live monitor detections (python -m src.live)")
    if not rows:
        st.info("No live detections recorded. Start the monitor with `python -m src.live --interface <name>` "
                "or `--pcap file.pcap`. Live-traffic accuracy has not been validated.")
        return
    c1, c2 = st.columns([1, 2])
    c1.metric("Flows classified as attack", f"{stats['total_detections']:,}")
    if stats["by_class"]:
        c2.bar_chart(pd.DataFrame({"class": list(stats["by_class"]), "flows": list(stats["by_class"].values())}).set_index("class"))
    st.dataframe(pd.DataFrame(rows), width="stretch", height=300)


def render_attack_distribution(stats: dict) -> None:
    st.subheader("Attack Distribution")
    by_class = stats.get("by_class", {})
    if not by_class:
        st.info("No predictions recorded yet.")
        return
    dist_df = pd.DataFrame(
        {"class": list(by_class.keys()), "count": list(by_class.values())}
    ).set_index("class")
    st.bar_chart(dist_df)


def render_history_section(df: pd.DataFrame) -> None:
    st.subheader("Prediction History")

    with st.expander("Search & filter", expanded=False):
        c1, c2, c3 = st.columns(3)
        filename_filter = c1.text_input("Filename contains")
        class_options = ["All"] + sorted(df["predicted_class"].unique().tolist()) if not df.empty else ["All"]
        class_filter = c2.selectbox("Predicted class", class_options)
        min_risk = c3.slider("Minimum risk score", 0, 100, 0)

    filtered = df.copy()
    if filename_filter:
        filtered = filtered[filtered["filename"].str.contains(filename_filter, case=False, na=False)]
    if class_filter and class_filter != "All":
        filtered = filtered[filtered["predicted_class"] == class_filter]
    if not filtered.empty:
        filtered = filtered[filtered["risk_score"] >= min_risk]

    st.dataframe(filtered, width="stretch", height=350)

    st.subheader("Latest Predictions")
    st.dataframe(df.head(10), width="stretch")


def render_distributions(df: pd.DataFrame) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Confidence Distribution")
        if not df.empty:
            st.bar_chart(df["confidence"])
        else:
            st.info("No data yet.")
    with col2:
        st.subheader("Risk Score Distribution")
        if not df.empty:
            st.bar_chart(df["risk_score"])
        else:
            st.info("No data yet.")


def render_static_plots() -> None:
    st.subheader("Model Evaluation & Training Diagnostics")

    plots = [
        ("Confusion Matrix (test split)", config.CONFUSION_MATRIX_PATH),
        ("ROC Curves (test split)", config.ROC_CURVE_PATH),
        ("Training Accuracy Curve", config.TRAINING_ACCURACY_PLOT_PATH),
        ("Training Loss Curve", config.TRAINING_LOSS_PLOT_PATH),
    ]

    cols = st.columns(2)
    for i, (title, path) in enumerate(plots):
        with cols[i % 2]:
            st.markdown(f"**{title}**")
            if os.path.exists(path):
                st.image(path, width="stretch")
            else:
                st.info(f"Not generated yet. Run `python -m src.train` to produce {os.path.basename(path)}.")

    with st.expander("Additional evaluation plots"):
        extra_plots = [
            ("Precision-Recall Curve", config.PRECISION_RECALL_CURVE_PATH),
            ("Evaluation report", None),
        ]
        cols2 = st.columns(2)
        for i, (title, path) in enumerate(extra_plots):
            with cols2[i % 2]:
                st.markdown(f"**{title}**")
                if path is None:
                    report = os.path.join(config.EVALUATION_DIR, "evaluation_report.md")
                    if os.path.exists(report):
                        st.markdown(open(report, encoding="utf-8").read())
                    else:
                        st.info("Not generated yet: outputs/evaluation/evaluation_report.md.")
                elif os.path.exists(path):
                    st.image(path, width="stretch")
                else:
                    st.info(f"Not generated yet: {os.path.basename(path)}.")


def main() -> None:
    render_header()
    render_model_status(load_manifest())
    st.divider()

    stats = db.get_stats()
    records = db.get_all_predictions()
    df = _history_to_dataframe(records)

    render_kpis(stats)
    st.divider()

    left, right = st.columns([1, 1])
    with left:
        render_attack_distribution(stats)
    with right:
        render_distributions(df)

    st.divider()
    render_history_section(df)

    st.divider()
    render_live(db.get_live_stats(), db.get_live_detections(200))

    st.divider()
    render_static_plots()

    st.sidebar.header("DeepShield")
    st.sidebar.write(f"Database: `{config.DATABASE_PATH}`")
    st.sidebar.write(f"Model: `{config.MODEL_PATH}`")
    if st.sidebar.button("Refresh data"):
        st.rerun()


if __name__ == "__main__":
    main()
