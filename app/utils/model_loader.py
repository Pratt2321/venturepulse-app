import json
import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# Locate processed data, cluster coordinates, metrics JSON, and model bundle dynamically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATHS = [
    "data/processed/unicorns_with_predictions.csv",
    os.path.join(BASE_DIR, "data", "processed", "unicorns_with_predictions.csv"),
]
CLUSTER_PATHS = [
    "data/processed/unicorn_clusters.csv",
    os.path.join(BASE_DIR, "data", "processed", "unicorn_clusters.csv"),
]
MODEL_PATHS = [
    "models/valuation_pipeline.pkl",
    os.path.join(BASE_DIR, "models", "valuation_pipeline.pkl"),
]
METRICS_PATHS = [
    "models/model_metrics.json",
    os.path.join(BASE_DIR, "models", "model_metrics.json"),
]


def get_valid_path(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0]


def _retrain_bundle():
    """Train the valuation model bundle in the active runtime environment."""
    import sys

    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)
    from models.train_model import train_and_evaluate

    return train_and_evaluate()


@st.cache_data
def load_data():
    path = get_valid_path(DATA_PATHS)
    if not os.path.exists(path):
        import sys

        if BASE_DIR not in sys.path:
            sys.path.insert(0, BASE_DIR)
        from data.download_and_clean import clean_data

        clean_data()
        _retrain_bundle()
        path = get_valid_path(DATA_PATHS)
    df = pd.read_csv(path)
    df["map_bubble_size"] = np.log1p(df["valuation_b"]) * 5.0 + 3.0
    return df


@st.cache_data
def load_cluster_data():
    path = get_valid_path(CLUSTER_PATHS)
    if not os.path.exists(path):
        _retrain_bundle()
        path = get_valid_path(CLUSTER_PATHS)
    return pd.read_csv(path)


@st.cache_resource
def load_model_bundle():
    path = get_valid_path(MODEL_PATHS)
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                bundle = pickle.load(f)
            if (
                isinstance(bundle, dict)
                and "pipeline" in bundle
                and "std_log_error" in bundle
                and "is_ai" in bundle.get("feature_cols", [])
            ):
                return bundle
        except Exception as e:
            print(f"Warning: failed to load {path} ({e}); retraining in current environment.")
    return _retrain_bundle()


@st.cache_data
def load_model_metrics():
    path = get_valid_path(METRICS_PATHS)
    if not os.path.exists(path):
        _retrain_bundle()
        path = get_valid_path(METRICS_PATHS)
    with open(path, "r") as f:
        return json.load(f)


def predict_valuation(
    tenure_years,
    investors_count,
    industry,
    hub_category,
    has_sequoia=0,
    has_a16z=0,
    has_google=0,
    has_khosla=0,
    has_thrive=0,
    has_softbank=0,
    has_accel=0,
    has_tiger=0,
):
    bundle = load_model_bundle()
    pipe = bundle["pipeline"]

    has_tier1 = int(
        has_sequoia
        or has_a16z
        or has_google
        or has_khosla
        or has_thrive
        or has_softbank
        or has_accel
        or has_tiger
    )

    row = {
        "tenure_years": float(tenure_years),
        "investors_count": float(investors_count),
        "is_ai": 0,
        "has_tier1_investor": has_tier1,
        "has_sequoia": int(has_sequoia),
        "has_a16z": int(has_a16z),
        "has_khosla": int(has_khosla),
        "has_thrive": int(has_thrive),
        "has_google": int(has_google),
        "has_softbank": int(has_softbank),
        "has_accel": int(has_accel),
        "has_tiger": int(has_tiger),
        "clean_industry": industry,
        "hub_category": hub_category,
    }
    input_df = pd.DataFrame([row])

    pred_log = pipe.predict(input_df)[0]
    pred_valuation_m = float(np.expm1(pred_log))

    std_log_error = float(bundle["std_log_error"])
    lower_log = pred_log - (1.28 * std_log_error)
    upper_log = pred_log + (1.28 * std_log_error)

    lower_m = float(np.expm1(lower_log))
    upper_m = float(np.expm1(upper_log))

    return {
        "pred_valuation_m": pred_valuation_m,
        "pred_valuation_b": pred_valuation_m / 1000.0,
        "ci_lower_m": lower_m,
        "ci_upper_m": upper_m,
        "ci_lower_b": lower_m / 1000.0,
        "ci_upper_b": upper_m / 1000.0,
        "std_log_error": std_log_error,
    }


def find_closest_comps(df, industry, hub_category, n=3):
    subset = df[df["clean_industry"] == industry].copy()
    subset["hub_match"] = (subset["hub_category"] == hub_category).astype(int)
    comps = subset.sort_values(by=["hub_match", "valuation_b"], ascending=[False, False]).head(n)
    return comps
