import json
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_unicorns.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "valuation_pipeline.pkl")
METRICS_JSON_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")
RESULTS_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "unicorns_with_predictions.csv")
CLUSTERS_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "unicorn_clusters.csv")

RIDGE_ALPHAS = np.logspace(-2, 4, 25)


def build_startup_text_tokens(df: pd.DataFrame) -> pd.Series:
    """Build TF-IDF input text from descriptions if present, else Industry + Select Investors tokens."""
    desc_cols = [c for c in df.columns if any(k in c.lower() for k in ["desc", "summary", "about", "bio", "text"])]
    if desc_cols:
        return df[desc_cols[0]].fillna("").astype(str)

    def _row_tokens(row):
        ind_tok = "ind_" + str(row["clean_industry"]).strip().replace(" ", "_").replace("&", "and")
        inv_toks = [
            "inv_" + s.strip().replace(" ", "_").replace(".", "")
            for s in str(row["select_investors"]).split(",")
            if s.strip()
        ]
        return " ".join([ind_tok] + inv_toks)

    return df.apply(_row_tokens, axis=1)


class TextClusterFeatureAdder(BaseEstimator, TransformerMixin):
    """Leakage-free TF-IDF -> PCA(2D) -> K-Means feature transformer for CV evaluation."""

    def __init__(self, n_clusters=5, max_features=300, min_df=2, random_state=42):
        self.n_clusters = n_clusters
        self.max_features = max_features
        self.min_df = min_df
        self.random_state = random_state

    def fit(self, X, y=None):
        texts = build_startup_text_tokens(X)
        self.vec_ = TfidfVectorizer(min_df=self.min_df, max_features=self.max_features)
        tf = self.vec_.fit_transform(texts).toarray()
        self.pca_ = PCA(n_components=2, random_state=self.random_state)
        z = self.pca_.fit_transform(tf)
        self.km_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=20)
        labels = self.km_.fit_predict(z)
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.ohe_.fit(labels.reshape(-1, 1))
        return self

    def transform(self, X):
        texts = build_startup_text_tokens(X)
        tf = self.vec_.transform(texts).toarray()
        z = self.pca_.transform(tf)
        labels = self.km_.predict(z)
        ohe_lbl = self.ohe_.transform(labels.reshape(-1, 1))
        return np.hstack([z, ohe_lbl])


def _make_preprocessor(numeric_features, binary_features, categorical_features):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("bin", "passthrough", binary_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )


def run_clustering_extension(df: pd.DataFrame, numeric_features, binary_features, categorical_features, y_log, cv):
    """Run TF-IDF -> PCA -> K-Means (K=3..8) and evaluate CV R2 impact."""
    desc_cols = [c for c in df.columns if any(k in c.lower() for k in ["desc", "summary", "about", "bio", "text"])]
    tfidf_source = desc_cols[0] if desc_cols else "clean_industry + select_investors tokens"

    texts = build_startup_text_tokens(df)
    vectorizer = TfidfVectorizer(min_df=2, max_features=300)
    X_tfidf = vectorizer.fit_transform(texts).toarray()

    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_tfidf)

    silhouette_scores = {}
    for k in range(3, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        lbls = km.fit_predict(pca_coords)
        silhouette_scores[k] = float(silhouette_score(pca_coords, lbls))

    optimal_k = max(silhouette_scores, key=silhouette_scores.get)
    best_silhouette = silhouette_scores[optimal_k]

    best_km = KMeans(n_clusters=optimal_k, random_state=42, n_init=20)
    cluster_ids = best_km.fit_predict(pca_coords)

    df = df.copy()
    df["pca_1"] = np.round(pca_coords[:, 0], 6)
    df["pca_2"] = np.round(pca_coords[:, 1], 6)
    df["cluster_id"] = cluster_ids

    # Build readable cluster archetype summaries
    cluster_summary = []
    archetype_map = {}
    for cid, grp in df.groupby("cluster_id"):
        top_ind = grp["clean_industry"].mode().iloc[0]
        invs_exploded = grp["select_investors"].str.split(",").explode().str.strip()
        invs_exploded = invs_exploded[invs_exploded != "Undisclosed"]
        top_inv = invs_exploded.mode().iloc[0] if len(invs_exploded) > 0 else "Undisclosed"
        label = f"C{cid}: {top_ind} ({top_inv})"
        archetype_map[cid] = label
        cluster_summary.append({
            "cluster_id": int(cid),
            "archetype_label": label,
            "count": int(len(grp)),
            "median_valuation_b": round(float(grp["valuation_b"].median()), 2),
            "mean_valuation_b": round(float(grp["valuation_b"].mean()), 2),
            "dominant_industry": str(top_ind),
            "top_investor": str(top_inv),
        })

    df["cluster_archetype"] = df["cluster_id"].map(archetype_map)

    # Test leakage-free CV R2 with vs without cluster features
    text_cols = ["clean_industry", "select_investors"]
    X_full = df[numeric_features + binary_features + categorical_features + ["select_investors"]].copy()
    X_base = df[numeric_features + binary_features + categorical_features].copy()

    pre_base = _make_preprocessor(numeric_features, binary_features, categorical_features)
    pre_plus = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("bin", "passthrough", binary_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ("cluster", TextClusterFeatureAdder(n_clusters=optimal_k), text_cols),
        ]
    )

    cv_impact = []
    for name, reg in [
        ("Ridge Regression (Tuned)", RidgeCV(alphas=RIDGE_ALPHAS)),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1)),
        ("HistGradientBoosting Regressor", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=20, random_state=42)),
    ]:
        oof_base = cross_val_predict(Pipeline([("preprocessor", pre_base), ("regressor", reg)]), X_base, y_log, cv=cv)
        oof_plus = cross_val_predict(Pipeline([("preprocessor", pre_plus), ("regressor", reg)]), X_full, y_log, cv=cv)
        r2_base = float(r2_score(y_log, oof_base))
        r2_plus = float(r2_score(y_log, oof_plus))
        cv_impact.append({
            "model": name,
            "cv_r2_without_clusters": round(r2_base, 4),
            "cv_r2_with_clusters": round(r2_plus, 4),
            "delta_cv_r2": round(r2_plus - r2_base, 4),
        })

    clustering_results = {
        "tfidf_source": tfidf_source,
        "tfidf_vocab_size": int(X_tfidf.shape[1]),
        "pca_n_components": 2,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_total_explained_variance": round(float(pca.explained_variance_ratio_.sum()), 4),
        "silhouette_scores": {str(k): round(v, 4) for k, v in silhouette_scores.items()},
        "optimal_k": int(optimal_k),
        "best_silhouette": round(float(best_silhouette), 4),
        "cluster_summary": cluster_summary,
        "cv_impact": cv_impact,
    }
    return df, clustering_results


def train_and_evaluate():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"Loading cleaned dataset ({len(df):,} unicorns)...")

    df["log_valuation"] = np.log1p(df["valuation_m"])

    numeric_features = ["tenure_years", "investors_count"]
    binary_features = [
        "is_ai", "has_tier1_investor", "has_sequoia", "has_a16z",
        "has_khosla", "has_thrive", "has_google", "has_softbank", "has_accel", "has_tiger"
    ]
    categorical_features = ["clean_industry", "hub_category"]
    feature_cols = numeric_features + binary_features + categorical_features

    X = df[feature_cols].copy()
    y_raw_m = df["valuation_m"].values
    y_log = df["log_valuation"].values

    preprocessor = _make_preprocessor(numeric_features, binary_features, categorical_features)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # (a) Baseline OLS on Raw Valuation vs. Log Valuation (5-Fold OOF CV)
    ols_raw_pipe = Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])
    oof_ols_raw_m = cross_val_predict(ols_raw_pipe, X, y_raw_m, cv=cv)
    ols_raw_r2_dollar = float(r2_score(y_raw_m, oof_ols_raw_m))
    ols_raw_rmse_m = float(root_mean_squared_error(y_raw_m, oof_ols_raw_m))
    ols_raw_neg_preds = int((oof_ols_raw_m < 0).sum())

    # Candidate models evaluated on log(1 + valuation_m) with true 5-Fold OOF predictions
    models = {
        "Baseline OLS (Log Target)": LinearRegression(),
        "Ridge Regression (Tuned)": RidgeCV(alphas=RIDGE_ALPHAS),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting Regressor": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=20, random_state=42
        ),
    }

    print("\n--- OLS Raw Valuation vs. Log Valuation (5-Fold Out-of-Fold CV) ---")
    print(f"OLS (Raw $M Target) | Dollar R²: {ols_raw_r2_dollar:.4f} | Dollar RMSE: ${ols_raw_rmse_m:,.2f}M | Negative Predictions: {ols_raw_neg_preds}/{len(df)}")

    comparison_rows = []
    oof_predictions_by_model = {}
    best_model_name = None
    best_cv_r2 = -float("inf")
    best_pipeline = None

    print("\n--- 4-Model 5-Fold Out-of-Fold CV Benchmark (Target = log(1 + Valuation_$M)) ---")
    for name, reg in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("regressor", reg)])
        oof_log = cross_val_predict(pipe, X, y_log, cv=cv)
        oof_m = np.expm1(oof_log)

        cv_r2_log = float(r2_score(y_log, oof_log))
        cv_rmse_log = float(root_mean_squared_error(y_log, oof_log))
        cv_rmse_m = float(root_mean_squared_error(y_raw_m, oof_m))
        cv_r2_dollar = float(r2_score(y_raw_m, oof_m))
        std_log_error = float(np.std(y_log - oof_log, ddof=1))

        oof_predictions_by_model[name] = {
            "oof_log": oof_log,
            "oof_m": oof_m,
            "cv_r2_log": cv_r2_log,
            "cv_rmse_log": cv_rmse_log,
            "cv_rmse_m": cv_rmse_m,
            "cv_r2_dollar": cv_r2_dollar,
            "std_log_error": std_log_error,
        }

        comparison_rows.append({
            "model": name,
            "cv_r2_log": round(cv_r2_log, 4),
            "cv_rmse_log": round(cv_rmse_log, 4),
            "std_log_error": round(std_log_error, 4),
            "cv_rmse_m": round(cv_rmse_m, 2),
            "cv_r2_dollar": round(cv_r2_dollar, 4),
        })

        print(
            f"{name:32s} | CV R² (log): {cv_r2_log:.4f} | RMSE (log): {cv_rmse_log:.4f} | "
            f"OOF std_log_error: {std_log_error:.4f} | RMSE ($M): ${cv_rmse_m:,.2f}M"
        )

        if cv_r2_log > best_cv_r2:
            best_cv_r2 = cv_r2_log
            best_model_name = name
            best_pipeline = pipe

    best_stats = oof_predictions_by_model[best_model_name]
    best_std_log_error = best_stats["std_log_error"]
    print(f"\nSelected Best Model: {best_model_name} (OOF CV R²: {best_cv_r2:.4f}, std_log_error: {best_std_log_error:.4f})")

    # Fit best pipeline on full dataset for production inference
    best_pipeline.fit(X, y_log)

    # Also compute an 80/20 held-out reference check for backward-compatible bundle fields
    X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.20, random_state=42)
    ref_pipe = Pipeline([("preprocessor", preprocessor), ("regressor", models[best_model_name])])
    ref_pipe.fit(X_train, y_train)
    y_test_pred_log = ref_pipe.predict(X_test)
    test_r2 = float(r2_score(y_test, y_test_pred_log))
    test_mae_m = float(mean_absolute_error(np.expm1(y_test), np.expm1(y_test_pred_log)))

    # Use true out-of-fold predictions from best model for residual diagnostics
    oof_best_m = best_stats["oof_m"]
    df["predicted_valuation_m"] = np.round(oof_best_m, 1)
    df["predicted_valuation_b"] = np.round(df["predicted_valuation_m"] / 1000.0, 2)
    df["residual_m"] = np.round(df["valuation_m"] - df["predicted_valuation_m"], 1)
    df["residual_pct"] = np.round((df["residual_m"] / df["predicted_valuation_m"]) * 100.0, 1)

    def categorize_efficiency(residual_pct):
        if residual_pct >= 50.0:
            return "Decacorn Alpha (Exceeds Market Trajectory)"
        elif residual_pct <= -25.0:
            return "Valuation Discounted / Stagnant"
        return "Fair Market Valuation"

    df["efficiency_tier"] = df["residual_pct"].apply(categorize_efficiency)

    # Tuned Ridge pipeline for interpretable feature elasticities
    ridge_pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", RidgeCV(alphas=RIDGE_ALPHAS))])
    ridge_pipeline.fit(X, y_log)
    best_ridge_alpha = float(ridge_pipeline.named_steps["regressor"].alpha_)

    cat_encoder = ridge_pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(categorical_features))
    all_feature_names = numeric_features + binary_features + cat_names
    ridge_coefs = ridge_pipeline.named_steps["regressor"].coef_

    coef_df = pd.DataFrame({
        "feature": all_feature_names,
        "coefficient": ridge_coefs,
        "impact_pct": np.round((np.exp(ridge_coefs) - 1.0) * 100.0, 2),
    }).sort_values(by="coefficient", ascending=False)

    print(f"\nTuned Ridge Alpha: {best_ridge_alpha:.4f}")
    print("Top 10 Valuation Drivers (Ridge Elasticity):")
    print(coef_df.head(10).to_string(index=False))

    # Step 3: TF-IDF -> PCA -> K-Means Clustering Extension
    df, clustering_results = run_clustering_extension(
        df, numeric_features, binary_features, categorical_features, y_log, cv
    )
    print("\n--- TF-IDF + PCA + K-Means Clustering Extension ---")
    print(f"TF-IDF Source: {clustering_results['tfidf_source']} (vocab={clustering_results['tfidf_vocab_size']})")
    print(f"Silhouette Scores (K=3..8): {clustering_results['silhouette_scores']}")
    print(f"Optimal K: {clustering_results['optimal_k']} (Silhouette={clustering_results['best_silhouette']:.4f})")
    print("Cluster CV Impact:")
    print(pd.DataFrame(clustering_results["cv_impact"]).to_string(index=False))

    try:
        os.makedirs(os.path.dirname(RESULTS_DATA_PATH), exist_ok=True)
        df.to_csv(RESULTS_DATA_PATH, index=False)
        cluster_cols = ["Company", "clean_industry", "valuation_b", "select_investors", "pca_1", "pca_2", "cluster_id", "cluster_archetype"]
        df[cluster_cols].to_csv(CLUSTERS_DATA_PATH, index=False)
        print(f"\nAugmented dataset saved to {RESULTS_DATA_PATH}")
        print(f"Cluster coordinates & labels saved to {CLUSTERS_DATA_PATH}")
    except OSError as e:
        print(f"\nWarning: could not write processed CSVs: {e}")

    ols_comparison = {
        "raw_ols": {
            "dollar_r2": round(ols_raw_r2_dollar, 4),
            "dollar_rmse_m": round(ols_raw_rmse_m, 2),
            "negative_predictions": ols_raw_neg_preds,
        },
        "log_ols": {
            "log_r2": round(oof_predictions_by_model["Baseline OLS (Log Target)"]["cv_r2_log"], 4),
            "log_rmse": round(oof_predictions_by_model["Baseline OLS (Log Target)"]["cv_rmse_log"], 4),
            "dollar_r2": round(oof_predictions_by_model["Baseline OLS (Log Target)"]["cv_r2_dollar"], 4),
            "dollar_rmse_m": round(oof_predictions_by_model["Baseline OLS (Log Target)"]["cv_rmse_m"], 2),
            "negative_predictions": 0,
        },
    }

    bay_area_count = int((df["hub_category"] == "SF Bay Area").sum())
    metrics_payload = {
        "dataset_summary": {
            "total_unicorns": int(len(df)),
            "bay_area_count": bay_area_count,
            "bay_area_pct": round(bay_area_count / len(df) * 100.0, 2),
            "is_ai_positive_count": int(df["is_ai"].sum()),
        },
        "ols_raw_vs_log": ols_comparison,
        "cv_comparison": comparison_rows,
        "best_model": {
            "model_name": best_model_name,
            "cv_r2_log": round(best_cv_r2, 4),
            "cv_rmse_log": round(best_stats["cv_rmse_log"], 4),
            "cv_rmse_m": round(best_stats["cv_rmse_m"], 2),
            "std_log_error": round(best_std_log_error, 4),
            "best_ridge_alpha": round(best_ridge_alpha, 4),
        },
        "clustering": clustering_results,
    }

    bundle = {
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "cv_r2": best_cv_r2,
        "cv_rmse_log": best_stats["cv_rmse_log"],
        "cv_rmse_m": best_stats["cv_rmse_m"],
        "std_log_error": best_std_log_error,
        "test_r2": test_r2,
        "test_mae_m": test_mae_m,
        "best_ridge_alpha": best_ridge_alpha,
        "coefficients": coef_df,
        "model_comparison": pd.DataFrame(comparison_rows),
        "ols_comparison": ols_comparison,
        "clustering": clustering_results,
        "feature_cols": feature_cols,
        "numeric_features": numeric_features,
        "binary_features": binary_features,
        "categorical_features": categorical_features,
    }

    try:
        os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
        with open(MODEL_SAVE_PATH, "wb") as f:
            pickle.dump(bundle, f)
        with open(METRICS_JSON_PATH, "w") as f:
            json.dump(metrics_payload, f, indent=2)
        print(f"Model bundle saved to {MODEL_SAVE_PATH}")
        print(f"Model metrics JSON saved to {METRICS_JSON_PATH}")
    except OSError as e:
        print(f"Warning: could not write model artifacts: {e}")

    return bundle


if __name__ == "__main__":
    train_and_evaluate()
