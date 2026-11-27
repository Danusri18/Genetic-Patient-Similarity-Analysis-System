import os, io, base64, uuid, threading
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, session
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-secret-for-deployment")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
STORE = {}
STORE_LOCK = threading.Lock()
MAX_ROWS_DEFAULT = 1000

def get_dataset():
    sid = session.get("sid")
    return STORE.get(sid) if sid else None

def make_preprocessor(frame):
    numeric = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in frame.columns if c not in numeric]
    transformers = []
    if numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", num_pipe, numeric))
    if categorical:
        # sparse_output was introduced in newer sklearn; use compatibility fallback.
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder)
        ])
        transformers.append(("categorical", cat_pipe, categorical))
    if not transformers:
        raise ValueError("No usable features were selected.")
    return ColumnTransformer(transformers, remainder="drop")

def prepare_matrix(df, features, max_rows):
    if not isinstance(features, list) or not features:
        raise ValueError("Select at least one feature.")
    if len(features) != len(set(features)):
        raise ValueError("Duplicate features are not allowed.")
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError("Unknown columns: " + ", ".join(map(str, missing)))
    raw = df.loc[:, features].copy()
    # Convert text columns that are overwhelmingly numeric.
    for col in raw.columns:
        if raw[col].dtype == "object":
            converted = pd.to_numeric(raw[col], errors="coerce")
            if converted.notna().mean() >= 0.85:
                raw[col] = converted
    # Drop all-empty columns before imputation.
    raw = raw.dropna(axis=1, how="all")
    if raw.shape[1] == 0:
        raise ValueError("All selected columns are empty.")
    preprocessor = make_preprocessor(raw)
    X = preprocessor.fit_transform(raw)
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("Preprocessing generated invalid values; review selected columns.")
    original_count = len(raw)
    if len(X) > max_rows:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(X), size=max_rows, replace=False))
        X = X[idx]
        raw = raw.iloc[idx].reset_index(drop=True)
    else:
        raw = raw.reset_index(drop=True)
    if len(X) < 3:
        raise ValueError("At least 3 records are required for clustering.")
    return raw, X, original_count, preprocessor

def validate_k(k, n):
    k = int(k)
    if not 2 <= k < n:
        raise ValueError(f"Number of clusters must be from 2 to {n-1}.")
    return k

def calculate_metrics(X, labels):
    n_labels = len(np.unique(labels))
    if n_labels < 2 or n_labels >= len(X):
        return {"silhouette": None, "calinski_harabasz": None, "davies_bouldin": None}
    # Use a deterministic subset for silhouette on larger datasets.
    sample_size = min(1000, len(X))
    return {
        "silhouette": round(float(silhouette_score(
            X, labels, sample_size=sample_size, random_state=42
        )), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4)
    }

def fit_labels(X, k, algorithm):
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
    elif algorithm == "ward":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward", metric="euclidean")
    else:
        raise ValueError("algorithm must be 'ward' or 'kmeans'.")
    return model.fit_predict(X)

def json_records(frame):
    # Convert NaN and numpy scalar values to JSON-safe Python values.
    return frame.replace({np.nan: None}).to_dict(orient="records")

@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File is too large. Maximum upload size is 50 MB."}), 413

@app.route("/")
def home():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return render_template("index.html")

@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "message": "Genetic Patient Similarity API is running."})

@app.post("/api/upload")
def upload():
    if "file" not in request.files:
        return jsonify({"error": "Upload a CSV using the form field named 'file'."}), 400
    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a .csv file."}), 400
    try:
        df = pd.read_csv(file)
        if df.empty:
            return jsonify({"error": "The uploaded CSV contains no rows."}), 400
        if len(df.columns) < 1:
            return jsonify({"error": "The CSV contains no columns."}), 400
        # Remove entirely empty columns.
        df = df.dropna(axis=1, how="all")
        sid = session.get("sid")
        if not sid:
            sid = str(uuid.uuid4())
            session["sid"] = sid
        with STORE_LOCK:
            STORE[sid] = {"df": df, "filename": file.filename}
        return jsonify({
            "message": "Dataset uploaded successfully.",
            "filename": file.filename,
            "rows": int(len(df)),
            "columns": [{"name": str(c), "dtype": str(df[c].dtype),
                         "missing": int(df[c].isna().sum()),
                         "unique": int(df[c].nunique(dropna=True))}
                        for c in df.columns],
            "preview": json_records(df.head(8))
        })
    except Exception as exc:
        return jsonify({"error": f"Could not read CSV: {str(exc)}"}), 400

@app.post("/api/preprocess")
def preprocess_api():
    try:
        dataset = get_dataset()
        if dataset is None:
            return jsonify({"error": "Upload a dataset first."}), 400
        body = request.get_json(silent=True) or {}
        features = body.get("features", [])
        max_rows = int(body.get("max_rows", MAX_ROWS_DEFAULT))
        max_rows = max(100, min(max_rows, 2000))
        raw, X, original_count, _ = prepare_matrix(dataset["df"], features, max_rows)
        return jsonify({
            "message": "Preprocessing completed.",
            "original_rows": original_count,
            "rows_used": int(len(X)),
            "encoded_feature_count": int(X.shape[1]),
            "selected_features": features,
            "numeric_scaling": "StandardScaler",
            "categorical_encoding": "OneHotEncoder",
            "missing_numeric": "median imputation",
            "missing_categorical": "most-frequent imputation"
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.post("/api/dendrogram")
def dendrogram_api():
    try:
        dataset = get_dataset()
        if dataset is None:
            return jsonify({"error": "Upload a dataset first."}), 400
        body = request.get_json(silent=True) or {}
        max_rows = max(100, min(int(body.get("max_rows", MAX_ROWS_DEFAULT)), 2000))
        _, X, original_count, _ = prepare_matrix(dataset["df"], body.get("features", []), max_rows)
        Z = linkage(X, method="ward", metric="euclidean")
        fig, ax = plt.subplots(figsize=(12, 5))
        dendrogram(Z, truncate_mode="lastp" if len(X) > 100 else None,
                   p=40, leaf_rotation=90, leaf_font_size=7,
                   show_contracted=True, ax=ax)
        ax.set_title("Ward Hierarchical Clustering Dendrogram")
        ax.set_xlabel("Patient samples / merged clusters")
        ax.set_ylabel("Ward linkage distance")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        return jsonify({"image": base64.b64encode(buf.getvalue()).decode("utf-8"),
                        "rows_used": int(len(X)), "original_rows": original_count})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.post("/api/cluster")
def cluster_api():
    try:
        dataset = get_dataset()
        if dataset is None:
            return jsonify({"error": "Upload a dataset first."}), 400
        body = request.get_json(silent=True) or {}
        features = body.get("features", [])
        algorithm = body.get("algorithm", "ward")
        max_rows = max(100, min(int(body.get("max_rows", MAX_ROWS_DEFAULT)), 2000))
        raw, X, original_count, _ = prepare_matrix(dataset["df"], features, max_rows)
        k = validate_k(body.get("n_clusters", 3), len(X))
        labels = fit_labels(X, k, algorithm)
        result = raw.copy()
        result["Group"] = labels + 1
        counts = result["Group"].value_counts().sort_index()
        numeric_cols = result.select_dtypes(include=np.number).columns.tolist()
        profiles = (result.groupby("Group")[numeric_cols].mean(numeric_only=True)
                    .round(4).reset_index()) if numeric_cols else pd.DataFrame()
        return jsonify({
            "algorithm": algorithm,
            "n_clusters": k,
            "original_rows": original_count,
            "rows_used": int(len(result)),
            "metrics": calculate_metrics(X, labels),
            "group_sizes": [{"group": int(idx), "patient_count": int(val),
                             "percentage": round(float(val / len(result) * 100), 2)}
                            for idx, val in counts.items()],
            "profiles": json_records(profiles) if not profiles.empty else [],
            "patients": json_records(result)
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.post("/api/explore")
def explore_api():
    """Compare clustering metrics for k=2..max_k using Ward and K-Means."""
    try:
        dataset = get_dataset()
        if dataset is None:
            return jsonify({"error": "Upload a dataset first."}), 400
        body = request.get_json(silent=True) or {}
        max_rows = max(100, min(int(body.get("max_rows", MAX_ROWS_DEFAULT)), 2000))
        _, X, original_count, _ = prepare_matrix(dataset["df"], body.get("features", []), max_rows)
        max_k = max(2, min(int(body.get("max_k", 8)), 10, len(X)-1))
        rows = []
        for k in range(2, max_k + 1):
            for algo in ("ward", "kmeans"):
                labels = fit_labels(X, k, algo)
                rows.append({"k": k, "algorithm": algo, **calculate_metrics(X, labels)})
        return jsonify({"rows_used": int(len(X)), "original_rows": original_count, "results": rows})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.post("/api/compare")
def compare_api():
    try:
        dataset = get_dataset()
        if dataset is None:
            return jsonify({"error": "Upload a dataset first."}), 400
        body = request.get_json(silent=True) or {}
        max_rows = max(100, min(int(body.get("max_rows", MAX_ROWS_DEFAULT)), 2000))
        raw, X, original_count, _ = prepare_matrix(dataset["df"], body.get("features", []), max_rows)
        k = validate_k(body.get("n_clusters", 3), len(X))
        comparison = {}
        for algo in ("ward", "kmeans"):
            labels = fit_labels(X, k, algo)
            comparison[algo] = {
                "metrics": calculate_metrics(X, labels),
                "group_sizes": pd.Series(labels + 1).value_counts().sort_index().to_dict()
            }
        return jsonify({"n_clusters": k, "rows_used": len(X), "comparison": comparison})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)),
            debug=False, threaded=True, use_reloader=False)
