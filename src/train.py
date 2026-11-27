"""Content-based Cosine Similarity Recommender & Genre Classifier on Spotify."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors


def train_and_evaluate(X_train, X_test, y_train, y_test, scaler, X_scaled, work_df, models_dir: Path, figures_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. NearestNeighbors content recommender: evaluate Genre@5 Hit Rate
    nn = NearestNeighbors(n_neighbors=6, metric="cosine").fit(X_scaled)
    sample_idx = np.arange(0, min(500, len(X_scaled)))
    _, nbrs = nn.kneighbors(X_scaled[sample_idx])
    genres = work_df["playlist_genre"].values
    genre_hits = [
        np.mean([genres[j] == genres[i] for j in nbrs[k][1:]])
        for k, i in enumerate(sample_idx)
    ]
    mean_genre_precision_at_5 = float(np.mean(genre_hits))

    # 2. Genre classifier benchmark
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="weighted"))

    results = {
        "CosineKNNRecommender": {"genre_precision_at_5": round(mean_genre_precision_at_5, 4)},
        "RandomForestGenreClassifier": {"accuracy": round(acc, 4), "f1": round(f1, 4)},
    }
    joblib.dump({"scaler": scaler, "nn": nn, "clf": clf}, models_dir / "best_model.joblib")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(genre_hits, bins=6, color="#2563eb", edgecolor="white")
    ax.set_title("Content-Based Recommender Genre Precision@5")
    ax.set_xlabel("Fraction of Top-5 Neighbors Matching Seed Genre")
    fig.tight_layout()
    fig.savefig(figures_dir / "recommender_precision.png", dpi=150)
    plt.close(fig)

    sim_sample = cosine_similarity(X_scaled[:20])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(sim_sample, cmap="viridis")
    ax.set_title("Track Audio Cosine Similarity (Sample 20x20)")
    fig.tight_layout()
    fig.savefig(figures_dir / "similarity_heatmap.png", dpi=150)
    plt.close(fig)

    return {"best_model": "CosineKNNRecommender", "models": results}
