"""Exploratory Data Analysis for Spotify Music Recommendation System."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def run_eda(df: pd.DataFrame, _unused: pd.DataFrame, figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    df["playlist_genre"].value_counts().plot(kind="bar", ax=ax, color="#2563eb")
    ax.set_title("Spotify Track Genre Distribution")
    ax.set_ylabel("Track Count")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_genre_distribution.png", dpi=150)
    plt.close(fig)

    audio_cols = ["danceability", "energy", "valence", "tempo", "acousticness", "loudness"]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(df[audio_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Audio Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_audio_correlation.png", dpi=150)
    plt.close(fig)

    return {"n_tracks": int(len(df)), "n_genres": int(df["playlist_genre"].nunique())}
