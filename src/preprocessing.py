"""Preprocessing for Spotify audio-feature recommendation and genre classification."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

AUDIO_FEATURES = [
    "danceability", "energy", "key", "loudness", "mode",
    "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo", "duration_ms"
]


def prepare_data(df: pd.DataFrame, _unused: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    work = df.dropna(subset=AUDIO_FEATURES + ["playlist_genre"]).reset_index(drop=True)
    X = work[AUDIO_FEATURES].values
    y = pd.Categorical(work["playlist_genre"]).codes
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, scaler, X_scaled, work
