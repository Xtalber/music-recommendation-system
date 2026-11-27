"""Data loader for Music Recommendation System (TidyTuesday Spotify Songs)."""
from pathlib import Path
import pandas as pd
import requests

URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv"


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = Path(data_dir) if data_dir else Path("data/raw")
    base.mkdir(parents=True, exist_ok=True)
    csv_path = base / "spotify_songs.csv"
    if not csv_path.exists():
        resp = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        resp.raise_for_status()
        csv_path.write_bytes(resp.content)
    df = pd.read_csv(csv_path).drop_duplicates(subset=["track_id"]).reset_index(drop=True)
    return df, pd.DataFrame()
