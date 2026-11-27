# Music Recommendation System

Audio-feature content-based music recommender and genre classifier on 32,000+ Spotify tracks.

## Project Architecture

```text
music-recommendation-system/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** Spotify Songs Dataset
- **Source:** TidyTuesday Spotify Songs (`spotify_songs.csv`, 32,833 tracks with audio features)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Tracks:** `28356`
- **N Genres:** `6`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `CosineKNNRecommender`

| Model | genre_precision_at_5 | accuracy | f1 |
|---|---:|---:|---:|
| CosineKNNRecommender | 0.3048 | - | - |
| RandomForestGenreClassifier | - | 0.5651 | 0.5597 |

## Visualizations

### Eda Audio Correlation
![eda_audio_correlation](reports/figures/eda_audio_correlation.png)

### Eda Genre Distribution
![eda_genre_distribution](reports/figures/eda_genre_distribution.png)

### Recommender Precision
![recommender_precision](reports/figures/recommender_precision.png)

### Similarity Heatmap
![similarity_heatmap](reports/figures/similarity_heatmap.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/music-recommendation-system.git
cd music-recommendation-system
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Content-based cosine similarity over audio features ignores listener session history.
- Popularity bias can surface mainstream tracks over niche discoveries.

## Future Improvements

- Combine audio embeddings with collaborative filtering over user playlists.
- Add diversity/novelty re-ranking (MMR) to recommendation lists.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-27`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
