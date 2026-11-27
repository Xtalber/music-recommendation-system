"""Automated tests for Music Recommendation System."""
import json
from pathlib import Path
from src.data_loader import load_data
from src.preprocessing import prepare_data


def test_data_and_preprocessing():
    root = Path(__file__).resolve().parent.parent
    df, extra = load_data(root / "data" / "raw")
    assert len(df) > 1000
    X_train, X_test, y_train, y_test, _, _, _ = prepare_data(df, extra)
    assert len(X_train) > len(X_test) > 0


def test_metrics_report_exists():
    root = Path(__file__).resolve().parent.parent
    metrics_path = root / "reports" / "metrics.json"
    assert metrics_path.exists()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "best_model" in data["evaluation"]
