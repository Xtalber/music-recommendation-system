"""Main execution pipeline."""
import json
from pathlib import Path
from src.data_loader import load_data
from src.eda import run_eda
from src.preprocessing import prepare_data
from src.train import train_and_evaluate


def main():
    root = Path(__file__).resolve().parent.parent
    df, extra = load_data(root / "data" / "raw")
    eda_summary = run_eda(df, extra, root / "reports" / "figures")
    X_train, X_test, y_train, y_test, scaler, X_scaled, work_df = prepare_data(df, extra)
    eval_summary = train_and_evaluate(
        X_train, X_test, y_train, y_test, scaler, X_scaled, work_df, root / "models", root / "reports" / "figures"
    )
    payload = {"eda": eda_summary, "evaluation": eval_summary}
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
