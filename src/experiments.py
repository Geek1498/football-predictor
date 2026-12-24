"""Try one change at a time and log every result, kept or not.

Run:  python src/experiments.py
Out:  reports/experiments.csv

The rule: keep a change only if it lowers the average log loss over the rolling
folds. 2024/25 is never looked at here. `folds_improved` shows how many of the 8
seasons got better, so a tiny gain that depends on one odd season is visible.
"""
from pathlib import Path

import pandas as pd

from baseline import TRAIN_UNTIL
from boosting import predict_xgboost
from config import START_CONFIG
from features import add_features, feature_names
from train import load_matches
from validate import predict_logistic, rolling

REPORT = Path(__file__).resolve().parents[1] / "reports" / "experiments.csv"

# Tried in this order, each on top of whatever was kept before it
CHANGES = [
    ("k", [5, 10, 15, 25, 30, 40, 50]),
    ("home_advantage", [0, 20, 40, 80, 100, 120]),
    ("summer_reset", [0.1, 0.2, 0.3, 0.4, 0.5]),
    ("form_window", [5, 10, 20]),
    ("shots_window", [5, 10, 20]),
    ("rest", [True]),
]


def evaluate(matches: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Scores per fold for logistic regression with this config."""
    df = add_features(matches, config)
    names = feature_names(config)
    return rolling(df, lambda train, rows: predict_logistic(train, rows, names))[0]


def log_row(step: str, setting, scores: pd.DataFrame, best: pd.DataFrame, config: dict) -> dict:
    """One line of the report. `best` is what this experiment has to beat."""
    return {
        "step": step,
        "setting": setting,
        "log_loss": round(scores["log_loss"].mean(), 5),
        "change": round(scores["log_loss"].mean() - best["log_loss"].mean(), 5),
        "folds_improved": int((scores["log_loss"] < best["log_loss"]).sum()),
        "accuracy": round(scores["accuracy"].mean(), 4),
        "kept": False,
        "config": str(config),
    }


def search(matches: pd.DataFrame) -> tuple[dict, pd.DataFrame, list]:
    """Go through CHANGES in order. Returns the best config, its scores and the log."""
    config = dict(START_CONFIG)
    best = evaluate(matches, config)
    log = [log_row("start", "", best, best, config) | {"kept": True}]
    for step, options in CHANGES:
        trials = []
        for value in options:
            trial = config | {step: value}
            scores = evaluate(matches, trial)
            row = log_row(step, value, scores, best, trial)
            log.append(row)
            trials.append((scores["log_loss"].mean(), trial, scores, row))
        loss, trial, scores, row = min(trials, key=lambda t: t[0])
        if loss < best["log_loss"].mean():
            config, best = trial, scores
            row["kept"] = True
    return config, best, log


def try_xgboost(matches: pd.DataFrame, config: dict, best: pd.DataFrame) -> list:
    """Same features and folds as the best logistic model."""
    df, names = add_features(matches, config), feature_names(config)
    log = []
    for depth in (1, 2, 3):
        scores, _ = rolling(df, lambda train, rows: predict_xgboost(train, rows, names, depth))
        log.append(log_row("xgboost", f"depth {depth}", scores, best, config))
    winner = min(log, key=lambda row: row["log_loss"])
    winner["kept"] = winner["change"] < 0
    return log


def main() -> None:
    matches = load_matches(TRAIN_UNTIL)
    config, best, log = search(matches)
    log += try_xgboost(matches, config, best)
    report = pd.DataFrame(log)
    REPORT.parent.mkdir(exist_ok=True)
    report.to_csv(REPORT, index=False)
    print(report.drop(columns="config").to_string(index=False))
    print(f"\nBest config: {config}")


if __name__ == "__main__":
    main()
