"""Score the frozen model on 2025/26, once.

Run:  python src/final_test.py
Out:  reports/final_test.csv (scores) and reports/final_predictions.csv

The result only means something if nothing was adjusted after seeing it, so this
refuses to run again once the report exists.

      python src/final_test.py --rehearse   (same code on 2024/25, saves nothing)
"""
import sys

import pandas as pd

from baseline import TEST_SEASON, TUNE_SEASON, base_rates, bookmaker
from config import CHOSEN_CONFIG
from experiments import REPORT
from features import add_features, feature_names
from train import load_matches
from validate import predict_logistic, rolling

FINAL_REPORT = REPORT.with_name("final_test.csv")
FINAL_PREDICTIONS = REPORT.with_name("final_predictions.csv")


def score_season(season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on every allowed season before this one, then score it.

    Features inside the season keep updating match by match, as they would in
    real use, but the model itself is fitted once, before the season starts.
    load_matches(season) drops anything later, so 2026/27 is never loaded.
    Returns the scores and the chosen model's predictions."""
    df = add_features(load_matches(season), CHOSEN_CONFIG)
    names = feature_names(CHOSEN_CONFIG)
    models = {
        "base rates": base_rates,
        "chosen model": lambda train, rows: predict_logistic(train, rows, names),
        "bookmaker": lambda train, rows: bookmaker(rows),
    }
    rows = df[df["season"] == season]
    # Every model must be scored on the same matches, so none may lack odds
    assert rows[["odds_h", "odds_d", "odds_a"]].notna().all().all(), "missing odds"

    results = {name: rolling(df, predict, [season]) for name, predict in models.items()}
    scores = pd.concat({name: r[0] for name, r in results.items()}, names=["model"])
    predictions = rows[["date", "home", "away", "result"]].join(results["chosen model"][1])
    return scores.reset_index().assign(matches=len(rows)), predictions


def main() -> None:
    if "--rehearse" in sys.argv:
        print(score_season(TUNE_SEASON)[0].round(4).to_string(index=False))
        return
    if FINAL_REPORT.exists():
        sys.exit(f"Already scored. See {FINAL_REPORT}")
    scores, predictions = score_season(TEST_SEASON)
    scores.round(5).to_csv(FINAL_REPORT, index=False)
    predictions.round(4).to_csv(FINAL_PREDICTIONS, index=False)
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
