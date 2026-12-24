"""Scores that any model has to beat.

Run:  python src/baseline.py          (tuning season, 2024/25)
      python src/baseline.py --test   (2025/26: save this for the very end)
"""
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from load import MATCHES

TRAIN_UNTIL = 2023  # train on seasons up to 2023/24
TUNE_SEASON = 2024
TEST_SEASON = 2025
CLASSES = ["A", "D", "H"]  # alphabetical, the order scikit-learn uses


def score(name: str, y: pd.Series, probs: pd.DataFrame) -> dict:
    """probs has one column per class, in CLASSES order."""
    probs = probs[CLASSES]
    return {
        "model": name,
        "accuracy": round(accuracy_score(y, probs.idxmax(axis=1)), 3),
        "log_loss": round(log_loss(y, probs.to_numpy(), labels=CLASSES), 3),
    }


def base_rates(train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Same guess for every match: how often H, D and A happened in training."""
    rates = train["result"].value_counts(normalize=True)
    return pd.DataFrame({c: rates[c] for c in CLASSES}, index=rows.index)


def bookmaker(rows: pd.DataFrame) -> pd.DataFrame:
    """Turn odds into probabilities. 1/odds adds up to more than 1 because of the
    bookmaker's margin, so divide it out."""
    inverse = 1 / rows[["odds_a", "odds_d", "odds_h"]].set_axis(CLASSES, axis=1)
    return inverse.div(inverse.sum(axis=1), axis=0)


def main() -> None:
    df = pd.read_csv(MATCHES, parse_dates=["date"])
    train = df[df["season"] <= TRAIN_UNTIL]
    season = TEST_SEASON if "--test" in sys.argv else TUNE_SEASON
    rows = df[(df["season"] == season)].dropna(subset=["odds_h", "odds_d", "odds_a"])

    print("How training matches ended:")
    print(train["result"].value_counts(normalize=True).round(3).to_string())
    print(f"\nScores on {season}/{(season + 1) % 100:02d} ({len(rows)} matches):")
    results = [
        score("base rates (always home)", rows["result"], base_rates(train, rows)),
        score("bookmaker", rows["result"], bookmaker(rows)),
    ]
    print(pd.DataFrame(results).to_string(index=False))
    print("\nHigher accuracy is better. Lower log loss is better.")


if __name__ == "__main__":
    main()
