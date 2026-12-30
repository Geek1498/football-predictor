"""How good were the saved predictions? Model against base rates and the bookmaker.

Run:  python src/load.py                (first, to fetch the results)
      python src/score_predictions.py

Only matches in the predictions file are scored, so a match nobody predicted
beforehand can never be added afterwards. Don't tune the model on these scores:
they are the honest test of the frozen one.
"""
import numpy as np
import pandas as pd

from baseline import CLASSES, TEST_SEASON, base_rates
from load import CURRENT_SEASON
from predict import KEY, read_saved
from train import load_matches, training_rows
from validate import metrics

ENOUGH = 100  # below this, the gaps between models are mostly luck


def scoreable(saved: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Predictions made before kickoff whose match has been played.

    Joining on the date too leaves out a prediction for a postponed match: it was
    made for a different day, with older form."""
    early = pd.to_datetime(saved["predicted_at_utc"], utc=True) < pd.to_datetime(
        saved["kickoff_uk"], utc=True)
    results = matches[KEY + ["result"]].assign(date=matches["date"].dt.strftime("%Y-%m-%d"))
    return saved[early].drop_duplicates(KEY).merge(results, on=KEY)


def compare(rows: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and log loss for all three on exactly the same matches."""
    y = rows["result"]
    probs = {
        "base rates": base_rates(train, rows),
        "model": rows[[f"p_{c.lower()}" for c in CLASSES]].set_axis(CLASSES, axis=1),
        "bookmaker": rows[[f"book_{c.lower()}" for c in CLASSES]].set_axis(CLASSES, axis=1),
    }
    # Rounding for the file can leave a total of 0.99999, so divide it out
    return pd.DataFrame({name: metrics(y, p.div(p.sum(axis=1), axis=0))
                         for name, p in probs.items()}).T


def main() -> None:
    saved, matches = read_saved(), load_matches(CURRENT_SEASON)
    if saved.empty:
        print("No predictions saved yet.")
        return
    rows = scoreable(saved, matches)
    print(f"{len(saved)} predictions saved, {len(rows)} with a result so far.")
    scored = rows.dropna(subset=["book_h", "book_d", "book_a"])
    if len(scored) < len(rows):
        print(f"{len(rows) - len(scored)} left out because there were no odds to compare with.")
    if scored.empty:
        print("Nothing to score yet.")
        return

    print("\n" + scored[["date", "home", "away", "p_h", "p_d", "p_a", "pick", "result"]]
          .round(3).to_string(index=False))
    print(f"\nScores on {len(scored)} matches:")
    print(compare(scored, training_rows(matches, before=TEST_SEASON)).round(4).to_string())

    if len(scored) < ENOUGH:
        print(f"\nToo few matches to conclude anything: wait for at least {ENOUGH}.")
    else:
        # Average gap per match, with a rough 95% range
        i = np.arange(len(scored))
        col = scored["result"].str.lower()
        loss = {k: -np.log([scored[f"{k}_{c}"].iloc[n] for n, c in zip(i, col)]) for k in ("p", "book")}
        gap = loss["p"] - loss["book"]
        print(f"\nModel minus bookmaker log loss: {gap.mean():+.4f}, give or take "
              f"{1.96 * gap.std(ddof=1) / np.sqrt(len(gap)):.4f}. If that range includes 0, "
              "it is too close to call.")


if __name__ == "__main__":
    main()
