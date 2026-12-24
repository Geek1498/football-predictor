"""Rolling validation: compare ideas using the training seasons only.

Run:  python src/validate.py

Each fold trains on every earlier season and scores the next one, the way the
model would really be used:

  train 2007/08-2015/16 -> score 2016/17
  train 2007/08-2016/17 -> score 2017/18
  ...
  train 2007/08-2022/23 -> score 2023/24

Eight seasons give 3,040 scored matches. A single season has only 380, so a
small gain there could easily be luck.
"""
import pandas as pd

from baseline import CLASSES, TRAIN_UNTIL, base_rates, bookmaker
from features import add_elo
from sklearn.metrics import accuracy_score, log_loss
from train import load_matches, make_logistic, training_rows

FOLDS = range(TRAIN_UNTIL - 7, TRAIN_UNTIL + 1)  # 2016/17 to 2023/24


def predict_logistic(train: pd.DataFrame, rows: pd.DataFrame, features: list) -> pd.DataFrame:
    """Learn from train, then give A/D/H probabilities for rows."""
    model = make_logistic().fit(train[features], train["result"])
    return pd.DataFrame(model.predict_proba(rows[features]),
                        columns=model.classes_, index=rows.index)[CLASSES]


def metrics(y: pd.Series, probs: pd.DataFrame) -> dict:
    return {
        "accuracy": accuracy_score(y, probs[CLASSES].idxmax(axis=1)),
        "log_loss": log_loss(y, probs[CLASSES].to_numpy(), labels=CLASSES),
    }


def rolling(df: pd.DataFrame, predict, seasons=FOLDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score `predict(train, rows)` on each season in turn.

    Returns one row of scores per season, plus every prediction. Each
    prediction comes from a model that never saw that season."""
    scores, predictions = [], []
    for season in seasons:
        rows = df[df["season"] == season]
        probs = predict(training_rows(df, before=season), rows)
        scores.append({"season": season, **metrics(rows["result"], probs)})
        predictions.append(probs)
    return pd.DataFrame(scores).set_index("season"), pd.concat(predictions)


def main() -> None:
    df = add_elo(load_matches())
    models = {
        "base rates": base_rates,
        "elo logistic": lambda train, rows: predict_logistic(train, rows, ["elo_diff"]),
        "bookmaker": lambda train, rows: bookmaker(rows),
    }
    for title, seasons in [("Rolling validation", FOLDS), ("2024/25 check", [TRAIN_UNTIL + 1])]:
        results = {name: rolling(df, f, seasons)[0] for name, f in models.items()}
        if len(seasons) > 1:
            print("Log loss by season:")
            print(pd.DataFrame({n: r["log_loss"] for n, r in results.items()}).round(4).to_string())
        print(f"\n{title}, average:")
        print(pd.DataFrame({n: r.mean() for n, r in results.items()}).T.round(4).to_string())


if __name__ == "__main__":
    main()
