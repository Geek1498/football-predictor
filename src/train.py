"""Train the match model: logistic regression on pre-match features.

Run:  python src/train.py

The seasons and what each is allowed to be used for:
  2005/06-2006/07  warm up the ratings only (everyone starts at 1500)
  2007/08-2023/24  training
  2024/25          tuning season, a check on choices made inside training
  2025/26          final test, only ever loaded by final_test.py
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import TRAIN_UNTIL, TUNE_SEASON
from features import add_elo
from load import MATCHES

FIRST_TRAIN_SEASON = 2007  # 2005/06 and 2006/07 only warm up the ratings


def load_matches(last_season: int = TUNE_SEASON) -> pd.DataFrame:
    """Matches up to last_season. The default leaves the final test season out,
    so nothing downstream can use it by accident."""
    df = pd.read_csv(MATCHES, parse_dates=["date"])
    return df[df["season"] <= last_season].reset_index(drop=True)


def make_logistic():
    """Fill gaps, put features on one scale, then fit the regression.

    Because the steps are one pipeline, fit() learns the fill value and the
    scale from the training rows only. Doing either on the whole table first
    would leak information from the season being scored."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


def training_rows(df: pd.DataFrame, before: int) -> pd.DataFrame:
    """Rows a model may learn from when it will be scored on season `before`."""
    return df[(df["season"] >= FIRST_TRAIN_SEASON) & (df["season"] < before)]


def main() -> None:
    # Ratings run over every season in order; only then are the early ones dropped
    df = add_elo(load_matches())
    features = ["elo_diff"]
    train = training_rows(df, before=TUNE_SEASON)
    model = make_logistic().fit(train[features], train["result"])
    print(f"Trained on {len(train)} matches, {FIRST_TRAIN_SEASON}/08 to "
          f"{TRAIN_UNTIL}/{(TRAIN_UNTIL + 1) % 100:02d}")

    print("\nWhat it predicts for different Elo gaps (home minus away):")
    gaps = pd.DataFrame({"elo_diff": [-300, -150, 0, 150, 300]})
    probs = pd.DataFrame(model.predict_proba(gaps), columns=model.classes_)
    print(pd.concat([gaps, probs.round(3)], axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
