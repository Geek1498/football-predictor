"""XGBoost: many small decision trees, each correcting the ones before it.

It can find patterns a straight-line model misses, but it can also memorise
noise, so the trees are shallow and early stopping picks how many to use.
"""
import pandas as pd
from xgboost import XGBClassifier

from baseline import CLASSES

SETTINGS = {"learning_rate": 0.03, "subsample": 0.8, "min_child_weight": 20,
            "objective": "multi:softprob", "eval_metric": "mlogloss",
            "random_state": 0, "n_jobs": 4}
MAX_TREES = 2000
PATIENCE = 50  # stop after this many trees without improvement


def predict_xgboost(train: pd.DataFrame, rows: pd.DataFrame, features: list,
                    depth: int) -> pd.DataFrame:
    """Same job as predict_logistic, so both run on identical folds.

    1. Hold back the last training season and add trees until it stops improving.
    2. Refit on all of train with that number of trees, so the most recent
       season is learned from too.
    The season being scored (`rows`) plays no part in either step."""
    def labels(df):
        return df["result"].map(CLASSES.index)  # XGBoost wants 0, 1, 2

    last = train["season"].max()
    early, held_back = train[train["season"] < last], train[train["season"] == last]
    finder = XGBClassifier(n_estimators=MAX_TREES, early_stopping_rounds=PATIENCE,
                           max_depth=depth, **SETTINGS)
    finder.fit(early[features], labels(early),
               eval_set=[(held_back[features], labels(held_back))], verbose=False)

    model = XGBClassifier(n_estimators=finder.best_iteration + 1, max_depth=depth, **SETTINGS)
    model.fit(train[features], labels(train))
    return pd.DataFrame(model.predict_proba(rows[features]), columns=CLASSES, index=rows.index)
