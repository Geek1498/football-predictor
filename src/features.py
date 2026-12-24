"""Pre-match features. This one is yours to write.

Golden rule: a feature may only use matches played BEFORE the one it describes.
"""
import pandas as pd

START = 1500  # every team's first rating
K = 20  # how far one result moves a rating
HOME_ADVANTAGE = 60  # rating points added to the home team


def add_elo(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with home_elo, away_elo and elo_diff columns.

    df is sorted by date. Keep a dict of current ratings and, for each match:
      1. Look up both ratings (START if the team is new).
      2. Record them. These are the features, so do this before step 4.
      3. Work out the home team's expected score:
           gap = home + HOME_ADVANTAGE - away
           expected = 1 / (1 + 10 ** (-gap / 400))
      4. Update, where actual is 1 for H, 0.5 for D and 0 for A:
           change = K * (actual - expected)
           the home team gains `change`, the away team loses it

    elo_diff is home_elo - away_elo.
    Check your work with:  python -m pytest
    """
    ratings = {}  # team -> current rating
    home_elos = []
    away_elos = []

    for match in df.itertuples():
        home_elo = ratings.get(match.home, START)
        away_elo = ratings.get(match.away, START)

        # Save the pre-match ratings before anything below changes them
        home_elos.append(home_elo)
        away_elos.append(away_elo)

        # TODO (Simba): steps 3 and 4 from the docstring go here.
        # Use match.result to work out the change, then store both teams'
        # new ratings in the ratings dict.

    out = df.copy()
    out["home_elo"] = home_elos
    out["away_elo"] = away_elos
    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    return out
