"""Pre-match features.

Golden rule: a feature may only use matches played BEFORE the one it describes.
"""
from collections import defaultdict

import pandas as pd

START = 1500  # every team's first rating
K = 20  # how far one result moves a rating
HOME_ADVANTAGE = 60  # rating points added to the home team
ACTUAL = {"H": 1, "D": 0.5, "A": 0}  # result from the home team's side


def add_elo(df: pd.DataFrame, k: float = K, home_advantage: float = HOME_ADVANTAGE,
            summer_reset: float = 0, goal_margin: float = 0) -> pd.DataFrame:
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

    summer_reset pulls every rating towards START between seasons, because
    squads change over the summer: 0 keeps ratings as they are, 0.25 closes a
    quarter of the gap to 1500 and 1 starts everyone afresh.

    goal_margin makes big wins move ratings further: `change` is multiplied by
    margin ** goal_margin. At 0 every win counts the same. At 0.5 a 4-0 win
    counts double (the square root of 4) and at 1 it counts four times. Draws
    and one-goal wins are never affected.
    Check your work with:  python -m pytest
    """
    ratings = {}  # team -> current rating
    home_elos = []
    away_elos = []
    season = None

    if goal_margin:
        # A draw has a margin of 0, but it should still count as one normal result
        margin = (df["home_goals"] - df["away_goals"]).abs().clip(lower=1)
        weights = margin ** goal_margin
    else:
        weights = [1] * len(df)  # switched off, so the goals are not even read

    for match, weight in zip(df.itertuples(), weights):
        if summer_reset and match.season != season:
            season = match.season
            ratings = {team: rating + summer_reset * (START - rating)
                       for team, rating in ratings.items()}

        home_elo = ratings.get(match.home, START)
        away_elo = ratings.get(match.away, START)

        # Save the pre-match ratings before anything below changes them
        home_elos.append(home_elo)
        away_elos.append(away_elo)

        # How likely was the home team to win? (a draw counts as half a win)
        gap = home_elo + home_advantage - away_elo
        expected = 1 / (1 + 10 ** (-gap / 400))

        # Move both ratings by the size of the surprise. Whatever one team
        # gains the other loses, so the average rating stays the same.
        change = k * weight * (ACTUAL[match.result] - expected)
        ratings[match.home] = home_elo + change
        ratings[match.away] = away_elo - change

    out = df.copy()
    out["home_elo"] = home_elos
    out["away_elo"] = away_elos
    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    return out


def _recent_average_diff(df: pd.DataFrame, home_values, away_values, window: int) -> list:
    """Home team's average over its last `window` matches, minus the away team's.

    home_values and away_values say what each team earned in each match (points,
    for example). Matches from before last season are too old to count, which
    matters for clubs coming back up after years away. A team with no recent
    matches gives a blank, which the model pipeline fills in.
    """
    history = defaultdict(list)  # team -> [(season, value), ...], oldest first
    diffs = []

    def average(team, season):
        recent = [v for s, v in history[team][-window:] if s >= season - 1]
        return sum(recent) / len(recent) if recent else float("nan")

    for season, home, away, home_value, away_value in zip(
            df["season"], df["home"], df["away"], home_values, away_values):
        # Record first, exactly as in add_elo...
        diffs.append(average(home, season) - average(away, season))
        # ...then let this match count towards later ones
        if pd.notna(home_value) and pd.notna(away_value):
            history[home].append((season, home_value))
            history[away].append((season, away_value))
    return diffs


def add_form(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """form_diff: gap in average points per match over the last `window` matches."""
    home_points = df["result"].map({"H": 3, "D": 1, "A": 0})
    away_points = df["result"].map({"H": 0, "D": 1, "A": 3})
    return df.assign(form_diff=_recent_average_diff(df, home_points, away_points, window))


def add_shots(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """sot_diff: gap in average shots-on-target margin (for minus against)."""
    margin = df["home_sot"] - df["away_sot"]
    return df.assign(sot_diff=_recent_average_diff(df, margin, -margin, window))


def add_rest(df: pd.DataFrame, cap: int = 14) -> pd.DataFrame:
    """rest_diff: home team's days since its last league match, minus the away team's.

    Capped, because a summer off is not 90 days' worth of freshness. Cup and
    European matches are not in the data, so true rest is often shorter.
    """
    last_played = {}
    diffs = []
    for date, home, away in zip(df["date"], df["home"], df["away"]):
        rest = [min((date - last_played[team]).days, cap) if team in last_played else cap
                for team in (home, away)]
        diffs.append(rest[0] - rest[1])
        last_played[home] = last_played[away] = date
    return df.assign(rest_diff=diffs)


def add_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Add everything a model config asks for (see config.py)."""
    df = add_elo(df, config["k"], config["home_advantage"], config["summer_reset"],
                 config["goal_margin"])
    if config["form_window"]:
        df = add_form(df, config["form_window"])
    if config["shots_window"]:
        df = add_shots(df, config["shots_window"])
    if config["rest"]:
        df = add_rest(df)
    return df


def feature_names(config: dict) -> list:
    """The columns the model sees for a config."""
    names = ["elo_diff"]
    names += ["form_diff"] if config["form_window"] else []
    names += ["sot_diff"] if config["shots_window"] else []
    names += ["rest_diff"] if config["rest"] else []
    return names
