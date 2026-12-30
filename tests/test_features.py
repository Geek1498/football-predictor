"""Every feature must be right, and must not see its own match or later ones."""
import pandas as pd
import pytest

from config import CHOSEN_CONFIG
from features import START, add_elo, add_features, feature_names

MATCHES = pd.DataFrame({
    "home": ["Arsenal", "Chelsea", "Arsenal"],
    "away": ["Chelsea", "Arsenal", "Chelsea"],
    "result": ["H", "D", "A"],
})


def test_first_match_uses_starting_ratings():
    first = add_elo(MATCHES).iloc[0]
    assert first["home_elo"] == first["away_elo"] == START


def test_known_values():
    second = add_elo(MATCHES).iloc[1]  # Chelsea at home after losing to Arsenal
    assert second["home_elo"] == pytest.approx(1491.71, abs=0.01)
    assert second["away_elo"] == pytest.approx(1508.29, abs=0.01)
    assert second["elo_diff"] == pytest.approx(-16.58, abs=0.02)


def test_no_leakage():
    """Changing a result must not change that match's own features."""
    changed = MATCHES.assign(result=["H", "D", "H"])
    cols = ["home_elo", "away_elo", "elo_diff"]
    pd.testing.assert_frame_equal(add_elo(MATCHES)[cols], add_elo(changed)[cols])


# --- Leakage and value tests for the later features ---

SEASONS = pd.DataFrame({
    "season": [2010, 2010, 2010, 2011, 2011, 2011],
    "date": pd.to_datetime(["2010-08-14", "2010-08-21", "2010-08-24",
                            "2011-08-13", "2011-08-20", "2011-08-27"]),
    "home": ["Arsenal", "Chelsea", "Arsenal", "Everton", "Chelsea", "Arsenal"],
    "away": ["Chelsea", "Arsenal", "Everton", "Arsenal", "Everton", "Chelsea"],
    "result": ["H", "D", "A", "H", "A", "D"],
    "home_goals": [4, 1, 0, 2, 0, 2],
    "away_goals": [0, 1, 3, 1, 2, 2],
    "home_sot": [5, 3, 2, 6, 1, 4],
    "away_sot": [1, 3, 7, 2, 8, 4],
})
EVERYTHING = {"k": 20, "home_advantage": 60, "summer_reset": 0.25, "goal_margin": 0.5,
              "form_window": 2, "shots_window": 2, "rest": True}


@pytest.mark.parametrize("row", range(len(SEASONS)))
def test_no_feature_sees_its_own_match_or_later_ones(row):
    """Rewrite match `row` and everything after it: features up to and
    including `row` must stay exactly the same."""
    changed = SEASONS.copy()
    changed.loc[row:, "result"] = changed.loc[row:, "result"].map({"H": "A", "D": "H", "A": "D"})
    changed.loc[row:, ["home_goals", "away_goals"]] = changed.loc[
        row:, ["away_goals", "home_goals"]].to_numpy() + [3, 0]
    changed.loc[row:, ["home_sot", "away_sot"]] += [10, 3]
    names = feature_names(EVERYTHING)
    before = add_features(SEASONS, EVERYTHING)[names]
    after = add_features(changed, EVERYTHING)[names]
    pd.testing.assert_frame_equal(before.loc[:row], after.loc[:row])
    if row < len(SEASONS) - 1:  # and the change must show up later on
        assert not before.loc[row + 1:].equals(after.loc[row + 1:])


def test_form_shots_and_rest_values():
    third = add_features(SEASONS, EVERYTHING).iloc[3]  # Everton v Arsenal, new season
    # Everton: 3 points from 1 match. Arsenal: last 2 matches gave 1 and 0
    assert third["form_diff"] == pytest.approx(3 - 0.5)
    # Everton +5 on target. Arsenal: 0 and -5
    assert third["sot_diff"] == pytest.approx(5 - -2.5)
    assert third["rest_diff"] == 0  # both capped after the summer
    assert add_features(SEASONS, EVERYTHING).iloc[4]["rest_diff"] == 14 - 7


def test_summer_reset_pulls_ratings_to_the_start():
    fresh = add_elo(SEASONS, summer_reset=1).iloc[3]
    assert fresh["home_elo"] == fresh["away_elo"] == START


# --- Goal margin ---

def rating_gain(home_goals, away_goals, goal_margin):
    """How far a home win or draw moves the home team's rating, from equal ratings."""
    played = pd.DataFrame({
        "home": ["Arsenal", "Arsenal"], "away": ["Chelsea", "Chelsea"],
        "result": ["H" if home_goals > away_goals else "D", "D"],
        "home_goals": [home_goals, 0], "away_goals": [away_goals, 0],
    })
    return add_elo(played, goal_margin=goal_margin).iloc[1]["home_elo"] - START


def test_bigger_wins_move_ratings_further():
    one_nil = rating_gain(1, 0, 0.5)
    assert rating_gain(4, 0, 0.5) == pytest.approx(2 * one_nil)  # square root of 4
    assert rating_gain(4, 0, 1) == pytest.approx(4 * one_nil)
    assert rating_gain(3, 2, 0.5) == pytest.approx(one_nil)  # the margin counts, not the goals


def test_draws_and_one_goal_wins_ignore_the_setting():
    for score in [(1, 0), (0, 0), (2, 2)]:
        assert rating_gain(*score, 0.5) == rating_gain(*score, 0) != 0


def test_goal_margin_is_off_by_default_and_in_the_live_model():
    """The live model is frozen, so its ratings must not depend on the score."""
    assert CHOSEN_CONFIG["goal_margin"] == 0
    no_goals = SEASONS.drop(columns=["home_goals", "away_goals"])
    pd.testing.assert_series_equal(add_elo(SEASONS)["elo_diff"], add_elo(no_goals)["elo_diff"])


@pytest.mark.parametrize("row", [0, 2, 3, 4])  # the wins: a draw has no margin to change
def test_a_score_cannot_change_its_own_rating(row):
    """Same result, bigger win: only later matches may notice."""
    changed = SEASONS.copy()
    side = "away_goals" if changed.loc[row, "result"] == "A" else "home_goals"
    changed.loc[row, side] += 5
    before = add_elo(SEASONS, goal_margin=0.5)["elo_diff"]
    after = add_elo(changed, goal_margin=0.5)["elo_diff"]
    pd.testing.assert_series_equal(before.loc[:row], after.loc[:row])
    assert not before.loc[row + 1:].equals(after.loc[row + 1:])
