"""The simulator must start from the real table and follow the model's chances."""
import numpy as np
import pandas as pd
import pytest

from config import CHOSEN_CONFIG
from features import feature_names
from predict import upcoming_features
from simulate import current_table, match_features, play_out, remaining_matches, summarise

CLUBS = ["Arsenal", "Chelsea", "Everton", "Fulham"]
SEASON = pd.DataFrame(
    [("Arsenal", "Chelsea", "H", 2, 0, 6, 1), ("Everton", "Fulham", "D", 1, 1, 3, 4),
     ("Chelsea", "Everton", "A", 0, 3, 2, 7), ("Fulham", "Arsenal", "A", 1, 2, 5, 5)],
    columns=["home", "away", "result", "home_goals", "away_goals", "home_sot", "away_sot"],
).assign(season=2026, date=pd.to_datetime(["2026-08-15", "2026-08-16", "2026-08-22", "2026-08-23"]))
PAST = pd.DataFrame({"result": ["H", "D", "A"], "home_goals": [1, 0, 0], "away_goals": [0, 0, 1]})


def certain(left, outcome):
    return np.tile(np.array([outcome == o for o in "HDA"], dtype=float), (len(left), 1))


def test_current_table():
    table = current_table(SEASON)
    assert table.index.tolist() == ["Arsenal", "Everton", "Fulham", "Chelsea"]
    assert table.loc["Arsenal"].to_dict() == {"played": 2, "points": 6, "gd": 3, "gf": 4}
    assert table.loc["Chelsea"].to_dict() == {"played": 2, "points": 0, "gd": -5, "gf": 0}


def test_remaining_matches_complete_the_season():
    left = remaining_matches(SEASON)
    everything = pd.concat([SEASON[["home", "away"]], left])
    assert len(everything) == 4 * 3 and not everything.duplicated().any()
    assert not (left["home"] == left["away"]).any()


def test_fast_features_equal_the_ones_used_for_real_predictions():
    left = remaining_matches(SEASON)
    fast = match_features(SEASON, left)
    for i, pair in left.iterrows():
        fixture = pd.Series({"season": 2026, "date": pd.Timestamp("2026-08-30"), **pair})
        slow = upcoming_features(SEASON, fixture)[feature_names(CHOSEN_CONFIG)]
        assert fast.loc[i].to_numpy() == pytest.approx(slow.to_numpy()[0])


def test_certain_results_give_the_only_possible_table():
    table, left = current_table(SEASON), remaining_matches(SEASON)
    positions, points = play_out(table, left, certain(left, "H"), PAST, runs=50)
    # Every club wins its remaining home matches
    expected = table["points"] + 3 * left["home"].value_counts()[table.index]
    assert (points == expected.to_numpy()).all()
    assert (np.sort(positions, axis=1) == [1, 2, 3, 4]).all()


def test_level_on_points_goes_to_goal_difference_then_goals():
    table = pd.DataFrame({"played": 38, "points": 50, "gd": [1, 9, 9], "gf": [90, 40, 60]},
                         index=["A", "B", "C"])
    none_left = pd.DataFrame(columns=["home", "away"])
    positions, _ = play_out(table, none_left, np.empty((0, 3)), PAST, runs=20)
    assert (positions == [3, 2, 1]).all()


def test_a_match_ends_each_way_as_often_as_the_model_says():
    table = pd.DataFrame({"played": 0, "points": 0, "gd": 0, "gf": 0}, index=["A", "B"])
    left = pd.DataFrame({"home": ["B"], "away": ["A"]})
    _, points = play_out(table, left, np.array([[0.6, 0.25, 0.15]]), PAST, runs=40_000)
    home = points[:, 1]
    assert [(home == n).mean() for n in (3, 1, 0)] == pytest.approx([0.6, 0.25, 0.15], abs=0.01)


def test_same_seed_same_answer_and_chances_add_up():
    clubs = [f"Club {n}" for n in range(20)]
    table = pd.DataFrame({"played": 0, "points": 0, "gd": 0, "gf": 0}, index=clubs)
    left = pd.DataFrame([(h, a) for h in clubs for a in clubs if h != a], columns=["home", "away"])
    probs = np.tile([0.45, 0.25, 0.3], (len(left), 1))
    first = summarise(table, *play_out(table, left, probs, PAST, runs=300))
    again = summarise(table, *play_out(table, left, probs, PAST, runs=300))
    pd.testing.assert_frame_equal(first, again)
    assert first[["p_title", "p_top4", "p_relegated"]].sum().tolist() == pytest.approx([1, 4, 3])
