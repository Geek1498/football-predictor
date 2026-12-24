"""Every feature must be right, and must not see its own match or later ones."""
import pandas as pd
import pytest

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
    "home_sot": [5, 3, 2, 6, 1, 4],
    "away_sot": [1, 3, 7, 2, 8, 4],
})
EVERYTHING = {"k": 20, "home_advantage": 60, "summer_reset": 0.25,
              "form_window": 2, "shots_window": 2, "rest": True}


@pytest.mark.parametrize("row", range(len(SEASONS)))
def test_no_feature_sees_its_own_match_or_later_ones(row):
    """Rewrite match `row` and everything after it: features up to and
    including `row` must stay exactly the same."""
    changed = SEASONS.copy()
    changed.loc[row:, "result"] = changed.loc[row:, "result"].map({"H": "A", "D": "H", "A": "D"})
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
