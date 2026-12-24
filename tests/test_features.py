"""These fail until you write add_elo. That is expected."""
import pandas as pd
import pytest

from features import START, add_elo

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
