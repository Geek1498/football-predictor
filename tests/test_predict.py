"""Predictions must be made before kickoff, from past matches only, and never change."""
import numpy as np
import pandas as pd
import pytest

from load import CURRENT_SEASON as S
from predict import KEY, append, choose, read_fixtures, read_saved, upcoming_features, warnings
from score_predictions import compare, scoreable

CLUBS = {"Arsenal", "Chelsea", "Everton", "Fulham"}
HEADER = "Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A\n"
NONE_SAVED = pd.DataFrame(columns=KEY)
MATCHES = pd.DataFrame({
    "season": [S, S, S],
    "date": pd.to_datetime(["2026-12-05", "2026-12-12", "2026-12-19"]),
    "home": ["Arsenal", "Chelsea", "Everton"],
    "away": ["Chelsea", "Everton", "Arsenal"],
    "result": ["H", "D", "A"],
    "home_sot": [5, 3, 2],
    "away_sot": [1, 3, 7],
})


def fixtures(tmp_path, *rows):
    path = tmp_path / "fixtures.csv"
    path.write_text(HEADER + "\n".join(rows), encoding="utf-8-sig")
    return read_fixtures(path, CLUBS)


def utc(text):
    return pd.Timestamp(text, tz="UTC")


# --- Time zones ---

@pytest.mark.parametrize("date, expected", [
    ("30/12/2026", "2026-12-30 19:30"),  # winter: UK time is UTC
    ("10/04/2027", "2027-04-10 18:30"),  # summer: UK time is an hour ahead
])
def test_kickoff_is_read_as_uk_time(tmp_path, date, expected):
    f = fixtures(tmp_path, f"E0,{date},19:30,Arsenal,Fulham,2,3,4").iloc[0]
    assert f["kickoff"] == utc(expected)


def test_harare_clock_time_is_not_mistaken_for_uk_time(tmp_path):
    """20:30 in Harare is 18:30 in the UK, so a 19:30 UK match has not started."""
    f = fixtures(tmp_path, "E0,30/12/2026,19:30,Arsenal,Fulham,2,3,4")
    before = pd.Timestamp("2026-12-30 20:30", tz="Africa/Harare")
    after = pd.Timestamp("2026-12-30 21:30", tz="Africa/Harare")  # kickoff exactly
    assert len(choose(f, MATCHES, NONE_SAVED, before)[0]) == 1
    assert len(choose(f, MATCHES, NONE_SAVED, after)[0]) == 0


# --- What may be predicted ---

def test_unknown_club_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Arsenal FC"):
        fixtures(tmp_path, "E0,30/12/2026,19:30,Arsenal FC,Fulham,2,3,4")


def test_other_divisions_are_ignored(tmp_path):
    f = fixtures(tmp_path, "E1,30/12/2026,19:30,Derby,Stoke,2,3,4",
                 "E0,30/12/2026,19:30,Arsenal,Fulham,2,3,4")
    assert f["home"].tolist() == ["Arsenal"]


def test_only_the_first_match_of_a_club_is_predicted(tmp_path):
    f = fixtures(tmp_path, "E0,02/01/2027,15:00,Fulham,Chelsea,2,3,4",
                 "E0,30/12/2026,19:30,Arsenal,Fulham,2,3,4")
    keep, skipped = choose(f, MATCHES, NONE_SAVED, utc("2026-12-30 10:00"))
    assert keep["home"].tolist() == ["Arsenal"]
    assert "Fulham" in skipped[0][1]


def test_a_missing_result_blocks_that_clubs_next_match(tmp_path):
    f = fixtures(tmp_path, "E0,29/12/2026,19:30,Arsenal,Fulham,2,3,4",
                 "E0,02/01/2027,15:00,Fulham,Chelsea,2,3,4")
    assert choose(f, MATCHES, NONE_SAVED, utc("2026-12-30 10:00"))[0].empty


@pytest.mark.parametrize("now, expected", [
    ("2026-12-31 09:00", []),           # the 30 December result is not in yet
    ("2027-01-04 09:00", ["Fulham"]),   # still nothing after 4 days: postponed
])
def test_a_missing_result_blocks_even_when_the_fixture_list_forgot_the_match(tmp_path, now, expected):
    f = fixtures(tmp_path, "E0,05/01/2027,19:30,Fulham,Chelsea,2,3,4")
    saved = pd.DataFrame([line("Arsenal", "Fulham")])
    assert choose(f, MATCHES, saved, utc(now))[0]["home"].tolist() == expected


# --- Features ---

def test_features_ignore_the_future_and_match_training(tmp_path):
    """An upcoming match must get exactly the features it would have had in
    training, whatever happens in it or afterwards."""
    f = fixtures(tmp_path, "E0,12/12/2026,15:00,Chelsea,Everton,2,3,4").iloc[0]
    from config import CHOSEN_CONFIG
    from features import add_features
    before = upcoming_features(MATCHES.iloc[:1], f)
    # Now the data also holds the match itself and a later one
    assert upcoming_features(MATCHES, f).to_numpy() == pytest.approx(before.to_numpy(), nan_ok=True)
    trained = add_features(MATCHES, CHOSEN_CONFIG).iloc[[1]][before.columns]
    assert trained.to_numpy() == pytest.approx(before.to_numpy(), nan_ok=True)
    assert before["elo_diff"].iloc[0] < 0  # Chelsea lost first, so this is a real check


def test_odds_never_reach_the_features(tmp_path):
    f = fixtures(tmp_path, "E0,30/12/2026,19:30,Arsenal,Everton,2,3,4").iloc[0]
    other = f.copy()
    other[["odds_h", "odds_d", "odds_a"]] = [50, 20, 1.01]
    pd.testing.assert_frame_equal(upcoming_features(MATCHES, f), upcoming_features(MATCHES, other))


# --- Saving and scoring ---

def line(home, away, date="2026-12-30", made="2026-12-30T10:00:00+00:00"):
    return {"season": S, "date": date, "home": home, "away": away,
            "kickoff_uk": f"{date}T19:30:00+00:00", "predicted_at_utc": made}


def test_saved_lines_are_kept_and_not_repeated(tmp_path):
    path = tmp_path / "saved.csv"
    append(pd.DataFrame([line("Arsenal", "Fulham")]), path)
    first = path.read_bytes()
    f = fixtures(tmp_path, "E0,30/12/2026,19:30,Arsenal,Fulham,2,3,4",
                 "E0,30/12/2026,19:30,Chelsea,Everton,2,3,4")
    keep, skipped = choose(f, MATCHES.iloc[:1], read_saved(path), utc("2026-12-30 11:00"))
    assert keep["home"].tolist() == ["Chelsea"]
    assert skipped == [("Arsenal v Fulham", "already predicted")]
    append(pd.DataFrame([line("Chelsea", "Everton")]), path)
    assert path.read_bytes().startswith(first)
    assert len(read_saved(path)) == 2


def test_only_predictions_made_before_kickoff_are_scored():
    saved = pd.DataFrame([
        line("Everton", "Arsenal", "2026-12-19", "2026-12-19T19:29:59+00:00"),
        line("Chelsea", "Everton", "2026-12-12", "2026-12-12T19:30:00+00:00"),  # too late
        line("Arsenal", "Chelsea", "2026-12-01", "2026-12-01T10:00:00+00:00"),  # postponed
    ])
    rows = scoreable(saved, MATCHES)
    assert rows[["home", "result"]].to_numpy().tolist() == [["Everton", "A"]]


def test_warns_when_a_predicted_match_has_no_result():
    saved = pd.DataFrame([line("Arsenal", "Fulham")])
    assert not any("Fulham" in w for w in warnings(MATCHES, saved, utc("2026-12-30 20:00")))
    assert any("Arsenal v Fulham" in w for w in warnings(MATCHES, saved, utc("2026-12-31 09:00")))


def test_scores_use_the_right_probability_for_each_result():
    rows = pd.DataFrame({"result": ["H", "A"], "p_h": [0.5, 0.2], "p_d": [0.3, 0.2], "p_a": [0.2, 0.6],
                         "book_h": [0.4, 0.5], "book_d": [0.3, 0.3], "book_a": [0.3, 0.2]})
    scores = compare(rows, train=pd.DataFrame({"result": ["H", "H", "D", "A"]}))
    assert scores.loc["model", "log_loss"] == pytest.approx(-(np.log(0.5) + np.log(0.6)) / 2)
    assert scores.loc["bookmaker", "log_loss"] == pytest.approx(-(np.log(0.4) + np.log(0.2)) / 2)
    assert scores.loc["base rates", "log_loss"] == pytest.approx(-(np.log(0.5) + np.log(0.25)) / 2)
    assert scores["accuracy"].to_dict() == {"base rates": 0.5, "model": 1.0, "bookmaker": 0.5}
