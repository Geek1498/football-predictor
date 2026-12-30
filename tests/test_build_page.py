"""The page must show saved predictions as they are, in the right view."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from build_page import GAPS, match_lines, outlook_lines, reasons, render
from load import CURRENT_SEASON as S
from train import make_logistic


def line(home, away, date, made=None):
    return {"season": S, "date": date, "home": home, "away": away, "kickoff_uk": f"{date}T15:00:00+00:00",
            "predicted_at_utc": made or f"{date}T09:00:00+00:00", "p_h": 0.5, "p_d": 0.3, "p_a": 0.2,
            "book_h": float("nan"), "book_d": float("nan"), "book_a": float("nan")}


MATCHES = pd.DataFrame({
    "season": [S, S], "date": pd.to_datetime(["2026-12-12", "2026-12-19"]),
    "home": ["Arsenal", "Everton"], "away": ["Chelsea", "Fulham"], "result": ["H", "A"],
    "home_goals": [2.0, 0.0], "away_goals": [1.0, 3.0]})


def test_matches_move_to_the_track_record_once_the_result_is_in():
    saved = pd.DataFrame([line("Arsenal", "Chelsea", "2026-12-12"), line("Chelsea", "Everton", "2026-12-30")])
    waiting, scored = match_lines(saved, MATCHES)
    assert [m["home"] for m in waiting] == ["Chelsea"]
    assert [(m["home"], m["result"], m["score"]) for m in scored] == [("Arsenal", "H", [2, 1])]
    assert waiting[0]["model"] == [0.5, 0.3, 0.2] and waiting[0]["book"] is None


def test_postponed_and_late_predictions_are_not_shown_as_scored():
    saved = pd.DataFrame([
        line("Everton", "Fulham", "2026-12-05"),  # played later, on 19 December
        line("Arsenal", "Chelsea", "2026-12-12", made="2026-12-12T15:00:00+00:00"),  # too late
        line("Chelsea", "Everton", "2026-12-20"), line("Chelsea", "Everton", "2026-12-30")])  # moved
    waiting, scored = match_lines(saved, MATCHES)
    assert scored == []
    assert [m["kickoff"][:10] for m in waiting] == ["2026-12-30"]


def test_text_in_the_data_cannot_break_out_of_the_script():
    page = render({"club": "</script><b>"})
    assert "</script><b>" not in page
    assert json.dumps("<").strip('"') in page or "\\u003c/script>" in page


def test_reasons_add_up_to_the_models_own_chances():
    rng = np.random.default_rng(0)
    gaps = pd.DataFrame(rng.normal([10, 0, 1], [120, 0.8, 3], (300, 3)), columns=list(GAPS))
    model = make_logistic().fit(gaps, rng.choice(list("HDA"), 300))
    chance = dict(zip(model.classes_, model.predict_proba(gaps.head(1))[0]))
    why = reasons(gaps.iloc[0], model)
    assert set(why) == {"home", *GAPS.values()}
    assert sum(why.values()) == pytest.approx(math.log(chance["H"] / chance["A"]), abs=0.005)


def test_title_chance_is_compared_with_the_simulation_before(tmp_path):
    run = {"club": "Arsenal", "position_now": 1, "played": 17, "points_now": 38, "gd_now": 14,
           "p_top4": 1.0, "p_relegated": 0.0, "points_avg": 84.0, "points_low": 77, "points_high": 90,
           "runs": 10000, "data_as_of": "2026-12-27"}
    path = tmp_path / "outlook.csv"
    pd.DataFrame([{**run, "matches_played": 170, "p_title": 0.7}]).to_csv(path, index=False)
    assert outlook_lines(path)["clubs"][0]["p_title_before"] is None
    pd.DataFrame([{**run, "matches_played": 170, "p_title": 0.7},
                  {**run, "matches_played": 180, "p_title": 0.8}]).to_csv(path, index=False)
    club = outlook_lines(path)["clubs"][0]
    assert (club["p_title"], club["p_title_before"]) == (0.8, 0.7)
