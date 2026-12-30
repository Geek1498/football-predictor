"""The page must show saved predictions as they are, in the right view."""
import json

import pandas as pd

from build_page import match_lines, render
from load import CURRENT_SEASON as S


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
