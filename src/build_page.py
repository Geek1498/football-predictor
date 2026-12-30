"""Build the match page: this round, track record and season outlook.

Run:  python src/build_page.py   (last, after predict.py and simulate.py)
Out:  docs/index.html, one file that opens in any browser

It only reads what the other scripts saved and puts it into page_template.html.
Every number on the page comes from those files.
"""
import json
from pathlib import Path

import pandas as pd

from baseline import TEST_SEASON
from load import CURRENT_SEASON, ROOT
from predict import KEY, frozen_model, read_saved
from score_predictions import compare, scoreable
from simulate import OUTLOOK
from train import load_matches, training_rows

TEMPLATE = Path(__file__).with_name("page_template.html")
PAGE = ROOT / "docs" / "index.html"
# The model's inputs, in the order it takes them, and what the page calls them
GAPS = {"elo_diff": "strength", "form_diff": "form", "sot_diff": "shots"}
SIDES = [c.lower() for c in "HDA"]


def chances(row, prefix: str):
    """[home, draw, away], or None if there were no odds."""
    values = [row[f"{prefix}_{s}"] for s in SIDES]
    return None if any(pd.isna(v) for v in values) else [round(float(v), 4) for v in values]


def reasons(row, model) -> dict:
    """How far each thing moved the chances towards the home club (above 0) or
    the away club (below 0).

    The model scores each result as bias + weight x rescaled gap, summed. Taking
    the away score from the home score leaves one number per input, and they add
    up to log(home chance / away chance). Whatever is left when every gap is 0 is
    home advantage."""
    fill, scale, regression = (step for _, step in model.steps)
    classes = list(regression.classes_)
    home, away = classes.index("H"), classes.index("A")
    per_unit = (regression.coef_[home] - regression.coef_[away]) / scale.scale_
    gaps = pd.Series([row[name] for name in GAPS], dtype=float).fillna(pd.Series(fill.statistics_))
    push = dict(zip(GAPS.values(), per_unit * gaps.to_numpy()))
    push["home"] = (regression.intercept_[home] - regression.intercept_[away]
                    - (per_unit * scale.mean_).sum())
    return {name: round(float(value), 3) for name, value in push.items()}


def match_lines(saved: pd.DataFrame, matches: pd.DataFrame) -> tuple[list, list]:
    """Saved predictions, split into those still to be settled and those scored.

    A prediction for a postponed match appears in neither: it was made for
    another day, so it is never scored and a new one replaces it."""
    scored = scoreable(saved, matches)
    season = matches[matches["season"] == CURRENT_SEASON]
    played = set(season[["home", "away"]].itertuples(index=False, name=None))
    # If a match was predicted twice, only the newest date is still to come
    waiting = saved.sort_values("date").drop_duplicates(["home", "away"], keep="last")
    waiting = waiting[[pair not in played for pair in zip(waiting["home"], waiting["away"])]]

    def line(row):
        return {"home": row["home"], "away": row["away"], "kickoff": row["kickoff_uk"],
                "model": chances(row, "p"), "book": chances(row, "book")}

    goals = season.assign(date=season["date"].dt.strftime("%Y-%m-%d"))[KEY + ["home_goals", "away_goals"]]
    scored = scored.merge(goals, on=KEY).sort_values("kickoff_uk", ascending=False)
    return ([line(r) for _, r in waiting.sort_values(["kickoff_uk", "home"]).iterrows()],
            [{**line(r), "result": r["result"], "score": [int(r["home_goals"]), int(r["away_goals"])]}
             for _, r in scored.iterrows()])


def live_scores(saved: pd.DataFrame, matches: pd.DataFrame):
    """This season's accuracy and log loss, on matches that also had odds."""
    rows = scoreable(saved, matches).dropna(subset=[f"book_{s}" for s in SIDES])
    if rows.empty:
        return None
    table = compare(rows, training_rows(matches, before=TEST_SEASON))
    return {"matches": len(rows), "scores": score_list(table)}


def score_list(table: pd.DataFrame) -> list:
    return [{"name": n, "accuracy": round(r["accuracy"], 4), "log_loss": round(r["log_loss"], 4)}
            for n, r in table.iterrows()]


def outlook_lines(path: Path = OUTLOOK) -> dict:
    """The newest simulation only."""
    saved = pd.read_csv(path)
    newest = saved[saved["matches_played"] == saved["matches_played"].max()]
    first = newest.iloc[0]
    older = saved[saved["matches_played"] < first["matches_played"]]
    before = older[older["matches_played"] == older["matches_played"].max()].set_index("club")["p_title"]
    columns = ["club", "position_now", "played", "points_now", "gd_now", "p_title", "p_top4",
               "p_relegated", "points_avg", "points_low", "points_high"]
    return {"as_of": first["data_as_of"], "matches_played": int(first["matches_played"]),
            "runs": int(first["runs"]), "clubs": [{**c, "p_title_before": before.get(c["club"])}
                      for c in newest[columns].to_dict("records")]}


def backtest_lines() -> dict:
    rows = pd.read_csv(ROOT / "reports" / "simulator_backtest.csv")
    inside = rows["final_points"].between(rows["points_low"], rows["points_high"]).mean()
    return {"seasons": int(rows["season"].nunique()), "clubs": len(rows),
            "inside": round(float(inside), 3),
            "miss": round(float((rows["final_points"] - rows["points_avg"]).abs().mean()), 1)}


def page_data() -> dict:
    matches, saved = load_matches(CURRENT_SEASON), read_saved()
    upcoming, scored = match_lines(saved, matches)
    model = frozen_model(matches)
    gaps = saved.set_index(["home", "away", "kickoff_uk"])
    for m in upcoming:
        m["why"] = reasons(gaps.loc[(m["home"], m["away"], m["kickoff"])], model)
    test = pd.read_csv(ROOT / "reports" / "final_test.csv").set_index("model")
    return {
        "season": f"{CURRENT_SEASON}/{(CURRENT_SEASON + 1) % 100:02d}",
        "upcoming": upcoming, "scored": scored, "live": live_scores(saved, matches),
        "test": {"season": f"{TEST_SEASON}/{(TEST_SEASON + 1) % 100:02d}",
                 "matches": int(test["matches"].iloc[0]), "scores": score_list(test)},
        "outlook": outlook_lines(), "backtest": backtest_lines(),
    }


def render(data: dict) -> str:
    # "<" is escaped so no text in the data can end the script tag early
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", text)


def main() -> None:
    data = page_data()
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(render(data), encoding="utf-8", newline="\n")
    print(f"{len(data['upcoming'])} matches waiting, {len(data['scored'])} scored, outlook after "
          f"{data['outlook']['matches_played']} matches.\nSaved {PAGE}")


if __name__ == "__main__":
    main()
