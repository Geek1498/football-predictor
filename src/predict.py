"""Predict upcoming Premier League matches with the frozen model, before kickoff.

Run:  python src/load.py      (first, so ratings and form are up to date)
      python src/predict.py
Out:  predictions/2026-27.csv, one line per match, only ever added to

      python src/predict.py --dry-run               (print, save nothing)
      python src/predict.py --fixtures my_file.csv  (a hand-filled list, needing
                                 Div,Date,Time,HomeTeam,AwayTeam; UK times)

A prediction only counts if it was made before the match, so this refuses any
match that has kicked off and never changes a line already saved.
"""
import argparse
import subprocess
from pathlib import Path

import pandas as pd
import requests

from baseline import CLASSES, TEST_SEASON, bookmaker
from config import CHOSEN_CONFIG
from features import add_features, feature_names
from load import CURRENT_SEASON, RAW, ROOT, read_raw
from train import load_matches, make_logistic, training_rows

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
SAVED = ROOT / "predictions" / f"{CURRENT_SEASON}-{(CURRENT_SEASON + 1) % 100:02d}.csv"
UK, LOCAL = "Europe/London", "Africa/Harare"
KEY = ["season", "date", "home", "away"]  # the date lets a postponed match be predicted again
MODEL_FILES = ["src/config.py", "src/features.py", "src/train.py"]


# --- Fixtures ---

def download_fixtures() -> Path:
    path = RAW / "fixtures.csv"
    response = requests.get(FIXTURES_URL, timeout=30)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def read_fixtures(path: Path, clubs: set) -> pd.DataFrame:
    """Premier League rows, in kickoff order. `clubs` are this season's names.

    An unknown name stops everything: add_elo would treat a misspelt club as
    brand new, start it at 1500 and give a believable but wrong prediction."""
    raw = read_raw(path)
    raw = raw[raw["Div"] == "E0"].reindex(
        columns=["Date", "Time", "HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"])
    raw.columns = ["date", "time", "home", "away", "odds_h", "odds_d", "odds_a"]
    raw["home"], raw["away"] = raw["home"].str.strip(), raw["away"].str.strip()
    unknown = (set(raw["home"]) | set(raw["away"])) - clubs
    if unknown:
        raise ValueError(f"unknown club names in the fixtures: {sorted(map(str, unknown))}")

    # The file gives UK clock times. Attaching the UK time zone (which knows about
    # summer time) and converting to UTC makes them safe to compare on any PC.
    clock = pd.to_datetime(raw["date"] + " " + raw["time"], dayfirst=True, format="mixed")
    raw["kickoff"] = clock.dt.tz_localize(UK).dt.tz_convert("UTC")
    raw["date"] = pd.to_datetime(raw["date"], dayfirst=True, format="mixed")
    raw.insert(0, "season", CURRENT_SEASON)
    return raw.drop(columns="time").sort_values(["kickoff", "home"]).reset_index(drop=True)


def awaiting_result(saved: pd.DataFrame, matches: pd.DataFrame, now: pd.Timestamp) -> set:
    """Clubs with a predicted match that has kicked off but has no result yet.

    Their Elo and form are out of date until it arrives. The fixture list can't
    tell us: it drops old matches. After 4 days we assume the match was postponed,
    so it stops holding the clubs up."""
    if saved.empty:
        return set()
    played = set(matches.loc[matches["season"] == CURRENT_SEASON, ["home", "away"]]
                 .itertuples(index=False, name=None))
    kickoff = pd.to_datetime(saved["kickoff_uk"], utc=True)
    recent = saved[(kickoff <= now) & (kickoff > now - pd.Timedelta(days=4))]
    return {club for pair in zip(recent["home"], recent["away"]) if pair not in played for club in pair}


def choose(fixtures: pd.DataFrame, matches: pd.DataFrame, saved: pd.DataFrame,
           now: pd.Timestamp) -> tuple[pd.DataFrame, list]:
    """Split fixtures into those we may predict now and those we skip, with reasons."""
    played = set(matches.loc[matches["season"] == CURRENT_SEASON, ["home", "away"]]
                 .itertuples(index=False, name=None))
    done = {(s, str(d)[:10], h, a) for s, d, h, a in saved[KEY].itertuples(index=False, name=None)}
    # Clubs with an earlier match whose result we don't have. More are added below.
    waiting = awaiting_result(saved, matches, now)
    keep, skipped = [], []
    for i, f in fixtures.iterrows():
        clubs = {f["home"], f["away"]}
        if (f["home"], f["away"]) in played:
            reason = "result already in the data"
            clubs = set()  # so it holds nothing up
        elif pd.isna(f["kickoff"]):
            reason = "no kickoff time given"
        elif f["kickoff"] <= now:
            reason = "already kicked off, and its result is not in the data yet"
        elif clubs & waiting:
            reason = f"{' and '.join(sorted(clubs & waiting))} still waiting on an earlier result"
        elif (f["season"], str(f["date"])[:10], f["home"], f["away"]) in done:
            reason = "already predicted"
        else:
            reason = None
            keep.append(i)
        waiting |= clubs
        if reason:
            skipped.append((f"{f['home']} v {f['away']}", reason))
    return fixtures.loc[keep], skipped


# --- Model ---

def upcoming_features(matches: pd.DataFrame, fixture: pd.Series) -> pd.DataFrame:
    """The model's inputs for one match that has not been played.

    Uses add_features, the same code as training: put the fixture after every
    earlier match and read off its row. add_elo needs some result to run, so it
    gets a draw as a placeholder. Features are recorded before a match's own
    result is used, so the placeholder cannot affect them (there is a test)."""
    history = matches[matches["date"] < fixture["date"]]
    row = pd.DataFrame([{**fixture[KEY], "result": "D"}])
    table = pd.concat([history, row], ignore_index=True)
    return add_features(table, CHOSEN_CONFIG)[feature_names(CHOSEN_CONFIG)].tail(1)


def frozen_model(matches: pd.DataFrame):
    """Fit the frozen model on 2007/08-2024/25, exactly as final_test.py did.

    Then prove it is the same model: it must give the same 2025/26 probabilities
    that were saved when it was tested. Nothing is scored here."""
    names = feature_names(CHOSEN_CONFIG)
    df = add_features(matches[matches["season"] <= TEST_SEASON], CHOSEN_CONFIG)
    train = training_rows(df, before=TEST_SEASON)
    model = make_logistic().fit(train[names], train["result"])

    tested = pd.read_csv(ROOT / "reports" / "final_predictions.csv")
    rows = df[df["season"] == TEST_SEASON]
    probs = pd.DataFrame(model.predict_proba(rows[names]), columns=model.classes_)[CLASSES]
    same = (len(rows) == len(tested) and (rows["home"].to_numpy() == tested["home"]).all()
            and ((probs - tested[CLASSES]).abs() < 0.0001).all().all())
    if not same:
        raise RuntimeError("this is not the frozen model: it no longer matches final_predictions.csv")
    return model


def model_commit() -> str:
    """Last commit that touched the model, so each prediction can be traced to its code."""
    def git(*args):
        return subprocess.run(["git", *args, "--", *MODEL_FILES], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    if git("status", "--porcelain"):
        raise RuntimeError(f"uncommitted changes in {MODEL_FILES}: commit or undo them first")
    return git("log", "-1", "--format=%h")


def predict(fixtures: pd.DataFrame, matches: pd.DataFrame, model, commit: str,
            now: pd.Timestamp) -> pd.DataFrame:
    """One output line per fixture. The odds are only copied across for comparison."""
    lines = []
    for _, f in fixtures.iterrows():
        gaps = upcoming_features(matches, f)
        probs = dict(zip(model.classes_, model.predict_proba(gaps)[0]))
        odds = f[["odds_h", "odds_d", "odds_a"]].astype(float)
        book = bookmaker(odds.to_frame().T).iloc[0]  # blank if there are no odds
        lines.append({
            "season": f["season"], "date": f["date"].date().isoformat(),
            "home": f["home"], "away": f["away"],
            "kickoff_uk": f["kickoff"].tz_convert(UK).isoformat(),
            "kickoff_harare": f["kickoff"].tz_convert(LOCAL).isoformat(),
            **{name: round(gaps[name].iloc[0], 3) for name in gaps},
            **{f"p_{c.lower()}": round(probs[c], 5) for c in "HDA"},
            "pick": max(probs, key=probs.get),
            **{f"book_{c.lower()}": round(book[c], 5) for c in "HDA"},
            "model_commit": commit,
            "data_as_of": matches["date"].max().date().isoformat(),
            "predicted_at_utc": now.isoformat(timespec="seconds"),
        })
    return pd.DataFrame(lines)


# --- Saving and warnings ---

def read_saved(path: Path = SAVED) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=KEY)


def append(lines: pd.DataFrame, path: Path = SAVED) -> None:
    """Add to the end of the file. Existing lines are never rewritten."""
    path.parent.mkdir(exist_ok=True)
    lines.to_csv(path, mode="a", header=not path.exists(), index=False, lineterminator="\n")


def warnings(matches: pd.DataFrame, saved: pd.DataFrame, now: pd.Timestamp) -> list:
    """Signs that results are missing, which would make ratings and form stale."""
    out = []
    season = matches[matches["season"] == CURRENT_SEASON]
    games = pd.concat([season["home"], season["away"]]).value_counts()
    behind = games[games < games.max()]
    if len(behind):
        out.append(f"clubs with fewer than {games.max()} matches in the data (postponed, or "
                   f"results missing): {behind.to_dict()}")
    if len(saved):
        played = set(season[["home", "away"]].itertuples(index=False, name=None))
        over = saved[pd.to_datetime(saved["kickoff_uk"], utc=True) + pd.Timedelta(hours=3) < now]
        missing = [f"{h} v {a}" for h, a in zip(over["home"], over["away"]) if (h, a) not in played]
        if missing:
            out.append("predicted earlier but no result in the data: " + ", ".join(missing))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, help="use this file instead of downloading")
    parser.add_argument("--dry-run", action="store_true", help="print without saving")
    args = parser.parse_args()

    commit = model_commit()
    matches, saved = load_matches(CURRENT_SEASON), read_saved()
    season = matches[matches["season"] == CURRENT_SEASON]
    fixtures = read_fixtures(args.fixtures or download_fixtures(),
                             clubs=set(season["home"]) | set(season["away"]))
    model = frozen_model(matches)

    now = pd.Timestamp.now(tz="UTC")
    print(f"Newest result in the data: {matches['date'].max():%Y-%m-%d}   Now: {now:%Y-%m-%d %H:%M} UTC")
    for text in warnings(matches, saved, now):
        print("WARNING:", text)
    keep, skipped = choose(fixtures, matches, saved, now)
    for name, reason in skipped:
        print(f"Skipped {name}: {reason}")
    if keep.empty:
        print("\nNothing to predict.")
        return

    lines = predict(keep, matches, model, commit, now)
    shown = lines.drop(columns=["season", "model_commit", "data_as_of", "predicted_at_utc"])
    print("\n" + shown.round(3).to_string(index=False))
    if args.dry_run:
        print("\nDry run: nothing saved.")
    else:
        append(lines)
        print(f"\nSaved {len(lines)} predictions to {SAVED}. Commit that file before kickoff.")


if __name__ == "__main__":
    main()
