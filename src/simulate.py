"""Play out the rest of the season thousands of times: who wins it, who goes down?

Run:  python src/load.py       (first, so the table is up to date)
      python src/simulate.py
Out:  predictions/2026-27-outlook.csv, 20 lines per update, only ever added to

      python src/simulate.py --dry-run   (print, save nothing)

This is Monte Carlo simulation. The frozen model gives each remaining match a
home, draw and away chance. One run draws a result for every match and works out
the final table. Do that 10,000 times, and "relegated in 2,300 runs" means 23%.

It only reads from the model: nothing here changes it or the saved predictions.

Two simplifications to know about:
  - Every club keeps today's strength until May. No injuries, signings or runs
    of form. backtest_simulator.py measures how much that matters.
  - The model gives results, not scores, but clubs level on points are split by
    goal difference. So each run borrows the score of a random past match that
    ended the same way (a home win gets a real home-win score).
"""
import argparse
from itertools import permutations

import numpy as np
import pandas as pd

from baseline import TEST_SEASON
from config import CHOSEN_CONFIG
from features import feature_names
from load import CURRENT_SEASON, ROOT
from predict import append, frozen_model, model_commit, upcoming_features
from train import load_matches, training_rows

RUNS = 10_000
SEED = 2026  # same data in, same numbers out
OUTLOOK = ROOT / "predictions" / f"{CURRENT_SEASON}-{(CURRENT_SEASON + 1) % 100:02d}-outlook.csv"
OUTCOMES = ["H", "D", "A"]


def current_table(season: pd.DataFrame) -> pd.DataFrame:
    """Played, points, goal difference and goals so far, best club first.

    Built from results alone, so a points deduction would not be in it."""
    home = pd.DataFrame({"club": season["home"], "points": season["result"].map({"H": 3, "D": 1, "A": 0}),
                         "gf": season["home_goals"], "ga": season["away_goals"]})
    away = pd.DataFrame({"club": season["away"], "points": season["result"].map({"H": 0, "D": 1, "A": 3}),
                         "gf": season["away_goals"], "ga": season["home_goals"]})
    rows = pd.concat([home, away]).assign(played=1)
    table = rows.groupby("club")[["played", "points", "gf", "ga"]].sum().astype(int)
    table["gd"] = table["gf"] - table["ga"]
    return table.sort_values(["points", "gd", "gf"], ascending=False)[["played", "points", "gd", "gf"]]


def remaining_matches(season: pd.DataFrame) -> pd.DataFrame:
    """Every club hosts every other club once, so what is left is all the
    pairings minus those played. No fixture list needed."""
    clubs = sorted(set(season["home"]) | set(season["away"]))
    played = set(season[["home", "away"]].itertuples(index=False, name=None))
    left = [pair for pair in permutations(clubs, 2) if pair not in played]
    return pd.DataFrame(left, columns=["home", "away"])


def match_features(matches: pd.DataFrame, left: pd.DataFrame) -> pd.DataFrame:
    """The model's inputs for every remaining match, at today's strengths.

    Each input is a gap: home club's number minus away club's. So measure every
    club against one reference club, then (home gap) - (away gap) is the gap
    between those two. That takes 19 passes over the data instead of about 200,
    and still goes through the same code as training."""
    names = feature_names(CHOSEN_CONFIG)
    clubs = sorted(set(left["home"]) | set(left["away"]))
    if not clubs:
        return pd.DataFrame(columns=names, dtype=float)
    reference = clubs[0]
    tomorrow = matches["date"].max() + pd.Timedelta(days=1)
    gaps = {reference: np.zeros(len(names))}
    for club in clubs[1:]:
        fixture = pd.Series({"season": matches["season"].max(), "date": tomorrow,
                             "home": club, "away": reference})
        gaps[club] = upcoming_features(matches, fixture)[names].to_numpy()[0]
    gaps = pd.DataFrame(gaps, index=names).T
    return pd.DataFrame(gaps.loc[left["home"]].to_numpy() - gaps.loc[left["away"]].to_numpy(),
                        columns=names, index=left.index)


def play_out(table: pd.DataFrame, left: pd.DataFrame, probs: np.ndarray, past: pd.DataFrame,
             runs: int = RUNS, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Finish the season `runs` times.

    probs has one row per remaining match: home, draw and away chance.
    past is where the scores are borrowed from.
    Returns final positions (1 is top) and final points, both runs x clubs, with
    clubs in the order of `table`."""
    rng = np.random.default_rng(seed)
    column = {club: i for i, club in enumerate(table.index)}
    points, gd, goals = (np.tile(table[c].to_numpy(), (runs, 1)) for c in ("points", "gd", "gf"))
    scores = [past.loc[past["result"] == o, ["home_goals", "away_goals"]].to_numpy(dtype=int)
              for o in OUTCOMES]

    for home, away, (p_home, p_draw, _) in zip(left["home"], left["away"], probs):
        h, a = column[home], column[away]
        # One random number per run. Below p_home is a home win, the next p_draw
        # is a draw and the rest is an away win.
        draw = rng.random(runs)
        outcome = np.where(draw < p_home, 0, np.where(draw < p_home + p_draw, 1, 2))
        points[:, h] += np.array([3, 1, 0])[outcome]
        points[:, a] += np.array([0, 1, 3])[outcome]
        for o, pool in enumerate(scores):
            which = np.flatnonzero(outcome == o)
            score = pool[rng.integers(len(pool), size=len(which))]
            gd[which, h] += score[:, 0] - score[:, 1]
            gd[which, a] += score[:, 1] - score[:, 0]
            goals[which, h] += score[:, 0]
            goals[which, a] += score[:, 1]

    # Points, then goal difference, then goals scored. Head-to-head comes next in
    # the real rules, but ties that deep are rare, so a coin toss settles them.
    order = np.lexsort((rng.random(points.shape), -goals, -gd, -points), axis=1)
    positions = np.empty_like(order)
    np.put_along_axis(positions, order, np.arange(1, len(table) + 1)[None, :], axis=1)
    return positions, points


def summarise(table: pd.DataFrame, positions: np.ndarray, points: np.ndarray) -> pd.DataFrame:
    """One line per club. Only this is kept: the runs themselves are thrown away."""
    low, high = np.percentile(points, [10, 90], axis=0)
    out = table.rename(columns={"points": "points_now", "gd": "gd_now"}).drop(columns="gf")
    out.insert(0, "position_now", range(1, len(table) + 1))
    out["p_title"] = (positions == 1).mean(axis=0)
    out["p_top4"] = (positions <= 4).mean(axis=0)
    out["p_relegated"] = (positions > len(table) - 3).mean(axis=0)
    out["points_avg"] = points.mean(axis=0).round(1)
    out["points_low"], out["points_high"] = low.round().astype(int), high.round().astype(int)
    return out.reset_index(names="club")


def simulate(matches: pd.DataFrame, model, past: pd.DataFrame, runs: int = RUNS,
             seed: int = SEED) -> pd.DataFrame:
    """The whole job for the latest season in `matches`."""
    season = matches[matches["season"] == matches["season"].max()]
    table, left = current_table(season), remaining_matches(season)
    probs = np.empty((0, 3))
    if len(left):
        gaps = match_features(matches, left)
        probs = pd.DataFrame(model.predict_proba(gaps), columns=model.classes_)[OUTCOMES].to_numpy()
    return summarise(table, *play_out(table, left, probs, past, runs, seed))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print without saving")
    args = parser.parse_args()

    commit = model_commit()
    matches = load_matches(CURRENT_SEASON)
    season = matches[matches["season"] == CURRENT_SEASON]
    outlook = simulate(matches, frozen_model(matches), training_rows(matches, before=TEST_SEASON))

    print(f"{len(season)} matches played, {380 - len(season)} to go. Newest result: "
          f"{matches['date'].max():%Y-%m-%d}. {RUNS:,} runs.\n")
    shown = outlook.copy()
    for name in ("p_title", "p_top4", "p_relegated"):
        shown[name] = (shown[name] * 100).round(1).astype(str) + "%"
    print(shown.to_string(index=False))

    if args.dry_run:
        print("\nDry run: nothing saved.")
        return
    saved = pd.read_csv(OUTLOOK) if OUTLOOK.exists() else pd.DataFrame(columns=["matches_played"])
    if (saved["matches_played"] == len(season)).any():
        print("\nAlready saved for these results: nothing added.")
        return
    outlook.insert(0, "season", CURRENT_SEASON)
    outlook.insert(1, "matches_played", len(season))
    append(outlook.assign(runs=RUNS, model_commit=commit,
                          data_as_of=matches["date"].max().date().isoformat(),
                          simulated_at_utc=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")),
           OUTLOOK)
    print(f"\nSaved to {OUTLOOK}")


if __name__ == "__main__":
    main()
