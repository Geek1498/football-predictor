"""Would the season simulator have been right in past seasons?

Run:  python src/backtest_simulator.py
Out:  reports/simulator_backtest.csv, one line per club per season

Go back to the same point in each season from 2016/17 to 2023/24, simulate the
rest and compare with what happened. The model is refitted on earlier seasons
only, so it never sees the season being simulated. 2025/26 is not used.

"Coin-flip" is the baseline: the same simulation from the same table, but every
match gets the average home, draw and away chances. Beating it shows that knowing
who is strong adds something to knowing who has the points.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from config import CHOSEN_CONFIG
from features import add_features, feature_names
from load import ROOT
from simulate import OUTCOMES, current_table, play_out, remaining_matches, simulate, summarise
from train import load_matches, make_logistic, training_rows
from validate import FOLDS

PLAYED = 170  # 17 matches each, where 2026/27 was when this was written
REPORT = ROOT / "reports" / "simulator_backtest.csv"
EVENTS = {"p_title": lambda place: place == 1, "p_top4": lambda place: place <= 4,
          "p_relegated": lambda place: place >= 18}


def backtest(df: pd.DataFrame, year: int) -> pd.DataFrame:
    season = df[df["season"] == year]
    cut = season["date"].iloc[PLAYED]  # everything before this day has been played
    known = df[df["date"] < cut]
    earlier = training_rows(df, before=year)
    names = feature_names(CHOSEN_CONFIG)
    train = training_rows(add_features(known, CHOSEN_CONFIG), before=year)
    model = make_logistic().fit(train[names], train["result"])

    ours = simulate(known, model, earlier).set_index("club")
    so_far = known[known["season"] == year]
    table, left = current_table(so_far), remaining_matches(so_far)
    rates = earlier["result"].value_counts(normalize=True)[OUTCOMES].to_numpy()
    flip = summarise(table, *play_out(table, left, np.tile(rates, (len(left), 1)), earlier))
    flip = flip.set_index("club")

    final = current_table(season)
    out = ours.join(flip[[*EVENTS, "points_avg", "points_low", "points_high"]].add_suffix("_flip"))
    out["final_position"] = pd.Series(range(1, 21), index=final.index)
    out["final_points"] = final["points"]
    out.insert(0, "season", year)
    return out.reset_index()


def main() -> None:
    df = load_matches()
    # The seasons don't depend on each other, so work on a few at the same time
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        rows = pd.concat(pool.map(partial(backtest, df), FOLDS), ignore_index=True)
    rows.to_csv(REPORT, index=False, lineterminator="\n")

    print(f"{len(rows)} clubs over {len(FOLDS)} seasons, from about {PLAYED} matches in.\n")
    print("Average squared miss (Brier score, lower is better):")
    lines = {}
    for name, happened in EVENTS.items():
        y = happened(rows["final_position"])
        lines[name] = {"simulator": ((rows[name] - y) ** 2).mean(),
                       "coin-flip": ((rows[name + "_flip"] - y) ** 2).mean()}
    print(pd.DataFrame(lines).T.round(4).to_string())

    for label, end in (("simulator", ""), ("coin-flip", "_flip")):
        miss = rows["final_points"] - rows["points_avg" + end]
        inside = rows["final_points"].between(rows["points_low" + end], rows["points_high" + end])
        print(f"\n{label}: final points were {miss.abs().mean():.1f} away on average, and inside "
              f"the 80% range for {inside.mean():.0%} of clubs")

    print("\nWhen it said this, how often did it happen? (all three events together)")
    said = pd.concat([rows[n] for n in EVENTS])
    was = pd.concat([f(rows["final_position"]) for f in EVENTS.values()])
    band = pd.cut(said, [-0.001, 0.02, 0.1, 0.3, 0.7, 0.9, 0.98, 1])
    print(pd.DataFrame({"said": said, "happened": was}).groupby(band, observed=True)
          .agg(clubs=("said", "size"), said=("said", "mean"), happened=("happened", "mean"))
          .round(3).to_string())


if __name__ == "__main__":
    main()
