"""Does counting the goal margin in Elo help? Tested on top of the chosen model.

Run:  python src/try_goal_margin.py
Out:  adds rows to reports/experiments.csv (replacing any from an earlier run)

The rule, set before running: keep it only if the average log loss over the 8
rolling seasons drops AND at least 5 of the 8 seasons improve. 2024/25 and
2025/26 are not loaded.

Bigger wins counting for more also makes ratings move faster overall, much like
a higher K. So K is tried again alongside it, and also with goal margin off. If
a new K alone did just as well, the goals would not deserve the credit.
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from baseline import TRAIN_UNTIL
from config import CHOSEN_CONFIG
from experiments import REPORT, evaluate, log_row
from train import load_matches
from validate import FOLDS

STEP = "goal_margin"
STRENGTHS = [0, 0.25, 0.5, 0.75, 1]
KS = [10, 15, 20]
MOST = len(FOLDS) // 2 + 1  # 5 of 8


def score(config: dict) -> pd.DataFrame:
    return evaluate(load_matches(TRAIN_UNTIL), config)


def main() -> None:
    trials = [CHOSEN_CONFIG | {"goal_margin": s, "k": k} for s in STRENGTHS for k in KS]
    with ProcessPoolExecutor(max_workers=3) as pool:  # leaves a core free
        results = list(pool.map(score, trials))
    best = results[trials.index(CHOSEN_CONFIG)]

    log = [log_row(STEP, f"{c['goal_margin']} with k {c['k']}", r, best, c)
           for c, r in zip(trials, results) if c != CHOSEN_CONFIG]
    candidates = [(row["log_loss"], i) for i, row in enumerate(log)
                  if "'goal_margin': 0," not in row["config"]]
    winner = log[min(candidates)[1]]
    winner["kept"] = winner["change"] < 0 and winner["folds_improved"] >= MOST

    report = pd.read_csv(REPORT)
    report = pd.concat([report[report["step"] != STEP], pd.DataFrame(log)])
    report.to_csv(REPORT, index=False)

    print(f"Now, without goal margin: {best['log_loss'].mean():.5f}\n")
    print(pd.DataFrame(log).drop(columns=["step", "config"]).to_string(index=False))
    scores = results[[str(c) for c in trials].index(winner["config"])]
    print(f"\nBest with goal margin: {winner['setting']}. "
          f"{'Passes' if winner['kept'] else 'Fails'} the rule.\nLog loss by season:")
    print(pd.DataFrame({"now": best["log_loss"], "goal margin": scores["log_loss"],
                        "change": scores["log_loss"] - best["log_loss"]}).round(4).to_string())


if __name__ == "__main__":
    main()
