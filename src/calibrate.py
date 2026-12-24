"""Are the probabilities honest? When the model says 60%, does it happen 60%?

Run:  python src/calibrate.py
Out:  reports/calibration.csv and reports/calibration.png

Every probability here is out-of-fold: it comes from a model that never saw the
season it is predicting.
"""
import matplotlib
matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from baseline import CLASSES, TUNE_SEASON
from config import CHOSEN_CONFIG
from experiments import REPORT
from features import add_features, feature_names
from train import load_matches
from validate import FOLDS, metrics, predict_logistic, rolling

NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}
FIRST_HISTORY = 2010  # extra early folds, used only to learn a recalibration
INK, MUTED, BLUE = "#191919", "#666666", "#257de0"


def table(y: pd.Series, probs: pd.DataFrame) -> pd.DataFrame:
    """Group predictions into 10-point bands: average predicted against actual."""
    rows = []
    for c in CLASSES:
        band = (probs[c] * 10).astype(int).clip(upper=9)
        for b, group in probs[c].groupby(band):
            happened = (y.loc[group.index] == c).mean()
            rows.append({"outcome": c, "band": f"{b * 10}-{b * 10 + 10}%", "matches": len(group),
                         "predicted": group.mean(), "actual": happened,
                         # rough 95% range from luck alone if the model is right
                         "luck": 1.96 * np.sqrt(group.mean() * (1 - group.mean()) / len(group))})
    return pd.DataFrame(rows)


def gap(t: pd.DataFrame) -> pd.Series:
    """Average distance between predicted and actual, weighted by matches."""
    miss = (t["predicted"] - t["actual"]).abs() * t["matches"]
    return miss.groupby(t["outcome"]).sum() / t["matches"].groupby(t["outcome"]).sum()


def soften(probs: pd.DataFrame, power: float) -> pd.DataFrame:
    """Recalibration with one number: below 1 makes predictions more cautious,
    above 1 makes them bolder, 1 leaves them alone (temperature scaling)."""
    p = probs ** power
    return p.div(p.sum(axis=1), axis=0)


def recalibrate(y: pd.Series, probs: pd.DataFrame, seasons: pd.Series) -> tuple[pd.DataFrame, dict]:
    """For each fold, learn the power from the folds before it, then apply it."""
    out, powers = [], {}
    for season in FOLDS:
        past, now = seasons < season, seasons == season
        powers[season] = minimize_scalar(
            lambda p: metrics(y[past], soften(probs[past], p))["log_loss"],
            bounds=(0.5, 2), method="bounded").x
        out.append(soften(probs[now], powers[season]))
    return pd.concat(out), powers


def draw(tables: dict, path) -> None:
    fig, axes = plt.subplots(len(tables), 3, figsize=(10, 7.2), sharex=True, sharey=True,
                             facecolor="#ffffff", layout="constrained")
    for row, (title, t) in zip(axes, tables.items()):
        for ax, c in zip(row, ["H", "D", "A"]):
            part = t[(t["outcome"] == c) & (t["matches"] >= 20)]  # tiny bands are all noise
            ax.set_facecolor("#ffffff")
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", zorder=1)
            ax.errorbar(part["predicted"], part["actual"], yerr=part["luck"], fmt="o-",
                        color=BLUE, lw=2, ms=7, elinewidth=1, zorder=2)
            ax.set_title(f"{NAMES[c]}, {title}", fontsize=10, color=INK, loc="left")
            ax.grid(color="#e7e7e7", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set(xlim=(0, 1), ylim=(0, 1))
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0][0].annotate("dashed = perfect", (0.62, 0.52), fontsize=8, color="#666666")
    fig.supxlabel("Predicted chance", fontsize=10, color=INK)
    fig.supylabel("How often it happened", fontsize=10, color=INK)
    fig.suptitle("Predicted against actual results (bars: 95% range from luck, "
                 "bands under 20 matches hidden)", fontsize=11, color=INK)
    fig.savefig(path, dpi=150)


def main() -> None:
    df = add_features(load_matches(), CHOSEN_CONFIG)
    names = feature_names(CHOSEN_CONFIG)

    def predict(train, rows):
        return predict_logistic(train, rows, names)

    y = df["result"]
    _, history = rolling(df, predict, range(FIRST_HISTORY, FOLDS[-1] + 1))
    seasons = df["season"].loc[history.index]
    oof = history[seasons.isin(FOLDS)]
    _, tune = rolling(df, predict, [TUNE_SEASON])

    tables = {"rolling": table(y[oof.index], oof), "2024/25": table(y[tune.index], tune)}
    report = pd.concat(tables, names=["sample"]).reset_index(level=0)
    report.round(4).to_csv(REPORT.with_name("calibration.csv"), index=False)
    draw(tables, REPORT.with_name("calibration.png"))
    print(report.round(3).to_string(index=False))
    print("\nAverage gap between predicted and actual:")
    print(pd.DataFrame({n: gap(t) for n, t in tables.items()}).round(3).to_string())

    fixed, powers = recalibrate(y[history.index], history, seasons)
    folds = seasons[oof.index]
    before, after = [pd.Series({s: metrics(y[p.index][folds == s], p[folds == s])["log_loss"]
                                for s in FOLDS}) for p in (oof, fixed)]
    print(f"\nRecalibration: rolling log loss {before.mean():.5f} -> {after.mean():.5f}, "
          f"better in {(after < before).sum()} of {len(FOLDS)} seasons")
    print("Powers learned:", {s: round(float(p), 3) for s, p in powers.items()})

    # Log it with the other experiments (replacing the row from any earlier run)
    log = pd.read_csv(REPORT)
    log = log[log["step"] != "recalibration"]
    accuracy = np.mean([metrics(y[fixed.index][folds == s], fixed[folds == s])["accuracy"]
                        for s in FOLDS])
    log.loc[len(log)] = ["recalibration", "temperature", round(after.mean(), 5),
                         round(after.mean() - before.mean(), 5), int((after < before).sum()),
                         round(accuracy, 4), after.mean() < before.mean(), str(CHOSEN_CONFIG)]
    log.to_csv(REPORT, index=False)


if __name__ == "__main__":
    main()
