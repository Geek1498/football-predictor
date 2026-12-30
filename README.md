# Football predictor

Before kickoff, what are the chances of a home win, draw or away win in a Premier League match?

## Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python src\load.py
.\.venv\Scripts\python src\baseline.py
```

Then, in this order:

```powershell
.\.venv\Scripts\python src\validate.py      # plain Elo model against both baselines
.\.venv\Scripts\python src\experiments.py   # one change at a time, then XGBoost
.\.venv\Scripts\python src\calibrate.py     # calibration table and chart (after experiments.py)
.\.venv\Scripts\python src\final_test.py    # 2025/26: already scored, so it refuses to rerun
```

## Each round

GitHub Actions does this by itself at 06:17 and 16:17 UK time (`.github/workflows/update.yml`):
it runs `src/update.py`, commits any new predictions and page, and Cloudflare publishes the
page. GitHub emails you if a run fails. Run `git pull` before working on the PC, because
the newest predictions are made on GitHub.

- **Run it now:** Actions tab, Update predictions, Run workflow.
- **Try it on the PC:** `.\.venv\Scripts\python src\update.py`, or one script at a time in
  the order listed there. Don't commit the result: let the workflow be the only one that
  writes predictions, so the two can't clash.
- **Undo a bad page:** in Cloudflare, open the Worker's Deployments and roll back. Then
  revert the commit on GitHub, or the next update publishes it again.
- **Each August:** set `CURRENT_SEASON` in `src/load.py`, then check the workflow is still
  enabled. GitHub switches schedules off after 60 days without activity in the repo.

Fixtures and Bet365 odds come from football-data.co.uk. The odds are only there to
compare with. `predict.py` skips matches that have kicked off, and any club still
waiting on an earlier result (for up to 4 days, after which it counts as postponed). It never changes a saved line, so running it twice is safe.
Add `--dry-run` to look without saving. If the fixture list is ever missing, fill in a
CSV with `Div,Date,Time,HomeTeam,AwayTeam` (Div is `E0`, dates are `dd/mm/yyyy`, times are
UK time) and pass it with `--fixtures`.

The model stays frozen all season. Don't tune it on these scores.

## Files

- `src/load.py`: downloads and cleans results from football-data.co.uk
- `src/baseline.py`: the scores to beat
- `src/features.py`: pre-match features (Elo, form, shots on target, rest days)
- `src/train.py`: the logistic regression, and which seasons it may learn from
- `src/validate.py`: rolling validation, 2016/17 to 2023/24
- `src/config.py`: the starting settings and the frozen, chosen ones
- `src/experiments.py`: tries each change and logs it, kept or not
- `src/boosting.py`: the XGBoost comparison
- `src/try_goal_margin.py`: tests whether bigger wins should move Elo further
- `src/calibrate.py`: checks predicted chances against what happened
- `src/final_test.py`: the one-time 2025/26 score
- `src/predict.py`: predicts upcoming matches with the frozen model, before kickoff
- `src/score_predictions.py`: scores those saved predictions once results are in
- `src/simulate.py`: plays out the rest of the season 10,000 times
- `src/backtest_simulator.py`: checks the simulator on eight past seasons
- `src/build_page.py`: puts the saved numbers, and why the model leans each way, into `src/page_template.html`
- `src/update.py`: runs a whole round's update, in order
- `.github/workflows/update.yml`: the schedule that runs it on GitHub
- `requirements-update.txt`: the exact versions the schedule uses
- `wrangler.jsonc`: tells Cloudflare to serve the `docs` folder
- `docs/index.html`: the page, with This round, Track record and Season outlook views
- `docs/page-process.bpmn`: how the page is updated and read (open it at demo.bpmn.io)
- `predictions/`: every saved prediction and season outlook, only ever added to
- `reports/`: experiment log, calibration chart and final scores
- `tests/`: run with `.\.venv\Scripts\python -m pytest`

## Rules

- Features only use matches played before the one being predicted.
- Train on seasons up to 2023/24 and tune on 2024/25. Only use 2025/26 at the end.

## Results

The chosen model is logistic regression on three home-minus-away gaps: Elo rating,
points per match over the last 10 matches, and shots-on-target margin over the last 10.

Log loss (lower is better):

| | Rolling, 2016/17-2023/24 | 2024/25 | 2025/26 (final test) |
|---|---|---|---|
| Base rates | 1.0622 | 1.0836 | 1.0820 |
| Plain Elo | 0.9627 | 0.9912 | not scored |
| **Chosen model** | **0.9579** | **0.9929** | **1.0186** |
| Bookmaker | 0.9422 | 0.9708 | 1.0185 |

Accuracy:

| | Rolling, 2016/17-2023/24 | 2024/25 | 2025/26 (final test) |
|---|---|---|---|
| Base rates | 45.4% | 40.8% | 42.6% |
| Plain Elo | 55.5% | 52.1% | not scored |
| **Chosen model** | **55.6%** | **51.1%** | **48.7%** |
| Bookmaker | 56.4% | 54.2% | 48.9% |

How to read this:

- The model beats the base rates everywhere. It matched the bookmaker on 2025/26, but
  the bookmaker was clearly ahead in the 8 rolling seasons and in 2024/25, so one level
  season does not show the model is as good.
- 2025/26 was hard to predict. It was the bookmaker's worst season of the 10 scored
  here, and the model's second worst after 2020/21.
- Shots on target was the only change that clearly helped (better in 8 of 8 seasons).
  The new K, home advantage, summer reset and form settings each gained 0.00015 or
  less, which could be luck. Rest days, XGBoost and recalibration were rejected.
- On 2024/25 the chosen model was slightly worse than plain Elo. It was kept because
  the rule, set in advance, was to choose on the rolling average only.
- The model never makes a draw its top pick: draws almost never get above 30%.

![Calibration](reports/calibration.png)

### Tested since: goal margin in Elo (passed, not live)

In the live model a 4-0 win moves Elo exactly as much as a 1-0. `goal_margin` changes that:
the move is multiplied by `margin ** goal_margin`, so at 0.5 a 4-0 counts double.

| Rolling, 2016/17-2023/24 | Log loss | Seasons improved |
|---|---|---|
| Live model (K 15, goal margin off) | 0.9579 | |
| K 20 alone | 0.9577 | 4 of 8 |
| **Goal margin 0.5 with K 20** | **0.9568** | **6 of 8** |

- It passed the rule set before the test: a lower average, and at least 5 of 8 seasons better.
- The gain is small (0.0011) and could still be luck: resampling the 3,040 matches gives a
  range from 0.0030 better to 0.0008 worse. It was also the best of 12 settings tried, which
  flatters it a little.
- Checked once afterwards on 2024/25: 0.9914, against 0.9929 for the live model.
- It is off in `CHOSEN_CONFIG`, so live predictions are unchanged. Only new matches,
  predicted before kickoff, can show whether the gain is real.

## Season outlook

`simulate.py` takes today's table, asks the frozen model about every match left, and plays
out the season 10,000 times. It keeps one line per club and throws the runs away.

I checked it by going back to about 170 matches into each season from 2016/17 to 2023/24
(`reports/simulator_backtest.csv`). "Coin-flip" gives every match the average chances.

| | Simulator | Coin-flip |
|---|---|---|
| Title, average squared miss | **0.014** | 0.027 |
| Top four | **0.043** | 0.057 |
| Relegation | **0.060** | 0.070 |
| Final points, average miss | **5.0** | 8.6 |
| Final points inside the 80% range | **72%** | 54% |

- The points ranges are a bit too narrow: they should hold 80% of clubs and held 72%.
  One likely reason is that every club keeps today's strength until May.
- Clubs level on points are split by goal difference, then goals. The model has no scores,
  so each run borrows the score of a random past match that ended the same way.
- Points deductions are not in the data.
