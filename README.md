# Football predictor

Before kickoff, what are the chances of a home win, draw or away win in a Premier League match?

## Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python src\load.py
.\.venv\Scripts\python src\baseline.py
```

## Files

- `src/load.py`: downloads and cleans results from football-data.co.uk
- `src/baseline.py`: the scores to beat
- `src/features.py`: pre-match features (`add_elo` is still to be written)
- `tests/`: run with `.\.venv\Scripts\python -m pytest`

## Rules

- Features only use matches played before the one being predicted.
- Train on seasons up to 2023/24 and tune on 2024/25. Only use 2025/26 at the end.
