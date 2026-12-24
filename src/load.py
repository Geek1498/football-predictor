"""Download Premier League results and clean them into one table.

Run:  python src/load.py
Out:  data/raw/<season>.csv (cached downloads) and data/matches.csv
"""
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
FIRST_SEASON = 2005  # 2005/06
CURRENT_SEASON = 2026  # 2026/27: still being played. Bump this each summer.

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MATCHES = ROOT / "data" / "matches.csv"

# source column -> our name
COLUMNS = {
    "Date": "date",
    "HomeTeam": "home",
    "AwayTeam": "away",
    "FTR": "result",  # H, D or A
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "HST": "home_sot",  # shots on target
    "AST": "away_sot",
    "HC": "home_corners",
    "AC": "away_corners",
    "B365H": "odds_h",  # Bet365 decimal odds
    "B365D": "odds_d",
    "B365A": "odds_a",
}
REQUIRED = ["date", "home", "away", "result", "home_goals", "away_goals"]


def season_code(year: int) -> str:
    """2005 -> '0506'"""
    return f"{year % 100:02d}{(year + 1) % 100:02d}"


def download(year: int) -> Path:
    """Fetch one season. Finished seasons are cached, the current one is refreshed."""
    path = RAW / f"{season_code(year)}.csv"
    if path.exists() and year != CURRENT_SEASON:
        return path
    response = requests.get(URL.format(code=season_code(year)), timeout=30)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


def read_raw(path: Path) -> pd.DataFrame:
    """Files vary in encoding across the years."""
    data = path.read_bytes()
    try:
        return pd.read_csv(BytesIO(data), encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(BytesIO(data), encoding="latin-1")


def clean(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    # reindex adds any missing column as blank instead of crashing
    df = raw.reindex(columns=list(COLUMNS)).rename(columns=COLUMNS)
    df = df.dropna(subset=["home", "away", "result"])  # blank trailing rows
    # Dates are dd/mm/yy in some files and dd/mm/yyyy in others
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed")
    df["home"] = df["home"].str.strip()
    df["away"] = df["away"].str.strip()
    df.insert(0, "season", year)  # year the season starts in
    return df


def check(df: pd.DataFrame) -> None:
    """Fail loudly on bad data rather than training on it."""
    assert df[REQUIRED].notna().all().all(), "missing values in required columns"
    assert df["result"].isin(["H", "D", "A"]).all(), "unexpected result code"
    assert not df.duplicated(["season", "home", "away"]).any(), "duplicate matches"
    goal_diff = df["home_goals"] - df["away_goals"]
    expected = goal_diff.map(lambda d: "H" if d > 0 else "A" if d < 0 else "D")
    assert (expected == df["result"]).all(), "result does not match the score"
    counts = df[df["season"] < CURRENT_SEASON].groupby("season").size()
    assert (counts == 380).all(), f"finished season without 380 matches:\n{counts}"


def main() -> None:
    frames = []
    for year in range(FIRST_SEASON, CURRENT_SEASON + 1):
        frames.append(clean(read_raw(download(year)), year))
        print(f"{year}/{(year + 1) % 100:02d}: {len(frames[-1])} matches")
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["date", "home"]).reset_index(drop=True)
    check(df)
    df.to_csv(MATCHES, index=False)
    print(f"\nSaved {len(df)} matches to {MATCHES}")


if __name__ == "__main__":
    main()
