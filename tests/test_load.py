import pandas as pd
import pytest

from load import check, clean, season_code


def raw(**changes):
    row = {"Date": "13/08/05", "HomeTeam": "Everton ", "AwayTeam": "Man United",
           "FTR": "A", "FTHG": 0, "FTAG": 2}
    return pd.DataFrame([row | changes])


def test_season_code():
    assert season_code(2005) == "0506"
    assert season_code(2026) == "2627"


@pytest.mark.parametrize("date", ["13/08/05", "13/08/2005"])
def test_both_date_styles(date):
    assert clean(raw(Date=date), 2005)["date"].iloc[0] == pd.Timestamp(2005, 8, 13)


def test_drops_blank_rows_and_trims_names():
    df = clean(pd.concat([raw(), pd.DataFrame([{"Date": None}])]), 2005)
    assert len(df) == 1
    assert df["home"].iloc[0] == "Everton"


def test_check_rejects_wrong_result():
    with pytest.raises(AssertionError, match="score"):
        check(clean(raw(FTR="H"), 2026))
