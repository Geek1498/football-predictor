"""Model settings. A setting of 0 or False switches that feature off."""

# Where the experiments start from: plain Elo with textbook settings
START_CONFIG = {
    "k": 20,               # how far one result moves a rating
    "home_advantage": 60,  # rating points, used when updating ratings
    "summer_reset": 0,     # share of the gap to 1500 closed each summer
    "form_window": 0,      # matches in the recent form average
    "shots_window": 0,     # matches in the shots-on-target average
    "rest": False,         # use days since the last league match
}

# Chosen by experiments.py on the rolling folds. Only shots_window made a clear
# difference (better in all 8 seasons). The other changes from START_CONFIG each
# gained 0.00015 or less, which is small enough to be luck.
CHOSEN_CONFIG = {
    "k": 15,
    "home_advantage": 20,
    "summer_reset": 0.1,
    "form_window": 10,
    "shots_window": 10,
    "rest": False,
}
