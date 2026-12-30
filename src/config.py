"""Model settings. A setting of 0 or False switches that feature off."""

# Where the experiments start from: plain Elo with textbook settings
START_CONFIG = {
    "k": 20,               # how far one result moves a rating
    "home_advantage": 60,  # rating points, used when updating ratings
    "summer_reset": 0,     # share of the gap to 1500 closed each summer
    "goal_margin": 0,      # how much more a big win moves a rating than a 1-0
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
    "goal_margin": 0,  # added later, switched off: ratings are the same as before
    "form_window": 10,
    "shots_window": 10,
    "rest": False,
}

# FROZEN before 2025/26 was scored. Do not change anything here because of that result.
#   Model:     logistic regression (train.make_logistic), no recalibration
#   Features:  elo_diff, form_diff and sot_diff, built with CHOSEN_CONFIG above
#   Training:  refit on 2007/08 to 2024/25 (2005/06 and 2006/07 only warm up ratings)
#   Rejected:  rest days, XGBoost, temperature recalibration
#   Never used: bookmaker odds as a feature; any 2026/27 match
