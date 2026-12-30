"""Do a whole round's update: results, scores, predictions, outlook and page.

Run:  python src/update.py

This is the "Each round" list from the README as one command. GitHub Actions runs
it on a schedule (.github/workflows/update.yml). It is safe to run twice: saved
predictions are never changed, and with no new results nothing changes at all.
"""
import subprocess
import sys
from pathlib import Path

STEPS = [
    "load.py",               # latest results
    "score_predictions.py",  # how earlier predictions did
    "predict.py",            # save predictions for the next matches
    "simulate.py",           # season outlook
    "build_page.py",         # docs/index.html
]


def main() -> None:
    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        # check=True stops here if a step fails, so a half-finished update is never published
        subprocess.run([sys.executable, str(Path(__file__).with_name(step))], check=True)


if __name__ == "__main__":
    main()
