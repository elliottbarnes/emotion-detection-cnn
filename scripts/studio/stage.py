"""Keep local build outputs outside the public checkout."""
import argparse
from pathlib import Path


def stage():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path, help="External working directory")
    path = parser.parse_args().stage.resolve()
    repo = Path(__file__).resolve().parents[2]
    if path == repo or repo in path.parents:
        parser.error("Choose a staging directory outside the repository")
    path.mkdir(parents=True, exist_ok=True)
    return path
