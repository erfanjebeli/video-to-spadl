"""Assemble worker downloads when Colab secrets are unavailable."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from colab.stock import BASE, SOURCE, report


def combine(source, archives, output):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if revision != BASE:
        raise ValueError("Expected frozen results revision " + BASE)
    paths = sorted((source / SOURCE / "checkpoints").glob("chunk-*.json"))
    original = [json.loads(path.read_text()) for path in paths]
    assert len(paths) == 71
    updated = []
    for index, path in enumerate(paths):
        with ZipFile(archives[index % 3]) as archive:
            result = json.loads(archive.read(path.name))
        if result["chunk"] != original[index]["chunk"] or result["tracking_status"] not in ("ok", "no_detections"):
            raise ValueError(f"Invalid checkpoint {path.name}")
        updated.append(result)
    output.mkdir(exist_ok=True, parents=True)
    report(original, updated, pd.read_csv(source / "output/world-cup-2022-final-first-half-reference.csv"), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--wait-hours", type=float, default=0)
    options = parser.parse_args()
    files = [options.downloads / f"stock-worker-{i}.zip" for i in range(1, 4)]
    deadline = time.monotonic() + options.wait_hours * 3600
    while not all(path.exists() for path in files) and time.monotonic() < deadline:
        time.sleep(30)
    combine(options.source, files, options.output)

    if options.publish:
        from colab.stock import DEST, REPO
        from colab.github_results import GitHubResults
        import os
        os.environ["SPADL_GITHUB_TOKEN"] = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
        remote = GitHubResults(REPO, "argentina-france-2022", 1, "stock")
        remote.run_path = DEST
        for name in ("actions.csv", "comparison.csv", "summary.csv"):
            remote.save(options.output / name)
