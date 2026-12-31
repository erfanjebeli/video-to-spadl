"""Replay frozen event frames through the pinned upstream Eagle checkout."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from colab.combined_eval import score_rows
from colab.github_results import GitHubResults
from colab.half_report import Chunk, merge_chunks, process_chunk

REPO = "erfanjebeli/video-to-spadl"
BASE = "21fbdc6c531d99d960e4cb3ca75111686d516879"
SOURCE = "output/colab/argentina-france-2022-period-1/4003cb2007cdc4f7"
DEST = "output/eagle-stock-v1"


def report(base, updated, reference, output):
    original = merge_chunks(base, 4212)[0]
    stock = merge_chunks(updated, 4212)[0]
    keys = ["chunk_id", "chunk_frame", "type_name", "tdeed_confidence"]
    if not original[keys].equals(stock[keys]) or len(stock) != 1045:
        raise ValueError("Event alignment changed")
    stock.to_csv(output / "actions.csv", index=False)
    comparison = original[keys + ["time_seconds"]].copy()
    summary = {}
    for name, actions in (("filtered", original), ("stock", stock)):
        _, rows, _ = score_rows(actions, reference, 3154.569, 1.5)
        matched = rows[rows.status == "matched"].set_index("action_id")
        for field in ("start_x", "start_y", "ball_observed_start", "team_side"):
            comparison[f"{name}_{field}"] = actions[field]
        comparison[f"{name}_error_m"] = actions.action_id.map(matched.start_error_m)
        comparison["reference_id"] = actions.action_id.map(matched.statsbomb_event_id)
        valid = actions.start_x.notna() & actions.start_y.notna()
        summary[name] = dict(events=len(actions), positions=int(valid.sum()),
                             observed_frames=int((valid & actions.ball_observed_start).sum()),
                             on_pitch=int((actions.start_x.between(0,105) & actions.start_y.between(0,68)).sum()))
    paired = comparison.dropna(subset=["stock_error_m", "filtered_error_m"])
    for name, stats in summary.items():
        errors = comparison[f"{name}_error_m"].dropna()
        common = paired[f"{name}_error_m"]
        stats.update(scored=len(errors), within_10m=int((errors <= 10).sum()),
                     median_m=errors.median(), paired_count=len(common), paired_median_m=common.median(),
                     paired_mean_m=common.mean())
    comparison.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(summary).T.to_csv(output / "summary.csv")
    print(summary, flush=True)


def run(worker, workers):
    if not 1 <= worker <= workers:
        raise ValueError("Invalid worker")
    source = Path("/content/baseline")
    if not source.exists():
        subprocess.run(["git", "clone", "--depth=1", "--branch", "colab-results",
                        f"https://github.com/{REPO}.git", str(source)], check=True)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip() != BASE:
        subprocess.run(["git", "fetch", "--depth=1", "origin", BASE], cwd=source, check=True)
        subprocess.run(["git", "checkout", "--detach", BASE], cwd=source, check=True)
    folder = source / SOURCE / "checkpoints"
    config = json.loads((folder / "run_config.json").read_text())
    args = SimpleNamespace(**config, tracking_mode="stock", eagle=Path("/content/video-models/Eagle"))
    output = Path("/content/stock-v1")
    output.mkdir(exist_ok=True)
    remote = None
    if os.getenv("SPADL_GITHUB_TOKEN"):
        remote = GitHubResults(REPO, args.game_id, 1, "stock")
        remote.run_path = DEST
        remote.restore(output)
    baseline = sorted(folder.glob("chunk-*.json"))
    assert len(baseline) == 71
    total = json.loads(baseline[-1].read_text())["chunk"]["core_stop"]
    failures = []
    for path in baseline[worker-1::workers]:
        target = output / path.name
        saved = json.loads(path.read_text())
        if target.exists() and json.loads(target.read_text())["tracking_status"] in ("ok", "no_detections"):
            continue
        saved["tracking_status"] = "pending"
        for attempt in range(3):
            try:
                target.write_text(json.dumps(saved))
                result = process_chunk(args, Chunk(**saved["chunk"]), args.video_url, output, output, total)
                if result["tracking_status"] == "failed":
                    raise RuntimeError(result["tracking_error"])
                if remote:
                    remote.save(target, "checkpoints/")
                break
            except Exception as error:
                print(path.name, str(error)[-900:], flush=True)
                if attempt == 2:
                    failures.append(path.name)
                else:
                    time.sleep(10)
    if failures:
        raise RuntimeError(f"Retry worker for {failures}")
    if remote:
        remote.restore(output)
    if all((output / p.name).exists() for p in baseline):
        updated = [json.loads((output / p.name).read_text()) for p in baseline]
        if all(item["tracking_status"] in ("ok", "no_detections") for item in updated):
            report([json.loads(p.read_text()) for p in baseline], updated,
                   pd.read_csv(source / "output/world-cup-2022-final-first-half-reference.csv"), output)
            if remote:
                for name in ("actions.csv", "comparison.csv", "summary.csv"):
                    remote.save(output / name)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
