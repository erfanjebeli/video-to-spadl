"""Finalize a paused half-report from complete timing checkpoints and available tracking."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from colab.half_report import FPS, atomic_json, export, merge_chunks
from colab.reference import comparison


def metrics(scores):
    predictions = int(scores.predictions.sum())
    reference = int(scores.reference_events.sum())
    matched = int(scores.matched.sum())
    timing = scores.loc[scores.matched > 0]
    return {
        "predictions": predictions,
        "reference_events": reference,
        "matched": matched,
        "precision": matched / predictions if predictions else None,
        "recall": matched / reference if reference else None,
        "f1": 2 * matched / (predictions + reference) if predictions + reference else None,
        "mean_absolute_time_error_seconds": (float(np.average(timing.mean_absolute_time_error_seconds,
                                                              weights=timing.matched)) if matched else None),
    }


def finalize(checkpoints, output, reference_path, match_id):
    config = json.loads((checkpoints / "run_config.json").read_text(encoding="utf-8"))
    results = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(checkpoints.glob("chunk-*.json"))]
    expected = round((config["end"] - config["start"]) * FPS)
    previous = 0
    for result in results:
        if result["chunk"]["core_start"] != previous:
            raise ValueError("The checkpoint sequence has a gap")
        previous = result["chunk"]["core_stop"]
    if previous != expected:
        raise ValueError("The timing stage does not yet cover the complete selected interval")
    output.mkdir(parents=True, exist_ok=True)
    actions, coverage, removed = merge_chunks(results, config["start"])
    duration = expected / FPS
    args = SimpleNamespace(output=output, game_id=config["game_id"], period=config["period"], start=config["start"],
                           match_id=match_id, clock_offset=0.0, tolerance=1.0)
    export(args, actions, coverage, duration, removed)
    reference = pd.read_csv(reference_path)
    sensitivity = []
    for tolerance in (0.5, 1.0, 2.0, 3.0, 5.0):
        scores, _ = comparison(actions, reference, duration, tolerance)
        sensitivity.append({"tolerance_seconds": tolerance, **metrics(scores)})
    sensitivity = pd.DataFrame(sensitivity)

    # Learn a fixed clock offset only on the first ten minutes and assess it on
    # the remainder after a five-second buffer. The primary score stays at zero offset.
    calibration_actions = actions[actions.time_seconds < 600]
    calibration_reference = reference[reference.time_seconds < 600]
    grid = []
    for offset in np.arange(-3.0, 3.01, 0.25):
        scores, _ = comparison(calibration_actions, calibration_reference, 600, 1.0, float(offset))
        grid.append({"clock_offset_seconds": float(offset), **metrics(scores)})
    grid = pd.DataFrame(grid)
    best = grid.sort_values(["f1", "clock_offset_seconds"], ascending=[False, True]).iloc[0]
    offset = float(best.clock_offset_seconds)
    validation_actions = actions[actions.time_seconds >= 605]
    validation_reference = reference[reference.time_seconds >= 605]
    validation, validation_classes = [], []
    for candidate in (0.0, offset):
        scores, _ = comparison(validation_actions, validation_reference, duration, 1.0, candidate)
        validation.append({"clock_offset_seconds": candidate, **metrics(scores)})
        validation_classes.append(scores.assign(clock_offset_seconds=candidate))
    validation = pd.DataFrame(validation)
    validation_classes = pd.concat(validation_classes, ignore_index=True)

    notes_path = output / "spadl.notes.json"
    summary = json.loads(notes_path.read_text(encoding="utf-8"))
    summary.update(snapshot_status="paused_after_complete_timing", tracking_status_counts={key: int(value) for key, value
                                                                                            in coverage.tracking_status.value_counts().items()},
                   primary_evaluation=metrics(comparison(actions, reference, duration, 1.0)[0]),
                   clock_calibration_offset_seconds=offset, clock_calibration_holdout_start_seconds=605.0)
    atomic_json(notes_path, summary)
    sensitivity.to_csv(output / "tolerance_sensitivity.csv", index=False)
    grid.to_csv(output / "clock_calibration_grid.csv", index=False)
    validation.to_csv(output / "clock_calibration_holdout.csv", index=False)
    validation_classes.to_csv(output / "clock_calibration_holdout_by_class.csv", index=False)
    with pd.ExcelWriter(output / "spadl.xlsx", mode="a", engine="openpyxl") as workbook:
        workbook.book["report_info"].append(["snapshot_status", summary["snapshot_status"]])
        for name, frame in (("tolerance_sensitivity", sensitivity), ("clock_calibration_grid", grid),
                            ("clock_calibration_holdout", validation), ("calibration_holdout_classes", validation_classes)):
            frame.to_excel(workbook, sheet_name=name, index=False, freeze_panes=(1, 1))
            workbook.sheets[name].auto_filter.ref = workbook.sheets[name].dimensions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--match-id", type=int, default=3869685)
    options = parser.parse_args()
    finalize(options.checkpoints, options.output, options.reference, options.match_id)
