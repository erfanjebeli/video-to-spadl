"""Evaluate the joint temporal, spatial and team output against StatsBomb."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from colab.half_report import FPS, merge_chunks
from colab.reference import LABELS, comparison


TEAMS = {"Argentina", "France"}
FIELD_LENGTH, FIELD_WIDTH = 105.0, 68.0


def point(x, y):
    if pd.isna(x) or pd.isna(y):
        return None
    return (float(x), float(y))


def event_position(x, y, side):
    """Convert Eagle bottom-left metres to the actor's attacking-right convention."""
    native = point(x, y)
    if native is None or not (0 <= native[0] <= FIELD_LENGTH and 0 <= native[1] <= FIELD_WIDTH):
        return None
    x, y = native
    if side == "left":
        return x, FIELD_WIDTH - y
    if side == "right":
        return FIELD_LENGTH - x, y
    return None


def statsbomb_position(x, y):
    value = point(x, y)
    return (value[0] * FIELD_LENGTH / 120, value[1] * FIELD_WIDTH / 80) if value else None


def distance(a, b):
    return math.dist(a, b) if a is not None and b is not None else None


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def errors(values):
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return {"count": 0, "mean_m": None, "median_m": None, "rmse_m": None}
    return {"count": int(len(values)), "mean_m": float(values.mean()), "median_m": float(values.median()),
            "rmse_m": float(np.sqrt((values ** 2).mean()))}


def score_rows(actions, reference, duration, offset, start=0):
    predicted = actions[actions.time_seconds.between(start, duration, inclusive="left")].copy()
    actual = reference[reference.time_seconds >= start].copy()
    timing, matches = comparison(predicted, actual, duration, 1.0, offset)
    prediction_count = int(timing.predictions.sum())
    reference_count = int(timing.reference_events.sum())
    rows = matches.merge(predicted, on="action_id", how="left", suffixes=("", "_pred"))
    fields = actual[["statsbomb_event_id", "team", "player", "x", "y", "end_x", "end_y"]].rename(
        columns={key: "reference_" + key for key in ("team", "player", "x", "y", "end_x", "end_y")})
    rows = rows.merge(fields, on="statsbomb_event_id", how="left")
    for name in ("start_error_m", "end_error_m", "orientation_oracle_start_error_m"):
        rows[name] = np.nan
    for name in ("start_reference_available", "end_reference_available", "start_predicted_available",
                 "location_orientation_available", "team_available", "team_correct", "player_available",
                 "player_correct", "joint_location_5m", "joint_location_10m", "joint_team_location_10m"):
        rows[name] = False
    for index, row in rows[rows.status == "matched"].iterrows():
        target = statsbomb_position(row.reference_x, row.reference_y)
        predicted_start = point(row.start_x, row.start_y)
        normalized = event_position(row.start_x, row.start_y, row.team_side)
        endpoint = event_position(row.end_x, row.end_y, row.team_side)
        end_target = statsbomb_position(row.reference_end_x, row.reference_end_y)
        start_error = distance(normalized, target)
        end_error = distance(endpoint, end_target)
        alternate = [distance(event_position(row.start_x, row.start_y, side), target) for side in ("left", "right")]
        oracle = min((value for value in alternate if value is not None), default=None)
        team_available = row.team_name in TEAMS and row.reference_team in TEAMS
        player_available = pd.notna(row.player_name) and pd.notna(row.reference_player)
        team_correct = bool(team_available and row.team_name == row.reference_team)
        rows.loc[index, ["start_error_m", "end_error_m", "orientation_oracle_start_error_m"]] = [start_error, end_error, oracle]
        rows.loc[index, ["start_reference_available", "end_reference_available", "start_predicted_available",
                         "location_orientation_available", "team_available", "team_correct", "player_available",
                         "player_correct", "joint_location_5m", "joint_location_10m", "joint_team_location_10m"]] = [
            target is not None, end_target is not None, predicted_start is not None, normalized is not None,
            team_available, team_correct, player_available, bool(player_available and row.player_name == row.reference_player),
            start_error is not None and start_error <= 5, start_error is not None and start_error <= 10,
            bool(team_correct and start_error is not None and start_error <= 10)]

    matched = rows[rows.status == "matched"]
    summary = {"clock_offset_seconds": offset, "start_seconds": start, "tolerance_seconds": 1.0,
               "predictions": prediction_count, "reference_events": reference_count,
               "matched": int(len(matched)), "timing_precision": ratio(len(matched), prediction_count),
               "timing_recall": ratio(len(matched), reference_count),
               "timing_f1": ratio(2 * len(matched), prediction_count + reference_count),
               "spatial_reference_available": int(matched.start_reference_available.sum()),
               "spatial_prediction_available": int(matched.start_predicted_available.sum()),
               "start_location": errors(matched.start_error_m),
               "end_location": errors(matched.end_error_m),
               "orientation_oracle_start_location": errors(matched.orientation_oracle_start_error_m),
               "orientation_oracle_on_strict_pairs": errors(matched.loc[matched.start_error_m.notna(), "orientation_oracle_start_error_m"]),
               "orientation_oracle_within_10m": int((matched.orientation_oracle_start_error_m <= 10).sum()),
               "orientation_rescued_within_10m": int(((matched.start_error_m > 10) & (matched.orientation_oracle_start_error_m <= 10)).sum()),
               "team_evaluable": int(matched.team_available.sum()), "team_correct": int(matched.team_correct.sum()),
               "team_accuracy_conditional": ratio(int(matched.team_correct.sum()), int(matched.team_available.sum())),
               "player_evaluable": int(matched.player_available.sum()), "player_correct": int(matched.player_correct.sum()),
               "player_accuracy_conditional": ratio(int(matched.player_correct.sum()), int(matched.player_available.sum()))}
    for key in ("joint_location_5m", "joint_location_10m", "joint_team_location_10m"):
        count = int(matched[key].sum())
        summary[key] = {"matched": count, "precision": ratio(count, prediction_count), "recall": ratio(count, reference_count),
                        "f1": ratio(2 * count, prediction_count + reference_count)}
    class_rows = []
    for label in LABELS:
        subset = matched[matched.label == label]
        item = timing[timing.label == label].iloc[0].to_dict()
        item.update(location_evaluable=int(subset.start_error_m.notna().sum()),
                    location_mean_error_m=errors(subset.start_error_m)["mean_m"],
                    team_evaluable=int(subset.team_available.sum()), team_correct=int(subset.team_correct.sum()),
                    joint_location_10m=int(subset.joint_location_10m.sum()),
                    joint_team_location_10m=int(subset.joint_team_location_10m.sum()))
        class_rows.append(item)
    return summary, rows, pd.DataFrame(class_rows)


def evaluate(checkpoints, reference_csv, output):
    config = json.loads((checkpoints / "run_config.json").read_text(encoding="utf-8"))
    results = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(checkpoints.glob("chunk-*.json"))]
    actions, coverage, removed = merge_chunks(results, config["start"])
    duration = (results[-1]["chunk"]["core_stop"]) / FPS
    tracked_prefix = 0.0
    for item in results:
        if item["tracking_status"] not in {"ok", "no_detections"}:
            break
        tracked_prefix = item["chunk"]["core_stop"] / FPS
    reference = pd.read_csv(reference_csv)
    output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    with pd.ExcelWriter(output / "combined_benchmark.xlsx", engine="openpyxl") as writer:
        intervals = [("raw_full", 0.0, 0, duration), ("calibrated_holdout", 1.5, 605, duration)]
        if 0 < tracked_prefix < duration:
            intervals.append(("tracked_prefix_raw", 0.0, 0, tracked_prefix))
            if tracked_prefix > 605:
                intervals.append(("tracked_prefix_holdout", 1.5, 605, tracked_prefix))
        for key, offset, start, end in intervals:
            summary, details, classes = score_rows(actions, reference, end, offset, start)
            summary["end_seconds"] = end
            summaries[key] = summary
            details.to_csv(output / f"{key}_events.csv", index=False)
            classes.to_csv(output / f"{key}_classes.csv", index=False)
            classes.to_excel(writer, sheet_name=f"{key}_classes", index=False)
            details.to_excel(writer, sheet_name=f"{key}_events", index=False)
        coverage["tracking_profile"] = [item.get("tracking_profile", "original checkpoint") for item in results]
        coverage.to_excel(writer, sheet_name="chunk_coverage", index=False)
        actions.to_excel(writer, sheet_name="actions", index=False)
        for sheet in writer.sheets.values():
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
    state = {"analyzed_seconds": duration, "tracked_prefix_seconds": tracked_prefix,
             "detections": len(actions), "chunks": len(coverage),
             "tracking_status_counts": {key: int(value) for key, value in coverage.tracking_status.value_counts().items()},
             "actions_with_pitch_location": int(actions.start_x.notna().sum()),
             "actions_with_named_team": int(actions.team_name.isin(TEAMS).sum()),
             "actions_with_local_player_track": int(actions.player_track_key.notna().sum()),
             "evaluation": summaries,
             "orientation": "Eagle native axes converted using predicted defending goal side; 180-degree oracle reported separately",
             "team_identity": "match-specific independent shirt-color heuristic; older checkpoints may lack named teams",
             "player_identity": "named identity unavailable unless explicitly present in the action; local IDs are not names"}
    (output / "combined_summary.json").write_text(json.dumps(state, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    evaluate(options.checkpoints, options.reference, options.output)
