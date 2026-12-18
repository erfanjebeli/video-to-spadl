"""StatsBomb first-half reference and timestamp-based detection evaluation."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


FINAL_MATCH_ID = 3869685
FINAL_REFERENCE_REV = "0bb2d94a146808c2297936b99b6da8e9b2a05138"
REFERENCE_BASE = "https://raw.githubusercontent.com/hudl/open-data"
LABELS = ("PASS", "CROSS", "THROW IN", "FREE KICK", "SHOT", "GOAL")


def clock_seconds(clock):
    hours, minutes, seconds = clock.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def reference_url(match_id):
    ref = FINAL_REFERENCE_REV if match_id == FINAL_MATCH_ID else "master"
    return f"{REFERENCE_BASE}/{ref}/data/events/{match_id}.json"


def load_reference(match_id, period):
    with urlopen(reference_url(match_id), timeout=60) as response:
        events = json.load(response)
    rows = []
    for event in events:
        if event["period"] != period:
            continue
        kind = event["type"]["name"]
        key = "goalkeeper" if kind == "Goal Keeper" else kind.lower().rstrip("*").replace(" ", "_")
        info = event.get(key, {})
        subkind = info.get("type", {}).get("name")
        outcome = info.get("outcome", {}).get("name")
        if kind == "Pass" and outcome is None:
            outcome = "Complete"
        start = (event.get("location") or [None, None])[:2]
        end = (info.get("end_location") or [None, None])[:2]
        rows.append({
            "statsbomb_event_id": event["id"], "statsbomb_index": event["index"],
            "period_id": period, "clock": event["timestamp"],
            "time_seconds": clock_seconds(event["timestamp"]), "type_name": kind,
            "subtype": subkind, "is_cross": bool(info.get("cross")), "outcome": outcome,
            "team": event.get("team", {}).get("name"), "player": event.get("player", {}).get("name"),
            "recipient": info.get("recipient", {}).get("name"),
            "body_part": info.get("body_part", {}).get("name"),
            "x": start[0], "y": start[1], "end_x": end[0], "end_y": end[1],
            "shot_xg": info.get("statsbomb_xg"),
        })
    if not rows:
        raise ValueError(f"StatsBomb match {match_id} has no events for period {period}")
    return pd.DataFrame(rows).sort_values(["time_seconds", "statsbomb_index"], ignore_index=True)


def reference_labels(row):
    if row.type_name == "Shot":
        return ("SHOT", "GOAL") if row.outcome == "Goal" else ("SHOT",)
    if row.type_name != "Pass":
        return ()
    if row.subtype == "Throw-in":
        return ("THROW IN",)
    if row.subtype == "Free Kick":
        return ("FREE KICK",)
    if row.subtype in {"Corner", "Goal Kick", "Kick Off"}:
        return ()
    return ("CROSS",) if row.is_cross else ("PASS",)


def match_times(predicted, actual, tolerance):
    """Maximize the number of matches, then minimize total absolute time error."""
    if not len(predicted) or not len(actual):
        return {}
    differences = np.abs(np.subtract.outer(predicted, actual))
    unmatched_cost = (min(len(predicted), len(actual)) + 1) * (tolerance + 1)
    allowed = np.where(differences <= tolerance, differences, unmatched_cost * 2)
    costs = np.hstack([allowed, np.full((len(predicted), len(predicted)), unmatched_cost)])
    rows, columns = linear_sum_assignment(costs)
    return {i: j for i, j in zip(rows, columns) if j < len(actual) and differences[i, j] <= tolerance}


def comparison(actions, reference, duration, tolerance, clock_offset=0.0):
    # The offset maps video time relative to the selected start onto StatsBomb's half clock.
    within_clip = reference[reference.time_seconds.between(clock_offset, duration + clock_offset, inclusive="left")]
    truth = [(label, event) for event in within_clip.itertuples() for label in reference_labels(event)]
    detected = actions.assign(eval_label=actions.type_name.replace({"HIGH PASS": "PASS"}))
    counts, details = [], []
    for label in LABELS:
        actual = [event for event_label, event in truth if event_label == label]
        predicted = list(detected[detected.eval_label == label].itertuples())
        matches = match_times([p.time_seconds + clock_offset for p in predicted],
                              [a.time_seconds for a in actual], tolerance)
        errors = []
        for index, event in enumerate(predicted):
            target = actual[matches[index]] if index in matches else None
            error = round(event.time_seconds + clock_offset - target.time_seconds, 3) if target else None
            if target:
                errors.append(abs(error))
            details.append({"label": label, "status": "matched" if target else "extra_detection",
                            "action_id": event.action_id, "video_seconds": event.time_seconds,
                            "confidence": event.tdeed_confidence,
                            "statsbomb_clock_seconds": target.time_seconds if target else None,
                            "statsbomb_event_id": target.statsbomb_event_id if target else None,
                            "statsbomb_player": target.player if target else None, "time_error_seconds": error})
        matched_actual = set(matches.values())
        for index, target in enumerate(actual):
            if index not in matched_actual:
                details.append({"label": label, "status": "missed_reference",
                                "statsbomb_clock_seconds": target.time_seconds,
                                "statsbomb_event_id": target.statsbomb_event_id, "statsbomb_player": target.player})
        tp, num_pred, num_actual = len(matches), len(predicted), len(actual)
        counts.append({"label": label, "predictions": num_pred, "reference_events": num_actual,
                       "matched": tp, "extra_detections": num_pred - tp, "missed_reference": num_actual - tp,
                       "precision": tp / num_pred if num_pred else None,
                       "recall": tp / num_actual if num_actual else None,
                       "f1": 2 * tp / (num_pred + num_actual) if num_pred + num_actual else None,
                       "mean_absolute_time_error_seconds": np.mean(errors) if errors else None})
    return pd.DataFrame(counts), pd.DataFrame(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-id", type=int, default=FINAL_MATCH_ID)
    parser.add_argument("--period", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load_reference(args.match_id, args.period)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(data)} StatsBomb annotations to {args.output}")


if __name__ == "__main__":
    main()
