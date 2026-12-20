"""Conservative match-specific team naming from video jersey evidence."""

from collections import Counter, defaultdict
import json
from pathlib import Path


def shirt_vote(frame, bbox):
    import cv2
    import numpy as np

    x1, y1, x2, y2 = map(int, bbox)
    w, h = x2 - x1, y2 - y1
    if w < 7 or h < 12:
        return None
    crop = frame[max(0, y1 + int(.18 * h)):y1 + int(.52 * h),
                 max(0, x1 + int(.20 * w)):x1 + int(.80 * w)]
    if crop.size < 45:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = (hue >= 85) & (hue <= 145)
    light = (value >= 145) & ((sat <= 95) | blue)
    navy = (value <= 135) & (blue | (sat <= 55))
    light_count, navy_count = int(np.count_nonzero(light)), int(np.count_nonzero(navy))
    total = light_count + navy_count
    if total < max(15, .5 * hue.size):
        return None
    if light_count / total >= .78:
        return "Argentina"
    if navy_count / total >= .78:
        return "France"
    return None


def consensus(votes, minimum=3):
    if sum(votes.values()) < minimum:
        return None
    name, count = votes.most_common(1)[0]
    return name if count / sum(votes.values()) >= .8 else None


def name_teams(actions, tracking_dir, clip, fps):
    import cv2
    import pandas as pd

    raw = json.loads((Path(tracking_dir) / "raw_coordinates.json").read_text(encoding="utf-8"))
    if not raw:
        return {"named_actions": 0}
    mapping = json.loads((Path(tracking_dir) / "metadata.json").read_text(encoding="utf-8"))["team_mapping"]
    votes = defaultdict(Counter)
    sample_interval = max(1, fps // 3)
    capture = cv2.VideoCapture(str(clip))
    try:
        index = 0
        while capture.grab():
            if index % sample_interval == 0:
                people = raw.get(str(index), {}).get("Coordinates", {}).get("Player", {})
                if people:
                    ok, frame = capture.retrieve()
                    if ok:
                        for track, person in people.items():
                            name = shirt_vote(frame, person["BBox"])
                            if name:
                                votes[str(track)][name] += 1
            index += 1
    finally:
        capture.release()
    track_names = {track: name for track, evidence in votes.items() if (name := consensus(evidence))}
    cluster_votes = defaultdict(Counter)
    for track, name in track_names.items():
        cluster = mapping.get(track)
        if cluster is not None:
            cluster_votes[str(cluster)][name] += 1
    cluster_names = {cluster: name for cluster, evidence in cluster_votes.items()
                     if (name := consensus(evidence, minimum=3))}
    for index, row in actions.iterrows():
        if pd.isna(row.player_id):
            continue
        name = track_names.get(str(int(row.player_id)))
        if name is None and pd.notna(row.team_id):
            name = cluster_names.get(str(int(row.team_id)))
        if name:
            actions.at[index, "team_name"] = name
    return {"method": "match-specific light Argentina / navy France torso color consensus",
            "named_tracks": track_names, "cluster_names": cluster_names,
            "track_votes": {track: dict(evidence) for track, evidence in votes.items()},
            "named_actions": int(actions.team_name.isin(["Argentina", "France"]).sum())}
