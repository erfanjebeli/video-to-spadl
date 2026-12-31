"""Run one upstream model in its own process and working directory."""

import argparse
import json
import math
import os
import sys
from bisect import bisect_left
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


MODEL = "SoccerNetBall_challenge1"
CHECKPOINT = Path("checkpoints/SoccerNetBall") / MODEL / "checkpoint_best.pt"


def run_spotting(video, output, threshold, batch_size):
    import inference
    import timm
    from util import eval as evaluation

    update_args = inference.update_args
    create_model = timm.create_model

    def configure(args, config):
        args = update_args(args, config)
        args.batch_size = batch_size
        # T-DEED's iterable dataset has no worker partitioning.
        args.num_workers = 0
        return args

    def store_predictions(_path, prediction, stride):
        rows = [{"frame": int(e["frame"]) * stride, "label": e["label"],
                 "confidence": float(e["score"])} for e in prediction["events"]]
        output.write_text(json.dumps({"predictions": rows}), encoding="utf-8")

    def make_backbone(*args, **kwargs):
        # The full checkpoint supplies backbone parameters too.
        return create_model(*args, **{**kwargs, "pretrained": False})

    args = SimpleNamespace(model=MODEL, video_path=str(video), frame_width=796, frame_height=448,
                           inference_threshold=threshold, seed=1)
    with (patch.object(inference, "update_args", configure),
          patch.object(evaluation, "store_json_inference", store_predictions),
          patch.object(timm, "create_model", make_backbone)):
        inference.main(args)


def tracked_ball(frame_number, point, observations, indices, fps):
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        return False
    if not all(value is not None and math.isfinite(value) for value in point):
        return False
    if frame_number in observations:
        return min(math.dist(point, candidate) for candidate in observations[frame_number]) <= 3.0
    index = bisect_left(indices, frame_number)
    if not 0 < index < len(indices):
        return False
    before, after = indices[index - 1], indices[index]
    if (after - before) / fps > 0.24:
        return False
    return all(min(math.dist(point, candidate) for candidate in observations[f]) <= 5.0
               for f in (before, after))


def run_tracking(video, output, fps, real_frames):
    import cv2
    import numpy as np
    from eagle.models import CoordinateModel
    from eagle.processor import Processor
    from eagle.utils.io import read_video
    from eagle.utils.pitch import GROUND_TRUTH_POINTS

    frames, video_fps = read_video(str(video), fps)
    # Padding only supports T-DEED's trailing inference windows.
    del frames[real_frames:]
    if video_fps != fps or len(frames) != real_frames:
        raise ValueError(f"Eagle received {len(frames)} frames at {video_fps} fps; expected {real_frames} at {fps} fps")
    coords = CoordinateModel().get_coordinates(frames, fps, num_homography=3, num_keypoint_detection=3)
    observations = {}
    for frame_number, frame in coords.items():
        pitch_points = sum(GROUND_TRUTH_POINTS.get(label, (0, 0, 1))[2] == 0 for label in frame["Keypoints"])
        objects = frame["Coordinates"]
        valid = {key: obj for key, obj in objects.get("Ball", {}).items()
                 if pitch_points >= 4 and obj["Transformed_Coordinates"] is not None}
        objects["Ball"] = valid
        if valid:
            observations[frame_number] = [obj["Transformed_Coordinates"] for obj in valid.values()]

    class BroadcastProcessor(Processor):
        def get_team_mapping(self):
            # Shirt color changes slowly within tracks. Sample repeated crops and
            # keep the first appearance of short-lived tracks.
            sample_interval = max(1, self.fps // 3)
            sampled = {}
            seen = set()
            for frame_number, frame in self.coords.items():
                players = set(frame["Coordinates"].get("Player", {}))
                if players and (frame_number % sample_interval == 0 or players - seen):
                    sampled[frame_number] = frame
                    seen.update(players)
            sampled_frames = [self.frames[f] for f in sampled]
            try:
                return Processor(sampled, sampled_frames, self.fps).get_team_mapping()
            except (ValueError, ZeroDivisionError, cv2.error) as error:
                print(f"Team assignment unavailable for this clip: {error}", flush=True)
                return {}

        def parse_ball_detections_with_kalman(self, detections, *args, **kwargs):
            # A bare candidate list has a different shape from the filtered point.
            if sum(bool(candidates) for candidates in detections) < 2:
                return [candidates[0] if candidates else None for candidates in detections]
            return super().parse_ball_detections_with_kalman(detections, *args, **kwargs)

        def create_dataframe(self):
            data = super().create_dataframe()
            if data.empty:
                return data
            # Eagle drops sparse columns, but downstream routines still expect them.
            if "Ball" not in data:
                data["Ball"] = [observations[f][0] if f in observations else np.nan for f in data.index]
            for column in ("Bottom_Left", "Top_Left", "Bottom_Right", "Top_Right", "Ball_video"):
                if column not in data:
                    data[column] = np.nan
            for column in data.columns:
                if column.endswith("_video") and column != "Ball_video" and column[:-6] not in data:
                    data[column[:-6]] = np.nan
            return data

    processor = BroadcastProcessor(coords, frames, fps, filter_ball_detections=True)
    data, teams = processor.process_data(smooth=False)
    # Eagle skips frames without visible people. Restore their original indices.
    processed = [{} for _ in frames]
    if not data.empty:
        formatted = json.loads(processor.format_data(data).to_json(orient="records"))
        indices = sorted(observations)
        for frame_number, record in zip(data.index, formatted, strict=True):
            record["Coordinates"] = [item for item in record["Coordinates"]
                                     if item["ID"] != "Ball" or tracked_ball(frame_number, item["Coordinates"],
                                                                              observations, indices, fps)]
            processed[frame_number] = record
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in (("processed_data", processed), ("raw_coordinates", coords),
                          ("metadata", {"fps": fps, "team_mapping": teams})):
        (output / f"{name}.json").write_text(json.dumps(payload, default=float), encoding="utf-8")


def run_stock(video, output, fps, real_frames):
    from eagle.models import CoordinateModel
    from eagle.processor import Processor
    from eagle.utils.io import read_video

    frames, rate = read_video(str(video), fps)
    del frames[real_frames:]
    if rate != fps or len(frames) != real_frames:
        raise ValueError("Unexpected frame count or FPS")
    coords = CoordinateModel().get_coordinates(frames, fps, num_homography=1, num_keypoint_detection=3)
    processor = Processor(coords, frames, fps, filter_ball_detections=False)
    data, teams = processor.process_data(smooth=False)
    records = [{} for _ in frames]
    formatted = json.loads(processor.format_data(data).to_json(orient="records"))
    for index, record in zip(data.index, formatted, strict=True):
        records[index] = record
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in (("processed_data", records), ("raw_coordinates", coords),
                          ("metadata", {"fps": fps, "team_mapping": teams})):
        (output / f"{name}.json").write_text(json.dumps(payload, default=float), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["spot", "track", "stock"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--real-frames", type=int)
    args = parser.parse_args()
    video, output = args.video.resolve(), args.output.resolve()
    os.chdir(args.root)
    sys.path.insert(0, str(Path.cwd()))
    if args.mode == "spot":
        run_spotting(video, output, args.threshold, args.batch_size)
    elif args.mode == "stock":
        run_stock(video, output, args.fps, args.real_frames)
    else:
        run_tracking(video, output, args.fps, args.real_frames)


if __name__ == "__main__":
    main()
