"""Run the half-report engine with a bounded queue of prepared video clips."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from unittest.mock import patch

from colab import half_report
from colab.prefetch import prepare_clip
from colab.team_identity import name_teams


def needs_clip(chunk, scratch, checkpoints, args, spotting_only):
    name = f"chunk-{chunk.id:04}"
    if (scratch / f"{name}.mp4").exists():
        return False
    checkpoint = checkpoints / f"{name}.json"
    if not checkpoint.exists():
        return True
    if spotting_only:
        return False
    status = json.loads(checkpoint.read_text(encoding="utf-8"))["tracking_status"]
    return status == "pending" or (args.retry_tracking and status == "failed")


def process_with_prefetch(original, executor, pending, lookahead, args, chunk, video, scratch,
                          checkpoints, total_frames, github=None, spotting_only=False):
    if not args.spot_first or args.spot_only:
        return original(args, chunk, video, scratch, checkpoints, total_frames, github, spotting_only)

    future = pending.pop(chunk.id, None)
    if future is not None:
        try:
            future.result()
        except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
            print(f"chunk-{chunk.id:04} | prefetch failed; retrying normally | {error}", flush=True)

    chunks = list(half_report.plan_chunks(total_frames, args.chunk_seconds, args.context_seconds))
    for upcoming in chunks[chunk.id:chunk.id + lookahead]:
        if upcoming.id not in pending and needs_clip(upcoming, scratch, checkpoints, args, spotting_only):
            pending[upcoming.id] = executor.submit(prepare_clip, video, args.start, upcoming, total_frames, scratch)

    if spotting_only or os.environ.get("SPADL_EAGLE_OPTIMIZE") != "1":
        return original(args, chunk, video, scratch, checkpoints, total_frames, github, spotting_only)

    checkpoint = checkpoints / f"chunk-{chunk.id:04}.json"
    before = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else None
    if before and before["tracking_status"] not in {"pending", "failed"}:
        return original(args, chunk, video, scratch, checkpoints, total_frames, github, spotting_only)

    evidence = {}
    build_actions = half_report.build_actions

    def build_with_names(*parameters, **options):
        actions, notes = build_actions(*parameters, **options)
        tracking_dir = parameters[2]
        clip = scratch / f"chunk-{chunk.id:04}.mp4"
        try:
            evidence.update(name_teams(actions, tracking_dir, clip, half_report.FPS))
        except Exception as error:
            print(f"chunk-{chunk.id:04} | team naming unavailable: {error}", flush=True)
        return actions, notes

    with patch.object(half_report, "build_actions", build_with_names):
        result = original(args, chunk, video, scratch, checkpoints, total_frames, github, spotting_only)
    result["tracking_profile"] = "full-frame Eagle, lazy keypoint cache, adaptive batched object detection"
    result["team_identification"] = evidence
    half_report.atomic_json(checkpoint, result)
    return result


def main():
    lookahead = int(os.environ.get("SPADL_PREFETCH_CHUNKS", "2"))
    if lookahead <= 0:
        half_report.main()
        return
    pending = {}
    # One producer avoids competing video encoders on Colab's limited CPU cores.
    with ThreadPoolExecutor(max_workers=1) as executor:
        process = partial(process_with_prefetch, half_report.process_chunk, executor, pending, lookahead)
        with patch.object(half_report, "process_chunk", process):
            half_report.main()


if __name__ == "__main__":
    main()
