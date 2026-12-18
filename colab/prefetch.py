"""Prepare future clips while an existing spot-first report runs on the GPU."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from colab.half_report import FPS, HEIGHT, WIDTH, encode, plan_chunks


def prepare_clip(video, start, chunk, total_frames, scratch):
    # These parameters match half_report.process_chunk, including its final-window padding.
    real_frames = chunk.stop - chunk.start
    padding = max(2 * FPS + 4, 200 - real_frames) if chunk.stop == total_frames else 0
    video_filter = (f"fps={FPS},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                    f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1,trim=end_frame={real_frames}")
    if padding:
        video_filter += f",tpad=stop={padding}:stop_mode=add"
    destination = scratch / f"chunk-{chunk.id:04}.mp4"
    with tempfile.NamedTemporaryFile(prefix="prefetch-", suffix=".mp4", dir=scratch, delete=False) as handle:
        temporary = Path(handle.name)
    started = time.monotonic()
    try:
        decoded = encode(video, temporary, start + chunk.start / FPS, real_frames + padding, video_filter)
        if decoded != real_frames + padding:
            raise RuntimeError(f"Prepared {decoded} frames; expected {real_frames + padding}")
        try:
            # Publish only a fully decoded clip. If the report started its own encode,
            # the destination already exists and its original file wins.
            os.link(temporary, destination)
        except FileExistsError:
            print(f"{destination.stem} | report already preparing this clip", flush=True)
            return
        print(f"{destination.stem} | prefetched in {time.monotonic() - started:.1f}s", flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def live_scratch(root, pid):
    """Find the run's scratch directory by inspecting its own video/model child arguments."""
    children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    for child in children:
        try:
            arguments = Path(f"/proc/{child}/cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        for argument in arguments:
            path = Path(os.fsdecode(argument))
            if path.is_relative_to(root):
                first = path.relative_to(root).parts
                if first and first[0].startswith("video-to-spadl-"):
                    return root / first[0]
    return None


def prefetch(args):
    # Colab generally provides two CPU cores. Let the primary inference worker
    # take priority if it is also decoding frames.
    os.nice(5)
    scratch = args.scratch_dir
    while not scratch or not scratch.is_dir() or not list(args.report_dir.glob("checkpoints/*/run_config.json")):
        if not Path(f"/proc/{args.pid}").exists():
            return
        if scratch is None:
            try:
                scratch = live_scratch(args.scratch_root, args.pid)
            except FileNotFoundError:
                return
        time.sleep(2)
    config_path = max(args.report_dir.glob("checkpoints/*/run_config.json"), key=lambda p: p.stat().st_mtime)
    config = json.loads(config_path.read_text())
    total = round((config["end"] - config["start"]) * FPS)
    chunks = list(plan_chunks(total, config["chunk_seconds"], config["context_seconds"]))
    video = config.get("video_url") or args.video
    if not video:
        raise ValueError("Supply --video for a local video source")
    checkpoints = config_path.parent
    cooldown = {}
    print(f"Preparing up to {args.lookahead} upcoming chunks for report {args.pid}", flush=True)

    while Path(f"/proc/{args.pid}").exists():
        if not scratch or not scratch.is_dir():
            return

        saved = {int(path.stem.split("-")[-1]): json.loads(path.read_text())
                 for path in checkpoints.glob("chunk-*.json")}
        remaining = [chunk for chunk in chunks if chunk.id not in saved]
        if not remaining:
            remaining = [chunk for chunk in chunks if saved[chunk.id]["tracking_status"] == "pending"]
        if not remaining:
            return

        # Build an initial lead of two chunks. Afterwards keep upcoming clips
        # ready without competing for the already-open active clip.
        candidates = remaining[1:args.lookahead + 1]
        if len(candidates) > 1 and not (scratch / f"chunk-{candidates[0].id:04}.mp4").exists():
            candidates = candidates[1:2] + candidates[:1] + candidates[2:]
        candidate = next((chunk for chunk in candidates
                          if not (scratch / f"chunk-{chunk.id:04}.mp4").exists()
                          and cooldown.get(chunk.id, 0) < time.monotonic()), None)
        if candidate is None:
            time.sleep(2)
            continue
        try:
            prepare_clip(video, config["start"], candidate, total, scratch)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
            print(f"chunk-{candidate.id:04} | prefetch failed, report can decode normally | {error}", flush=True)
            cooldown[candidate.id] = time.monotonic() + 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, help="Use the known active scratch directory")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--lookahead", type=int, default=3)
    args = parser.parse_args()
    if args.lookahead < 1:
        parser.error("Lookahead must be at least one chunk")
    prefetch(args)


if __name__ == "__main__":
    main()
