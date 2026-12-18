"""Run the half-report engine with a bounded queue of prepared video clips."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from unittest.mock import patch

from colab import half_report
from colab.prefetch import prepare_clip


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

    return original(args, chunk, video, scratch, checkpoints, total_frames, github, spotting_only)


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
