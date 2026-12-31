"""Generate one event report for a contiguous match half using bounded video chunks."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from build_table import COLUMNS, build_actions
from colab.github_results import GitHubResults
from colab.model_worker import CHECKPOINT
from colab.reference import comparison, load_reference, reference_url


FPS = 25
WIDTH, HEIGHT = 960, 540
WORKER = Path(__file__).with_name("model_worker.py").resolve()
SEAM_TOLERANCE = 0.32
EXTRA_COLUMNS = ["chunk_id", "chunk_frame", "source_video_seconds", "team_track_key",
                 "player_track_key", "tracking_status", "review_reasons"]


@dataclass(frozen=True)
class Chunk:
    id: int
    core_start: int
    core_stop: int
    start: int
    stop: int


def plan_chunks(total_frames, chunk_seconds, context_seconds):
    size, context = round(chunk_seconds * FPS), round(context_seconds * FPS)
    for index, start in enumerate(range(0, total_frames, size)):
        stop = min(total_frames, start + size)
        # T-DEED samples every other frame. Keep that grid aligned across chunks.
        decode_start = max(0, start - context)
        yield Chunk(index + 1, start, stop, decode_start - decode_start % 2,
                    min(total_frames, stop + context))


def probe_frames(video):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
               "-of", "json", str(video)]
    streams = json.loads(subprocess.check_output(command))["streams"]
    return int(streams[0]["nb_frames"])


def encode(video, path, start, num_frames, video_filter):
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if str(video).startswith(("https://", "http://")):
        command += ["-rw_timeout", "45000000", "-reconnect", "1", "-reconnect_delay_max", "5"]
    command += ["-ss", f"{start:.6f}", "-i", str(video), "-map", "0:v:0", "-an"]
    if video_filter:
        command += ["-vf", video_filter]
    command += ["-frames:v", str(num_frames), "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(command, check=True)
    return probe_frames(path)


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def worker(mode, root, clip, output, log, *options):
    command = [sys.executable, "-u", str(WORKER), mode, "--root", str(root),
               "--video", str(clip), "--output", str(output), *map(str, options)]
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-10:]
        raise RuntimeError(f"{mode} exited with code {result.returncode}. Log at {log}\n" + "\n".join(tail))


def empty_tracking(path, frames):
    path.mkdir(exist_ok=True)
    atomic_json(path / "processed_data.json", [{}] * frames)
    atomic_json(path / "raw_coordinates.json", {})
    atomic_json(path / "metadata.json", {"fps": FPS, "team_mapping": {}})


def process_chunk(args, chunk, video, scratch, checkpoints, total_frames, github=None, spotting_only=False):
    name = f"chunk-{chunk.id:04}"
    checkpoint = checkpoints / f"{name}.json"
    saved = None
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        needs_tracking = not spotting_only and not args.spot_only and (
            saved["tracking_status"] == "pending" or (args.retry_tracking and saved["tracking_status"] == "failed"))
        if not needs_tracking:
            if github and checkpoint.name not in github.checkpoints:
                github.save_checkpoint(checkpoint)
            print(f"{name} | resumed | {len(saved['rows'])} detections", flush=True)
            return saved

    with tempfile.TemporaryDirectory(prefix=f"{name}-", dir=scratch) as temp:
        folder = Path(temp)
        cache_clips = getattr(args, "spot_first", False) and not args.spot_only
        clip = scratch / f"{name}.mp4" if cache_clips else folder / "clip.mp4"
        real_frames = chunk.stop - chunk.start
        # Upstream T-DEED only submits complete windows. Synthetic frames at the end
        # give it a final window for the whistle and are filtered out before export.
        padding = max(2 * FPS + 4, 200 - real_frames) if chunk.stop == total_frames else 0
        # Normalize just the requested interval and preserve the original half clock.
        video_filter = (f"fps={FPS},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                        f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1,trim=end_frame={real_frames}")
        if padding:
            video_filter += f",tpad=stop={padding}:stop_mode=add"
        if clip.is_file():
            decoded = probe_frames(clip)
        else:
            print(f"{name} | reading {chunk.start / FPS:.2f}–{chunk.stop / FPS:.2f}s", flush=True)
            decoded = encode(video, clip, args.start + chunk.start / FPS, real_frames + padding, video_filter)
        if decoded != real_frames + padding:
            raise RuntimeError(f"{name} has {decoded} frames; expected {real_frames + padding}")

        spots = folder / "events.json"
        if saved is None:
            worker("spot", args.tdeed, clip, spots, checkpoints / f"{name}-spot.log",
                   "--threshold", args.threshold, "--batch-size", args.batch_size)
            predictions = json.loads(spots.read_text(encoding="utf-8"))["predictions"]
            predictions = [event for event in predictions if 0 <= event["frame"] < real_frames]
        else:
            predictions = [{"frame": row["tdeed_frame"], "label": row["type_name"],
                            "confidence": row["tdeed_confidence"]} for row in saved["rows"]]
        atomic_json(spots, {"predictions": predictions})

        track_dir = folder / "tracking"
        tracking_status, message = "ok", None
        if args.spot_only or spotting_only or not predictions:
            tracking_status = ("no_detections" if not predictions else "disabled" if args.spot_only else "pending")
            empty_tracking(track_dir, real_frames)
        else:
            try:
                worker(getattr(args, "tracking_mode", "track"), args.eagle, clip, track_dir, checkpoints / f"{name}-track.log",
                       "--fps", FPS, "--real-frames", real_frames)
            except RuntimeError as error:
                tracking_status, message = "failed", str(error)
                print(f"{name} | tracking failed, keeping timestamps | {error}", flush=True)
                empty_tracking(track_dir, real_frames)

        frame, _ = build_actions(args.game_id, spots, track_dir, args.period, FPS, WIDTH,
                                 native_axes=True, max_actor_distance=args.actor_distance)
        saved = {"chunk": asdict(chunk), "tracking_status": tracking_status, "tracking_error": message,
                 "rows": json.loads(frame.to_json(orient="records"))}
        atomic_json(checkpoint, saved)
        if github:
            github.save_checkpoint(checkpoint)
        if cache_clips and not spotting_only:
            clip.unlink(missing_ok=True)
    print(f"{name} | {chunk.core_start / FPS:.2f}–{chunk.core_stop / FPS:.2f}s | "
          f"{len(saved['rows'])} detections with overlap | tracking {tracking_status}", flush=True)
    return saved


def seam_duplicates(rows, boundaries):
    """Reconcile the two predictions near a cut before discarding overlap."""
    tolerance_frames = round(SEAM_TOLERANCE * FPS)
    removed = set()
    for right_id, boundary in boundaries:
        left = [i for i, row in enumerate(rows) if row["chunk_id"] == right_id - 1
                and abs(boundary - row["tdeed_frame"]) <= tolerance_frames]
        right = [i for i, row in enumerate(rows) if row["chunk_id"] == right_id
                 and abs(boundary - row["tdeed_frame"]) <= tolerance_frames]
        pairs = sorted((abs(rows[j]["tdeed_frame"] - rows[i]["tdeed_frame"]), i, j)
                       for i in left for j in right if rows[i]["type_name"] == rows[j]["type_name"])
        used = set()
        for distance, i, j in pairs:
            if distance > tolerance_frames or i in used or j in used:
                continue
            used.update((i, j))
            winner = max((i, j), key=lambda index: (rows[index]["owned"], rows[index]["tdeed_confidence"]))
            removed.add(j if winner == i else i)
            if not rows[winner]["owned"]:
                rows[winner]["owned"] = True
                rows[winner]["review_reasons"].append("recovered near chunk boundary")
            else:
                rows[winner]["review_reasons"].append("duplicate near chunk boundary")
    return [row for i, row in enumerate(rows) if i not in removed and row.pop("owned")], len(removed)


def merge_chunks(results, source_start, max_endpoint_gap=4.0):
    kept, coverage = [], []
    for index, result in enumerate(results):
        chunk = Chunk(**result["chunk"])
        owned = 0
        for source in result["rows"]:
            local_frame = source["tdeed_frame"]
            half_frame = local_frame + chunk.start
            in_core = chunk.core_start <= half_frame < chunk.core_stop
            padding = round(SEAM_TOLERANCE * FPS)
            near_start = index > 0 and chunk.core_start - padding <= half_frame < chunk.core_start
            near_stop = index + 1 < len(results) and chunk.core_stop <= half_frame <= chunk.core_stop + padding
            if not (in_core or near_start or near_stop):
                continue
            row = dict(source, chunk_id=chunk.id, chunk_frame=local_frame, tdeed_frame=half_frame,
                       time_seconds=half_frame / FPS, source_video_seconds=round(source_start + half_frame / FPS, 3),
                       tracking_status=result["tracking_status"], review_reasons=[], owned=in_core)
            row.update({f"{kind}_track_key": f"{chunk.id}:{int(row[f'{kind}_id'])}"
                        if row[f"{kind}_id"] is not None else None for kind in ("team", "player")})
            if row["tdeed_confidence"] < 0.5:
                row["review_reasons"].append("low model confidence")
            if row["start_x"] is None:
                row["review_reasons"].append("ball location unavailable")
            elif not row["ball_observed_start"]:
                row["review_reasons"].append("ball interpolated")
            if row["player_id"] is None:
                row["review_reasons"].append("player unassigned")
            elif row["team_id"] is None:
                row["review_reasons"].append("team unassigned")
            kept.append(row)
            owned += in_core
        coverage.append({"chunk_id": chunk.id, "start_seconds": chunk.core_start / FPS,
                         "stop_seconds": chunk.core_stop / FPS, "owned_detections": owned,
                         "tracking_status": result["tracking_status"], "tracking_error": result["tracking_error"]})

    kept.sort(key=lambda row: row["tdeed_frame"])
    kept, removed = seam_duplicates(kept, [(result["chunk"]["id"], result["chunk"]["core_start"])
                                           for result in results[1:]])
    for index, row in enumerate(kept):
        row.update(action_id=index, original_event_id=index)
        row.update(end_x=None, end_y=None, end_frame=None, ball_observed_end=None,
                   on_pitch=row["start_x"] is not None and row["start_y"] is not None)
        next_row = kept[index + 1] if index + 1 < len(kept) else None
        if (next_row and next_row["chunk_id"] == row["chunk_id"] and row["on_pitch"]
                and next_row["start_x"] is not None
                and 0 < next_row["time_seconds"] - row["time_seconds"] <= max_endpoint_gap):
            row.update(end_x=next_row["start_x"], end_y=next_row["start_y"], end_frame=next_row["tdeed_frame"],
                       ball_observed_end=next_row["ball_observed_start"])
        row["review_reasons"] = "; ".join(row["review_reasons"])
    return pd.DataFrame(kept, columns=COLUMNS + EXTRA_COLUMNS), pd.DataFrame(coverage), removed


def export(args, actions, coverage, duration, removed):
    output = args.output
    summary = {
        "game_id": args.game_id, "period_id": args.period, "source_start_seconds": args.start,
        "analyzed_seconds": duration, "normalized_fps": FPS, "chunks": len(coverage),
        "detections": len(actions), "seam_duplicates_removed": removed,
        "detections_with_pitch_location": int(actions.start_x.notna().sum()),
        "chunks_with_tracking_failure": int((coverage.tracking_status == "failed").sum()),
        "chunks_with_tracking_pending": int((coverage.tracking_status == "pending").sum()),
        "report_stage": "spotting_complete" if (coverage.tracking_status == "pending").any() else "complete",
        "coordinate_system": "Eagle native pitch projection in meters, with camera-dependent orientation",
        "identity": "Team color clusters and player tracks are scoped to each chunk",
        "endpoint": "Next retained event in the same chunk within four seconds, when a ball location is available",
    }
    reference = None
    if args.match_id:
        summary.update(reference="StatsBomb Open Data", reference_url=reference_url(args.match_id),
                       reference_clock_offset_seconds=args.clock_offset, evaluation_tolerance_seconds=args.tolerance)
        try:
            reference = load_reference(args.match_id, args.period)
        except (OSError, ValueError) as error:
            summary["reference_error"] = str(error)
            print(f"Reference comparison unavailable: {error}", flush=True)

    temporary = output / "spadl.tmp.xlsx"
    with pd.ExcelWriter(temporary, engine="openpyxl") as workbook:
        actions.to_excel(workbook, sheet_name="actions", index=False, freeze_panes=(1, 1))
        coverage.to_excel(workbook, sheet_name="chunk_coverage", index=False, freeze_panes=(1, 1))
        pd.DataFrame(summary.items(), columns=["field", "value"]).to_excel(workbook, sheet_name="report_info", index=False)
        if reference is not None:
            scores, matches = comparison(actions, reference, duration, args.tolerance, args.clock_offset)
            scores.to_excel(workbook, sheet_name="evaluation", index=False)
            matches.to_excel(workbook, sheet_name="compared_events", index=False)
            reference.to_excel(workbook, sheet_name="statsbomb_reference", index=False)
        for sheet in workbook.sheets.values():
            sheet.auto_filter.ref = sheet.dimensions
    temporary.replace(output / "spadl.xlsx")
    actions.to_csv(output / "actions.tmp.csv", index=False, encoding="utf-8-sig")
    (output / "actions.tmp.csv").replace(output / "actions.csv")
    predictions = [{"frame": row.tdeed_frame, "label": row.type_name, "confidence": row.tdeed_confidence,
                    "time_seconds": row.time_seconds, "chunk_id": row.chunk_id} for row in actions.itertuples()]
    atomic_json(output / "events.json", {"predictions": predictions})
    atomic_json(output / "spadl.notes.json", summary)
    print(f"Wrote {output / 'spadl.xlsx'} | {len(actions)} detections across {duration:.2f}s", flush=True)


def run(args):
    requested = round((args.end - args.start) * FPS)
    video_url = getattr(args, "video_url", None)
    video = video_url or args.video
    if video_url:
        with urlopen(Request(video_url, method="HEAD"), timeout=60) as response:
            source = {"video_url": video_url, "video_length": response.headers.get("Content-Length"),
                      "video_etag": response.headers.get("ETag"), "video_modified": response.headers.get("Last-Modified")}
    else:
        source = {"video_sha256": file_digest(args.video)}
    signature = {**source, "start": args.start, "end": args.end, "period": args.period,
                 "chunk_seconds": args.chunk_seconds, "context_seconds": args.context_seconds, "fps": FPS,
                 "width": WIDTH, "height": HEIGHT, "threshold": args.threshold, "batch_size": args.batch_size,
                 "actor_distance": args.actor_distance, "spot_only": args.spot_only, "game_id": args.game_id,
                 "code": {path.name: file_digest(path) for path in (Path(__file__), WORKER,
                                                                    WORKER.parents[1] / "build_table.py")},
                 "weights": {"tdeed": file_digest(args.tdeed / CHECKPOINT)}}
    if not args.spot_only:
        for filename in ("detector_large_hd.pt", "keypoints_main.pth"):
            signature["weights"][filename] = file_digest(args.eagle / "eagle/models/weights" / filename)
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    checkpoints = args.output / "checkpoints" / digest
    checkpoints.mkdir(parents=True, exist_ok=True)
    atomic_json(checkpoints / "run_config.json", signature)
    repository = getattr(args, "github_repository", None)
    github = GitHubResults(repository, args.game_id, args.period, digest) if repository else None
    if github:
        github.restore(checkpoints)
        print(f"GitHub checkpoint destination: {github.url}", flush=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="video-to-spadl-", dir=args.scratch) as temp:
        scratch = Path(temp)
        print(f"Processing {requested / FPS:.2f}s at {FPS} fps in independent chunks. Checkpoints: {checkpoints}", flush=True)
        chunks = list(plan_chunks(requested, args.chunk_seconds, args.context_seconds))
        if getattr(args, "spot_first", False) and not args.spot_only:
            results = [process_chunk(args, c, video, scratch, checkpoints, requested, github, spotting_only=True)
                       for c in chunks]
            actions, coverage, removed = merge_chunks(results, args.start)
            export(args, actions, coverage, requested / FPS, removed)
            if github:
                for name in ("spadl.xlsx", "actions.csv", "events.json", "spadl.notes.json"):
                    github.save(args.output / name)
            print("All event timings are available. Enriching with Eagle tracking.", flush=True)
        results = [process_chunk(args, c, video, scratch, checkpoints, requested, github) for c in chunks]
        actions, coverage, removed = merge_chunks(results, args.start)
        export(args, actions, coverage, requested / FPS, removed)
    if github:
        for name in ("spadl.xlsx", "actions.csv", "events.json", "spadl.notes.json"):
            github.save(args.output / name)
        print(f"GitHub report: {github.url}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--video-url", help="A downloadable HTTP(S) video file with byte-range support")
    parser.add_argument("--start", default=0.0, type=float, help="Kickoff timestamp in the video, in seconds")
    parser.add_argument("--end", required=True, type=float, help="End timestamp in the video, including stoppage time")
    parser.add_argument("--game-id", default="world-cup-2022-final")
    parser.add_argument("--period", default=1, type=int, choices=range(1, 5))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--tdeed", required=True, type=Path)
    parser.add_argument("--eagle", type=Path)
    parser.add_argument("--chunk-seconds", default=30.0, type=float)
    parser.add_argument("--context-seconds", default=6.0, type=float)
    parser.add_argument("--threshold", default=0.3, type=float)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--actor-distance", default=3.0, type=float)
    parser.add_argument("--spot-only", action="store_true")
    parser.add_argument("--spot-first", action="store_true", help="Export event timing accuracy before Eagle tracking")
    parser.add_argument("--retry-tracking", action="store_true")
    parser.add_argument("--match-id", type=int)
    parser.add_argument("--tolerance", default=1.0, type=float)
    parser.add_argument("--clock-offset", type=float, default=0.0, help="StatsBomb period clock at --start")
    parser.add_argument("--github-repository", help="Save and restore results in the repository's colab-results branch")
    args = parser.parse_args()

    numeric = (args.start, args.end, args.chunk_seconds, args.context_seconds, args.actor_distance,
               args.tolerance, args.clock_offset, args.threshold)
    if not all(map(math.isfinite, numeric)) or args.start < 0 or args.end - args.start < 0.1:
        parser.error("Specify finite settings and a valid video interval")
    if args.chunk_seconds < 8 or not 2 <= args.context_seconds <= args.chunk_seconds:
        parser.error("Use chunks of at least 8 seconds and at least 2 seconds of context per side")
    if not 0 < args.threshold < 1 or min(args.actor_distance, args.batch_size, args.tolerance) <= 0:
        parser.error("Threshold must be in (0,1), and distance, batch size, and tolerance must be positive")
    if (args.video is not None and not args.video.is_file()) or not (args.tdeed / CHECKPOINT).is_file():
        parser.error("The video and T-DEED checkpoint must exist")
    if not args.spot_only and (not args.eagle or not (args.eagle / "main.py").is_file()):
        parser.error("Specify the Eagle installation or select --spot-only")
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        parser.error("ffmpeg and ffprobe must be installed")
    run(args)


if __name__ == "__main__":
    main()
