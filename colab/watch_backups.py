"""Publish generated Colab backup ZIPs using the local GitHub credential."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile


def publish(bundle, checkout, partial_reference=None):
    pattern = re.compile(r"output/colab/[A-Za-z0-9_-]+-period-[1-4]/[a-f0-9]{16}/"
                         r"(?:checkpoints/(?:chunk-[0-9]+\.json|run_config\.json)|"
                         r"spadl\.xlsx|actions\.csv|events\.json|spadl\.notes\.json)")
    def git(*args, check=True):
        return subprocess.run(["git", "-C", str(checkout), *args], check=check)

    chunks, stage, failed = 0, None, None
    checkpoint_dirs = set()
    with ZipFile(bundle) as backup:
        for info in backup.infolist():
            if not pattern.fullmatch(info.filename) or info.file_size > 20_000_000:
                raise ValueError(f"Unexpected Colab backup entry: {info.filename}")
            content = backup.read(info)
            name = Path(info.filename).name
            if name.startswith("chunk-"):
                document = json.loads(content)
                if not {"rows", "chunk", "tracking_status"}.issubset(document):
                    raise ValueError(f"Invalid chunk: {info.filename}")
                chunks += 1
            if name == "spadl.notes.json":
                summary = json.loads(content)
                stage = summary["report_stage"]
                failed = summary["chunks_with_tracking_failure"]
            path = checkout / info.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            if name == "run_config.json":
                checkpoint_dirs.add(path.parent)

    if partial_reference and chunks and stage != "complete":
        from colab.partial_report import export_progress

        for directory in checkpoint_dirs:
            try:
                export_progress(directory, partial_reference)
            except (OSError, ValueError, ImportError) as error:
                print(f"Progress report could not be exported: {error}", flush=True)

    git("add", "--", "output/colab")
    status = git("diff", "--cached", "--quiet", check=False).returncode
    if status == 1:
        message = ("Publish full benchmark report" if stage == "complete" else
                   "Publish half-time event timing benchmark" if stage == "spotting_complete" else
                   f"Save Colab progress through {chunks} event chunks")
        git("diff", "--cached", "--check")
        git("commit", "-m", message)
    elif status != 0:
        raise RuntimeError("Unable to inspect staged results")
    git("-c", "credential.helper=!gh auth git-credential", "push", "origin", "colab-results")
    print(f"Saved to GitHub: {chunks} chunks, report stage={stage}, failed tracking chunks={failed}", flush=True)
    return stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Local checkout on the colab-results branch")
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--partial-reference", type=Path, help="CSV to evaluate the current contiguous checkpoints")
    parser.add_argument("--after", type=float, default=0, help="Ignore files older than this Unix time")
    args = parser.parse_args()
    if args.file:
        publish(args.file, args.checkout, args.partial_reference)
        return
    print(f"Watching {args.downloads} for benchmark backups.", flush=True)
    seen = set()
    while True:
        for bundle in sorted(args.downloads.glob("spadl-backup-*.zip")):
            if bundle in seen or bundle.stat().st_mtime < args.after:
                continue
            try:
                stage = publish(bundle, args.checkout, args.partial_reference)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                print(f"Will retry {bundle.name}: {error}", flush=True)
                break
            seen.add(bundle)
            if stage == "complete":
                return
        time.sleep(10)


if __name__ == "__main__":
    main()
