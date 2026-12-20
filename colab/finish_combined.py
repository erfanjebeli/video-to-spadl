"""Wait for the published full tracking report, then evaluate and publish the joint results."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from colab.combined_eval import evaluate
from colab.combined_report import make_report


def finalize(checkout, run, reference, interval=30):
    base = checkout / run
    notes = base / "spadl.notes.json"
    output = base / "combined"

    def git(*args, **options):
        return subprocess.run(["git", "-C", str(checkout), *args], check=True, **options)

    print(f"Waiting for complete tracking at {base}", flush=True)
    while True:
        if notes.is_file():
            summary = json.loads(notes.read_text(encoding="utf-8"))
            if summary.get("report_stage") == "complete" and summary.get("chunks_with_tracking_failure") == 0:
                try:
                    local = git("rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
                    remote = git("ls-remote", "origin", "refs/heads/colab-results", capture_output=True,
                                 text=True, timeout=30).stdout.split()[0]
                    clean = git("status", "--porcelain", capture_output=True, text=True).stdout == ""
                    if local == remote and clean:
                        break
                except (subprocess.SubprocessError, IndexError):
                    pass
        time.sleep(interval)
    evaluate(base / "checkpoints", reference, output)
    make_report(output)
    git("add", "--", str(output.relative_to(checkout)))
    git("diff", "--cached", "--check")
    if git("diff", "--cached", "--name-only", capture_output=True, text=True).stdout.strip():
        git("commit", "-m", "Publish completed combined T-DEED and Eagle benchmark")
    for _ in range(6):
        try:
            git("-c", "credential.helper=!gh auth git-credential", "push", "origin", "colab-results")
            print("Combined benchmark, workbook and LaTeX report published.", flush=True)
            return
        except subprocess.CalledProcessError:
            time.sleep(30)
    raise RuntimeError("Combined report is saved locally but the GitHub push failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    finalize(args.checkout, args.run, args.reference)
