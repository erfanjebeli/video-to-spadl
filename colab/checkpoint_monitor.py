"""Transfer changing checkpoints and verify their permanent GitHub backup."""

import json
import time
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


def checkpoint_snapshot(report_dir, game_id, period):
    config = max(report_dir.glob("checkpoints/*/run_config.json"), key=lambda p: p.stat().st_mtime)
    prefix = f"output/colab/{game_id}-period-{period}/{config.parent.name}/"
    checkpoints = [config, *sorted(config.parent.glob("chunk-*.json"))]
    files = {prefix + "checkpoints/" + p.name: p for p in checkpoints}
    reports = [report_dir / name for name in ("spadl.xlsx", "actions.csv", "events.json", "spadl.notes.json")]
    if all(p.is_file() for p in reports) and all(p.stat().st_mtime_ns <= reports[-1].stat().st_mtime_ns for p in reports):
        files.update({prefix + p.name: p for p in reports})
    return files, tuple((name, path.stat().st_mtime_ns) for name, path in files.items())


def bundle_snapshot(files):
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, name)
    return buffer.getvalue()


def snapshot_is_on_github(repository, payload):
    url = f"https://codeload.github.com/{repository}/zip/refs/heads/colab-results?verify={int(time.time())}"
    with urlopen(url, timeout=45) as response:
        remote = response.read()
    with ZipFile(BytesIO(remote)) as actual, ZipFile(BytesIO(payload)) as expected:
        names = {name.split("/", 1)[1]: name for name in actual.namelist() if "/" in name}
        return all(name in names and actual.read(names[name]) == expected.read(name) for name in expected.namelist())


def monitor_relay(report_process, report_dir, report_log, game_id, period, repository, connection_path):
    from google.colab import runtime
    from IPython.display import clear_output

    connection = json.loads(Path(connection_path).read_text(encoding="utf-8"))
    headers = {"Authorization": "Bearer " + connection["token"], "Content-Type": "application/zip"}

    def send(payload, endpoint="/backup"):
        request = Request(connection["url"] + endpoint, data=payload, headers=headers, method="POST")
        with urlopen(request, timeout=30) as response:
            return response.status

    last_state, payload = None, None
    while True:
        exit_code = report_process.poll()
        if not list(report_dir.glob("checkpoints/*/run_config.json")):
            if exit_code is not None:
                print(f"Report exited before creating a run configuration ({exit_code}); releasing GPU.", flush=True)
                runtime.unassign()
                return
            time.sleep(2)
            continue
        files, state = checkpoint_snapshot(report_dir, game_id, period)
        clear_output(wait=True)
        print(f"{sum('chunk-' in name for name in files)} checkpoints; worker exit code {exit_code}", flush=True)
        print("\n".join(report_log.read_text(errors="replace").splitlines()[-10:]), flush=True)
        if state != last_state:
            try:
                candidate = bundle_snapshot(files)
                send(candidate)
                payload, last_state = candidate, state
                print("Checkpoint bundle accepted by GitHub publishing relay.", flush=True)
            except (OSError, ValueError) as error:
                print(f"Backup relay retry pending: {type(error).__name__}", flush=True)
        if exit_code is not None and state == last_state and payload is not None:
            try:
                if snapshot_is_on_github(repository, payload):
                    print("All available files verified on GitHub. Releasing GPU.", flush=True)
                    try:
                        send(b"", "/finish")
                    except OSError:
                        print("Relay shutdown acknowledgement unavailable; GitHub backup is verified.", flush=True)
                    finally:
                        runtime.unassign()
                    return
                print("Waiting for the GitHub commit to appear.", flush=True)
            except (OSError, ValueError, BadZipFile) as error:
                print(f"GitHub verification retry pending: {type(error).__name__}", flush=True)
        time.sleep(60 if exit_code is None else 15)
