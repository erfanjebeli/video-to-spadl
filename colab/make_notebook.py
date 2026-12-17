"""Regenerate the standalone notebook from the adjacent Python modules."""

import base64
import json
import textwrap
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("build_table.py", "colab/half_report.py", "colab/github_results.py", "colab/model_worker.py",
           "colab/reference.py", "colab/setup_models.py")


def cell(id_, kind, text, **metadata):
    fields = {"execution_count": None, "outputs": []} if kind == "code" else {}
    return {"id": id_, "cell_type": kind, "metadata": metadata,
            "source": text.strip().splitlines(keepends=True), **fields}


def make_notebook():
    sources = {name: (ROOT / name).read_text(encoding="utf-8") for name in SOURCES}
    payload = base64.b64encode(zlib.compress(json.dumps(sources).encode(), level=9)).decode()
    body = [
        cell("about", "markdown", """
# Video to SPADL · 2022 World Cup final, first half

Run T-DEED for event marks and Eagle for estimated pitch locations and track IDs. The default benchmark is Argentina–France on 18 December 2022, StatsBomb match `3869685`. The annotated first half runs from kickoff to **52:34.569**, including stoppage time.

1. Choose a GPU in **Runtime → Change runtime type**. Upload a match video with Colab's Files sidebar and set `VIDEO_FILE`, or set `VIDEO_URL` to an authorized direct file download. [FIFA's public replay](https://www.youtube.com/watch?v=RgqKdplLIk4) is a viewing link. [OpenSportsLab's research dataset](https://huggingface.co/datasets/OpenSportsLab/rule-based-headers-FWC2022) lists a file for the final and requires approved access.
2. Set `KICKOFF_VIDEO_TIME` from the video timeline. A kickoff-aligned file can use zero. Use `HALF_END_VIDEO_TIME` if the recording's halftime whistle differs from the default.
3. Run setup and the report cell. `RUN_SMOKE_TEST` limits the run to the first 30 seconds. Outputs appear under `/content/`. To preserve them across VM resets, grant this notebook access to the Colab Secret `SPADL_GITHUB_TOKEN`, using a credential with write access to the repository. Keep the same input bytes and analysis settings to resume saved chunks. Checkpoints and reports appear on the public `colab-results` branch.

Event annotations are supplied by [StatsBomb Open Data](https://github.com/hudl/open-data/blob/master/data/events/3869685.json). The evaluation compares shared labels on the selected timeline. The workbook identifies the source of each event table.
        """),
        cell("config", "code", """
from pathlib import Path
import os
import shutil
import subprocess
import sys
from urllib.request import urlopen

from google.colab import userdata

VIDEO_FILE = Path('/content/argentina-france-2022.mp4')
VIDEO_URL = ''                # Optional direct video file URL
OUTPUT = Path('/content/argentina-france-2022-first-half')
MODEL_CACHE = Path('/content/video-model-cache')
MODEL_ROOT = Path('/content/video-models')
PROJECT = Path('/content/video-to-spadl-colab')
GITHUB_REPOSITORY = 'erfanjebeli/video-to-spadl'  # Set to '' for local results only

KICKOFF_VIDEO_TIME = 0.0   # Seconds from beginning of the video file
HALF_END_VIDEO_TIME = None # Replace with the whistle time in seconds if needed
REFERENCE_HALF_SECONDS = 52 * 60 + 34.569
MATCH_ID = 3869685
PERIOD = 1
GAME_ID = 'argentina-france-2022'

CHUNK_SECONDS = 30
CONTEXT_SECONDS = 6
DETECTION_THRESHOLD = 0.30
TDEED_BATCH_SIZE = 1
MATCH_TOLERANCE_SECONDS = 1.0
REFERENCE_CLOCK_OFFSET = 0.0  # StatsBomb period clock at KICKOFF_VIDEO_TIME
SPOT_ONLY = False             # True runs only T-DEED without Eagle tracking
RETRY_FAILED_TRACKING = False
RUN_SMOKE_TEST = False

end_time = HALF_END_VIDEO_TIME if HALF_END_VIDEO_TIME is not None else KICKOFF_VIDEO_TIME + REFERENCE_HALF_SECONDS
if VIDEO_URL and not VIDEO_FILE.is_file():
    VIDEO_FILE.parent.mkdir(parents=True, exist_ok=True)
    partial = VIDEO_FILE.with_suffix(VIDEO_FILE.suffix + '.download')
    with urlopen(VIDEO_URL, timeout=60) as response:
        content_type = response.headers.get_content_type()
        if not (content_type.startswith('video/') or content_type == 'application/octet-stream'):
            raise ValueError(f'VIDEO_URL must return a downloadable video file. Received {content_type}.')
        with partial.open('wb') as file:
            shutil.copyfileobj(response, file)
    partial.replace(VIDEO_FILE)
if not VIDEO_FILE.is_file():
    raise FileNotFoundError(f'Upload your match file to {VIDEO_FILE} or provide its direct download URL.')

github_token = None
if GITHUB_REPOSITORY:
    try:
        github_token = userdata.get('SPADL_GITHUB_TOKEN')
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        print('GitHub sync is off. Results will be saved in this Colab VM.')
        """),
        cell("install", "code", """
#@title Install the models and notebook code
# Embedded source generated from build_table.py and the colab/ modules.
import base64
import json
import zlib

payload = '''
""" + '\n'.join(textwrap.wrap(payload, width=100)) + """
'''
for name, source in json.loads(zlib.decompress(base64.b64decode(payload))).items():
    target = PROJECT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding='utf-8')

setup = [sys.executable, '-m', 'colab.setup_models', '--root', str(MODEL_ROOT), '--cache', str(MODEL_CACHE)]
if SPOT_ONLY:
    setup.append('--spot-only')
subprocess.run(setup, cwd=PROJECT, check=True)
        """, cellView="form"),
        cell("run", "code", """
def run_report(output, end):
    command = [sys.executable, '-u', '-m', 'colab.half_report', '--video', str(VIDEO_FILE),
               '--start', str(KICKOFF_VIDEO_TIME), '--end', str(end), '--output', str(output),
               '--scratch', '/content/video-to-spadl-work', '--tdeed', str(MODEL_ROOT / 'T-DEED'),
               '--eagle', str(MODEL_ROOT / 'Eagle'), '--period', str(PERIOD), '--game-id', GAME_ID,
               '--chunk-seconds', str(CHUNK_SECONDS), '--context-seconds', str(CONTEXT_SECONDS),
               '--batch-size', str(TDEED_BATCH_SIZE), '--threshold', str(DETECTION_THRESHOLD),
               '--tolerance', str(MATCH_TOLERANCE_SECONDS), '--clock-offset', str(REFERENCE_CLOCK_OFFSET)]
    if MATCH_ID is not None:
        command += ['--match-id', str(MATCH_ID)]
    if SPOT_ONLY:
        command.append('--spot-only')
    if RETRY_FAILED_TRACKING:
        command.append('--retry-tracking')
    environment = os.environ.copy()
    if GITHUB_REPOSITORY and github_token:
        command += ['--github-repository', GITHUB_REPOSITORY]
        environment['SPADL_GITHUB_TOKEN'] = github_token
    subprocess.run(command, cwd=PROJECT, check=True, env=environment)

report_dir = OUTPUT / 'smoke-test' if RUN_SMOKE_TEST else OUTPUT
run_report(report_dir, min(end_time, KICKOFF_VIDEO_TIME + 30) if RUN_SMOKE_TEST else end_time)
        """),
        cell("output", "code", """
import json
import pandas as pd
from IPython.display import display

summary = json.loads((report_dir / 'spadl.notes.json').read_text())
display(summary)
workbook_path = report_dir / 'spadl.xlsx'
with pd.ExcelFile(workbook_path) as workbook:
    display(pd.read_excel(workbook, sheet_name='actions', nrows=15)[
        ['time_seconds', 'type_name', 'tdeed_confidence', 'team_track_key', 'player_track_key', 'review_reasons']])
    if 'evaluation' in workbook.sheet_names:
        display(pd.read_excel(workbook, sheet_name='evaluation'))
print(f'Workbook, CSV and detection JSON are saved in {report_dir}')
        """),
        cell("interpret", "markdown", """
## Reading the output

- `actions` contains an ordered event timeline relative to the selected kickoff, plus source-video timestamps and review flags. Pitch locations depend on the camera view and calibrated ball evidence. Team and player track keys are local to the chunk.
- `chunk_coverage` shows the processed interval and tracking result for each chunk. If Eagle fails on a chunk, the available T-DEED timestamps still appear. Enable `RETRY_FAILED_TRACKING` to refresh those chunks.
- `evaluation` reports precision, recall, F1 and mean absolute time error. `compared_events` shows matched, missed and extra detections. The matching tolerance is one second by default. The comparison covers passes (including high passes), crosses, throw-ins, free-kick passes, shots and goals. StatsBomb timestamps goals at the shot. The reference pass count excludes corners, goal kicks and kickoffs.
- The reference requires a continuous clock from the selected kickoff. Replays and camera cuts can still produce extra detections. Use the comparison and the low-confidence or missing-field flags to review them.
        """),
    ]
    notebook = {"cells": body, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "video_to_spadl_colab.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make_notebook()
