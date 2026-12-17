# video-to-spadl

Turn a football video into a timestamped, SPADL-style action report with T-DEED and Eagle.

## Run a half in Colab

Open [video_to_spadl_colab.ipynb](video_to_spadl_colab.ipynb) in a GPU runtime. Upload a match video to `/content/` and set `VIDEO_FILE`, or set `VIDEO_URL` to an authorized direct file download. Set `KICKOFF_VIDEO_TIME` to the start of the half in that file. The default example is the 2022 World Cup final, Argentina–France. StatsBomb records the first half through 52:34.569, including stoppage time. If your file places the halftime whistle elsewhere, set `HALF_END_VIDEO_TIME` as well. A short run can be selected with `RUN_SMOKE_TEST`.

The pipeline processes one 30-second interval at a time with six seconds of surrounding video on either side. Model processes exit after each chunk to release memory. The consolidated `spadl.xlsx`, `actions.csv`, and `events.json` use one half-relative timeline. The workbook records tracking failures, uncertain detections, and the scope of team and player IDs.

The notebook runs without mounting Google Drive. To save checkpoints and reports across Colab VM resets, grant access to a Colab Secret named `SPADL_GITHUB_TOKEN` with a credential that can write to the repository. A repository-scoped token uses **Contents: Read and write**. GitHub documents the token options for [collaborators on public repositories](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens). Generated files go under `output/colab/` on the `colab-results` branch. Resume with the same video bytes and analysis settings. The CLI accepts the same credential as an environment variable when using `--github-repository`.

The [StatsBomb first-half reference report](output/world-cup-2022-final-first-half-reference.csv) contains all 1,751 period-one annotations from [StatsBomb Open Data, match 3869685](https://github.com/hudl/open-data/blob/master/data/events/3869685.json). [FIFA's official replay](https://www.youtube.com/watch?v=RgqKdplLIk4) can be used to locate kickoff and halftime. [OpenSportsLab lists a downloadable broadcast file for the final](https://huggingface.co/datasets/OpenSportsLab/rule-based-headers-FWC2022), subject to dataset approval. The Colab workbook compares shared event classes with the reference using one-to-one timestamp matching and reports precision, recall, and timing error.

Colab source is under [`colab/`](colab/). After changing it, run `python -m colab.make_notebook` to regenerate the standalone notebook.
