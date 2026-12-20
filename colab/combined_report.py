"""Build an Overleaf-ready combined benchmark report from measured results."""

import argparse
import json
from pathlib import Path

import pandas as pd


def percent(value):
    return "--" if value is None or pd.isna(value) else f"{100 * value:.1f}\\%"


def metres(value):
    return "--" if value is None or pd.isna(value) else f"{value:.2f}"


def make_report(folder):
    data = json.loads((folder / "combined_summary.json").read_text(encoding="utf-8"))
    raw, held = (data["evaluation"][key] for key in ("raw_full", "calibrated_holdout"))
    coverage = data["tracking_status_counts"]
    partial = bool(coverage.get("pending", 0) or coverage.get("failed", 0))
    latex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=22mm]{geometry}
\usepackage{booktabs,array,xcolor,hyperref}
\definecolor{navy}{HTML}{193B53}
\definecolor{teal}{HTML}{176D70}
\hypersetup{colorlinks=true,urlcolor=teal,linkcolor=navy}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\renewcommand{\arraystretch}{1.15}
\begin{document}
{\small\color{teal}\textbf{VIDEO-TO-SPADL \hfill COMBINED PIPELINE BENCHMARK}}\par
\vspace{5pt}\hrule\vspace{10pt}
{\LARGE\bfseries\color{navy} Evaluating T-DEED and Eagle Together\\on Football Broadcast Video\par}
{\large Argentina--France, first half of the 2022 World Cup final\par}
\section{Objective and scope}
The previous experiment measured temporal event spotting. This continuation evaluates the integrated pipeline, including the ball's estimated pitch location and the acting team's identity. T-DEED supplies candidate event types and times; Eagle supplies player, ball and pitch information. The unchanged timing predictions and the pinned StatsBomb match 3869685 reference are reused.\par
"""
    latex += (f"The analyzed video spans {data['analyzed_seconds']:.2f} seconds, across {data['chunks']} chunks, "
              f"and contains {data['detections']:,} retained detections. Eagle completed {coverage.get('ok', 0)} chunks, "
              f"with {coverage.get('no_detections', 0)} empty, {coverage.get('pending', 0)} pending and {coverage.get('failed', 0)} failed. "
              f"The action table contains {data['actions_with_pitch_location']} estimated start locations, "
              f"{data['actions_with_named_team']} named teams and {data['actions_with_local_player_track']} local player tracks.\n")
    if partial:
        latex += (f"\\textbf{{Interim snapshot.}} The contiguous completed tracking interval extends to "
                  f"{data.get('tracked_prefix_seconds', 0):.2f} seconds; {coverage.get('pending', 0)} chunks remain. "
                  "The full-half scores therefore include events whose spatial or identity fields are still pending. "
                  "A separate tracked-interval comparison below measures performance within the completed coverage.\n")
    latex += r"""
\section{Engineering changes and evaluation protocol}
The first eight tracking chunks used the earlier Eagle integration. Subsequent sessions restored completed checkpoints and tracked the remaining chunks. The optimized worker uses all 25 video frames per second, removes redundant keypoint inference when a cached result exists, batches object detection in groups of up to four frames with CUDA-memory fallback, and maintains sequential tracker updates. A bounded CPU producer prepares upcoming clips while the GPU processes the current clip. Per-chunk checkpoint metadata identifies the tracking profile. For newly optimized chunks, a conservative shirt-color vote assigns Argentine light kits and French navy kits to named teams when sufficient consistent evidence is available.

We compare the six shared event labels by one-to-one time matching with a one-second tolerance. For spatial evaluation, StatsBomb 120-by-80 coordinates are scaled to a 105-by-68-metre pitch. Eagle's native coordinate system is normalized using its predicted defending-goal side. Strict start-location error is computed only when a reference location, a predicted location and an orientation are available. An orientation-oracle diagnostic allows either 180-degree orientation and is an optimistic lower bound on position error. The joint metrics require a valid temporal match and location within five or ten metres; the strictest reported joint criterion also requires the correct named team. Missing required fields count as unsuccessful joint matches. Player naming requires a separate identity mechanism; local track IDs measure association coverage.
\clearpage
\section{Quantitative results}
\begin{table}[h!]\centering\small
\caption{Temporal and joint event evaluation. The first column covers the whole half with the original clock. The second uses the previously selected +1.5 second offset on the held-out interval beginning at 10:05.}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} lrr @{} }\toprule
Metric & Full half & Calibrated holdout \\\midrule
"""
    rows = [
        ("Comparable predictions", raw["predictions"], held["predictions"]),
        ("Reference instances", raw["reference_events"], held["reference_events"]),
        ("Temporal matches", raw["matched"], held["matched"]),
        ("Temporal precision", percent(raw["timing_precision"]), percent(held["timing_precision"])),
        ("Temporal recall", percent(raw["timing_recall"]), percent(held["timing_recall"])),
        ("Temporal F1", percent(raw["timing_f1"]), percent(held["timing_f1"])),
        ("Matched events with estimated start", raw["spatial_prediction_available"], held["spatial_prediction_available"]),
        ("Strict orientation-evaluable start locations", raw["start_location"]["count"], held["start_location"]["count"]),
        ("Strict mean start error (m)", metres(raw["start_location"]["mean_m"]), metres(held["start_location"]["mean_m"])),
        ("Strict mean end error (m)", metres(raw["end_location"]["mean_m"]), metres(held["end_location"]["mean_m"])),
        ("Orientation-oracle mean start error (m)", metres(raw["orientation_oracle_start_location"]["mean_m"]), metres(held["orientation_oracle_start_location"]["mean_m"])),
        ("Named-team evaluable matches", raw["team_evaluable"], held["team_evaluable"]),
        ("Correct named teams", raw["team_correct"], held["team_correct"]),
        ("Conditional team accuracy", percent(raw["team_accuracy_conditional"]), percent(held["team_accuracy_conditional"])),
        ("Named-player evaluable matches", raw["player_evaluable"], held["player_evaluable"]),
        ("Joint time + location within 5 m (F1)", percent(raw["joint_location_5m"]["f1"]), percent(held["joint_location_5m"]["f1"])),
        ("Joint time + location within 10 m (F1)", percent(raw["joint_location_10m"]["f1"]), percent(held["joint_location_10m"]["f1"])),
        ("Joint time + 10 m location + team (F1)", percent(raw["joint_team_location_10m"]["f1"]), percent(held["joint_team_location_10m"]["f1"])),
    ]
    latex += "\n".join(f"{label} & {a} & {b} \\\\" for label, a, b in rows)
    latex += r"""
\bottomrule\end{tabular*}\end{table}
The temporal scores measure the T-DEED event predictions. Joint scores measure the extra requirements of the integrated output. The conditional position and team statistics are accompanied by their denominators so missing information remains visible. The endpoint estimate follows the next retained event in the same chunk within four seconds; it is therefore an approximation when compared with the annotated pass or shot endpoint.

\section{Held-out results by event class}
\begin{table}[h!]\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} lrrrrr @{} }\toprule
Class & Pred. & Ref. & Time match & Time + 10 m & + Team \\\midrule
"""
    classes = pd.read_csv(folder / "calibrated_holdout_classes.csv")
    latex += "\n".join(f"{row.label.title()} & {int(row.predictions)} & {int(row.reference_events)} & {int(row.matched)} & {int(row.joint_location_10m)} & {int(row.joint_team_location_10m)} \\\\" for row in classes.itertuples())
    latex += r"""
\bottomrule\end{tabular*}\end{table}
\clearpage
"""
    if partial and "tracked_prefix_holdout" in data["evaluation"]:
        prefix, prefix_held = (data["evaluation"][key] for key in ("tracked_prefix_raw", "tracked_prefix_holdout"))
        latex += r"""\section{Completed tracking interval}
The table restricts the comparison to the contiguous completed tracking coverage. The calibrated column starts at 10:05 and uses the same previously selected offset. This makes the interim spatial score interpretable without the unprocessed tail of the half.
\begin{table}[h!]\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} lrr @{} }\toprule
Metric & Raw clock & Calibrated holdout \\\midrule
"""
        prefix_rows = [
            ("Comparable predictions", prefix["predictions"], prefix_held["predictions"]),
            ("Reference instances", prefix["reference_events"], prefix_held["reference_events"]),
            ("Temporal matches", prefix["matched"], prefix_held["matched"]),
            ("Temporal F1", percent(prefix["timing_f1"]), percent(prefix_held["timing_f1"])),
            ("Start location available on matched event", prefix["spatial_prediction_available"], prefix_held["spatial_prediction_available"]),
            ("Strict oriented start locations", prefix["start_location"]["count"], prefix_held["start_location"]["count"]),
            ("Strict mean start error (m)", metres(prefix["start_location"]["mean_m"]), metres(prefix_held["start_location"]["mean_m"])),
            ("Named-team evaluable matches", prefix["team_evaluable"], prefix_held["team_evaluable"]),
            ("Correct named teams", prefix["team_correct"], prefix_held["team_correct"]),
            ("Conditional team accuracy", percent(prefix["team_accuracy_conditional"]), percent(prefix_held["team_accuracy_conditional"])),
            ("Joint time + 10 m location (F1)", percent(prefix["joint_location_10m"]["f1"]), percent(prefix_held["joint_location_10m"]["f1"])),
            ("Joint time + 10 m location + team (F1)", percent(prefix["joint_team_location_10m"]["f1"]), percent(prefix_held["joint_team_location_10m"]["f1"])),
        ]
        latex += "\n".join(f"{label} & {a} & {b} \\\\" for label, a, b in prefix_rows)
        latex += r"""
\bottomrule\end{tabular*}\end{table}
"""
        latex += r"""
\subsection{Class-level results on the completed, calibrated interval}
\begin{table}[h!]\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} lrrrrrr @{} }\toprule
Class & Pred. & Ref. & Matches & F1 & Team correct/avail. & Joint \\\midrule
"""
        prefix_classes = pd.read_csv(folder / "tracked_prefix_holdout_classes.csv")
        latex += "\n".join(f"{row.label.title()} & {int(row.predictions)} & {int(row.reference_events)} & {int(row.matched)} & {percent(row.f1)} & {int(row.team_correct)}/{int(row.team_evaluable)} & {int(row.joint_team_location_10m)} \\\\" for row in prefix_classes.itertuples())
        latex += r"""
\bottomrule\end{tabular*}\end{table}
The final column requires a temporal match, a correctly oriented location within ten metres and a correct named team.\par
"""
    else:
        prefix_held = held
    latex += r"""
\clearpage
\section{Interpretation of spatial and team results}
"""
    latex += (f"In the calibrated {'completed interval' if partial else 'holdout'}, {prefix_held['matched']} event instances match temporally. "
              f"Of these, {prefix_held['spatial_prediction_available']} have an estimated start location and "
              f"{prefix_held['start_location']['count']} also have a predicted orientation. "
              f"The strict mean start error is {metres(prefix_held['start_location']['mean_m'])} m. "
              f"Allowing either 180-degree orientation based on the reference gives an optimistic mean error of "
              f"{metres(prefix_held['orientation_oracle_start_location']['mean_m'])} m on {prefix_held['orientation_oracle_start_location']['count']} events. "
              f"On the same strictly evaluable pairs, the orientation-oracle mean falls to "
              f"{metres(prefix_held['orientation_oracle_on_strict_pairs']['mean_m'])} m; "
              f"{prefix_held['orientation_rescued_within_10m']} strict errors above ten metres fall within ten metres under the alternative orientation. "
              "This identifies pitch orientation and coverage as important bottlenecks. The oracle is a diagnostic based on the reference and cannot be used as a deployable score.\n\n")
    latex += (f"The team classifier correctly identifies {prefix_held['team_correct']} of {prefix_held['team_evaluable']} evaluable team labels "
              f"({percent(prefix_held['team_accuracy_conditional'])} conditional accuracy). "
              f"Only {prefix_held['joint_team_location_10m']['matched']} predictions satisfy the strict timing, location and team criterion "
              f"(joint F1 {percent(prefix_held['joint_team_location_10m']['f1'])}). "
              f"Joint precision is {percent(prefix_held['joint_team_location_10m']['precision'])} and joint recall is "
              f"{percent(prefix_held['joint_team_location_10m']['recall'])}. "
              "The gap between temporal F1 and the joint score quantifies the limitations of the combined pipeline.\n")
    if not partial and data["detections"]:
        count = data["detections"]
        latex += (f"Across all {count:,} retained detections, estimated pitch location coverage is "
                  f"{percent(data['actions_with_pitch_location'] / count)}, named team coverage is "
                  f"{percent(data['actions_with_named_team'] / count)}, and local player track coverage is "
                  f"{percent(data['actions_with_local_player_track'] / count)}. "
                  "The T-DEED event times were reused, so the temporal F1 remains the same as the timing-only benchmark.\n")
    latex += r"""
\subsection{Full-half unadjusted event-by-event class comparison}
\begin{table}[h!]\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} lrrrrrr @{} }\toprule
Class & Pred. & Ref. & Matches & Precision & Recall & F1 \\\midrule
"""
    raw_classes = pd.read_csv(folder / "raw_full_classes.csv")
    latex += "\n".join(f"{row.label.title()} & {int(row.predictions)} & {int(row.reference_events)} & {int(row.matched)} & {percent(row.precision)} & {percent(row.recall)} & {percent(row.f1)} \\\\" for row in raw_classes.itertuples())
    latex += r"""
\bottomrule\end{tabular*}\end{table}
\section{Priorities for improvement}
\begin{enumerate}
\item Resolve pitch orientation independently by combining broadcast camera geometry, a stable team-to-defending-goal mapping and visible pitch landmarks; validate the mapping on held-out annotated frames.
\item Increase spatial coverage at the detected event frames through reliable ball localization, camera-cut/replay filtering and homography validation. Compare predictions with and without these safeguards on the same clips.
\item Refine team mapping with calibrated jersey-color evidence over longer track segments, and link local track IDs to named players using jersey-number recognition and lineup information.
\item Validate the event endpoint estimation against the true reception or shot endpoint. Retain the joint metric with missing fields counted as unsuccessful, and evaluate multiple matches with an independently calibrated clock.
\end{enumerate}
\clearpage
"""
    session_path = folder / "run_session_snapshot.json"
    if session_path.is_file():
        session = json.loads(session_path.read_text(encoding="utf-8-sig"))
        if "worker_elapsed_seconds" in session:
            elapsed = session["worker_elapsed_seconds"] / 60
            elapsed_description = "The worker elapsed time"
        else:
            elapsed = session["backup_elapsed_seconds"] / 60
            elapsed_description = "The elapsed time between the first and final checkpoint backup"
        rate = elapsed / session["new_tracking_chunks"]
        latex += (r"\section{Continuation session and compute resources}" + "\n" +
                  f"The resumed session on {session['date']} processed {session['new_tracking_chunks']} additional chunks, "
                  f"bringing tracking completion from {session['previous_tracking_chunks']} to {session['completed_tracking_chunks']} of 70. "
                  f"{elapsed_description} was {elapsed:.1f} minutes, averaging {rate:.2f} minutes per newly completed chunk "
                  "including decoding, model startup, tracking, team naming and checkpoint generation. ")
        if session.get("first_optimized_frame_processing_seconds") is not None:
            latex += f"The first optimized chunk's frame-processing stage took {session['first_optimized_frame_processing_seconds']} seconds. "
        if session.get("gpu_utilization_sample_percent") is not None:
            latex += f"A live GPU sample measured {session['gpu_utilization_sample_percent']}\\% utilization. "
        if session.get("gpu_memory_sample_mib") is not None:
            latex += f"A live GPU memory sample measured {session['gpu_memory_sample_mib']:,} MiB. "
        elif session.get("gpu_memory_sample_gib") is not None:
            latex += f"A live GPU memory sample measured {session['gpu_memory_sample_gib']:.1f} GiB. "
        latex += "These observations are individual samples. A controlled performance ablation remains to be done. "
        if session["remaining_tracking_chunks"]:
            latex += (f"At the observed end-to-end rate, the {session['remaining_tracking_chunks']} remaining chunks would require approximately "
                      f"{rate * session['remaining_tracking_chunks']:.0f} further minutes, plus setup. The runtime was stopped at the user's request. ")
        else:
            latex += "The remaining tracking chunks were completed and the full combined evaluation was generated. "
        if session.get("gpu_released"):
            latex += "The GPU was released after the checkpoint bundle was verified on GitHub. "
        latex = latex.rstrip() + "\n\n"
        latex += r"""The new implementation is in \texttt{colab/optimize\_eagle.py} (lazy keypoint caching and bounded detector batching), \texttt{colab/team\_identity.py} (shirt-color evidence), \texttt{colab/pipelined\_report.py} (prefetch and team annotation), \texttt{colab/checkpoint\_monitor.py} (verified transfer and GPU release), \texttt{colab/combined\_eval.py} (joint metrics), and \texttt{colab/finish\_combined.py} (automated evaluation and publication). The original T-DEED timings and earlier tracking checkpoints were retained.\par
"""
    token_path = folder / "token_usage_snapshot.json"
    if token_path.is_file():
        tokens = json.loads(token_path.read_text(encoding="utf-8"))
        total, delta = tokens["thread_cumulative"], tokens["resumed_session_delta"]
        latex += (r"\section{AI assistant token usage}" + "\n" +
                  f"Recorded Codex session accounting at {tokens['snapshot_utc'][:19].replace('T', ' ')} UTC. "
                  "The cumulative column covers this project conversation and the continuation column is the difference from the prior session's last recorded total. "
                  "Cache hits account for repeated model context and are a subset of input tokens. Reasoning is a subset of output tokens. "
                  "These figures are recorded API token usage. A billing estimate would require account-specific pricing information.\n")
        latex += r"""\begin{table}[h!]\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} lrr @{}}\toprule
Token category & Cumulative thread & Continuation session \\\midrule
"""
        for label, key in (("Total processed tokens", "total_tokens"), ("Input tokens", "input_tokens"),
                           ("Cached input tokens", "cached_input_tokens"), ("Uncached input tokens", "uncached_input_tokens"),
                           ("Output tokens", "output_tokens"), ("Reasoning output tokens", "reasoning_output_tokens")):
            latex += f"{label} & {total[key]:,} & {delta[key]:,} \\\\\n"
        latex += r"""\bottomrule\end{tabular*}\end{table}
"""
    if session_path.is_file() or token_path.is_file():
        latex += "\\clearpage\n"
    latex += r"""
\section{Limitations and interpretation}
\begin{itemize}
\item Spatial and team evaluation are subject to broadcast camera geometry, replay shots, ball visibility, and the accuracy of the actor-to-ball association. The orientation oracle is a diagnostic; independently inferred orientation is used for strict scoring.
\item The kit-color classifier is specific to this match. Player track IDs are local to individual clips, and named player identity requires an additional jersey-number or lineup association method.
\item The prior 1.5-second offset was selected on the opening ten minutes and assessed only on the same-match holdout. Independent-match validation is needed before adopting an offset globally.
\item The original eight tracking chunks use the earlier integration, whereas resumed chunks use the optimized implementation. A matched-subset ablation of the original and improved integrations would quantify the effect of individual engineering changes.
\end{itemize}
\section{Data and reproducibility}
The full evaluation workbook, event-by-event comparisons, per-class tables and summary are available in the \href{https://github.com/erfanjebeli/video-to-spadl/tree/colab-results/output/colab/argentina-france-2022-period-1/4003cb2007cdc4f7/combined}{combined benchmark directory}. The original temporal report and run configuration remain available on the results branch. The video is the BBC broadcast from the \href{https://archive.org/details/argentina-vs-france-fifa-world-cup-2022-final}{Internet Archive}. The reference is \href{https://github.com/hudl/open-data/blob/0bb2d94a146808c2297936b99b6da8e9b2a05138/data/events/3869685.json}{StatsBomb Open Data match 3869685}. Model implementations are \href{https://github.com/arturxe2/T-DEED}{T-DEED} and \href{https://github.com/nreHieW/Eagle}{Eagle}.
\end{document}
"""
    if partial:
        latex = latex.replace("COMBINED PIPELINE BENCHMARK", "INTERIM COMBINED BENCHMARK", 1)
    (folder / "combined_report.tex").write_text(latex, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    make_report(parser.parse_args().folder)
