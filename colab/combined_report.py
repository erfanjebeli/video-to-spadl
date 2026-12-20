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
    latex += r"""
\section{Engineering changes and evaluation protocol}
The first eight tracking chunks were restored from the previous run. The resumed worker uses all 25 video frames per second, removes redundant keypoint inference when a cached result exists, batches object detection in groups of up to four frames with CUDA-memory fallback, and maintains sequential tracker updates. A bounded CPU producer prepares upcoming clips while the GPU processes the current clip. Per-chunk checkpoint metadata identifies the tracking profile. For the resumed chunks, a conservative shirt-color vote assigns Argentine light kits and French navy kits to named teams when sufficient consistent evidence is available.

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
    (folder / "combined_report.tex").write_text(latex, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    make_report(parser.parse_args().folder)
