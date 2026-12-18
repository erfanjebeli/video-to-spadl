"""Export a contiguous, checkpoint-backed progress report without running a model."""

import json
from pathlib import Path


def export_progress(checkpoints: Path, reference_path: Path):
    import pandas as pd

    from colab.half_report import FPS, atomic_json, merge_chunks
    from colab.reference import comparison

    config = json.loads((checkpoints / "run_config.json").read_text(encoding="utf-8"))
    results = []
    for path in sorted(checkpoints.glob("chunk-*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        expected = results[-1]["chunk"]["core_stop"] if results else 0
        if result["chunk"]["core_start"] != expected:
            break
        results.append(result)
    if not results:
        return

    actions, coverage, removed = merge_chunks(results, config["start"])
    duration = results[-1]["chunk"]["core_stop"] / FPS
    reference = pd.read_csv(reference_path)
    scores, matches = comparison(actions, reference, duration, 1.0)
    predictions = int(scores.predictions.sum())
    actual = int(scores.reference_events.sum())
    matched = int(scores.matched.sum())
    summary = {
        "report_stage": "checkpoint_progress",
        "analyzed_seconds": duration,
        "target_seconds": round((config["end"] - config["start"]) * FPS) / FPS,
        "chunks": len(coverage),
        "detections": len(actions),
        "seam_duplicates_removed": removed,
        "detections_with_pitch_location": int(actions.start_x.notna().sum()),
        "tracking_status_counts": {key: int(value) for key, value in coverage.tracking_status.value_counts().items()},
        "evaluation_tolerance_seconds": 1.0,
        "comparable_predictions": predictions,
        "comparable_statsbomb_events": actual,
        "matched": matched,
        "precision": matched / predictions if predictions else None,
        "recall": matched / actual if actual else None,
        "f1": 2 * matched / (predictions + actual) if predictions + actual else None,
    }
    output = checkpoints.parent / "progress"
    output.mkdir(exist_ok=True)
    actions.to_csv(output / "actions.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(output / "evaluation.csv", index=False)
    coverage.to_csv(output / "coverage.csv", index=False)
    with pd.ExcelWriter(output / "report.xlsx", engine="openpyxl") as workbook:
        for name, frame in (("actions", actions), ("coverage", coverage), ("evaluation", scores),
                            ("compared_events", matches)):
            frame.to_excel(workbook, sheet_name=name, index=False, freeze_panes=(1, 1))
            workbook.sheets[name].auto_filter.ref = workbook.sheets[name].dimensions
    atomic_json(output / "summary.json", summary)
