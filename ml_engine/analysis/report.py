
import json
import os
from datetime import datetime, timezone

import pandas as pd


def generate_analysis_report(
    dataset_analysis=None,
    data_validation=None,
    feature_importance=None,
    permutation_importance=None,
    model_validation=None,
    evaluation_metrics=None,
    experiment=None
):
    """
    Generate a comprehensive ModelLab analysis report.
    """

    report = {
        "report_title": "ModelLab Analysis Report",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_analysis": dataset_analysis,
        "data_validation": data_validation,
        "feature_importance": feature_importance,
        "permutation_importance": permutation_importance,
        "model_validation": model_validation,
        "evaluation_metrics": evaluation_metrics,
        "experiment": experiment
    }

    return report


def export_json_report(report, file_path):
    """
    Export report as JSON.
    """

    directory = os.path.dirname(file_path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(file_path, "w") as file:
        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    return file_path


def export_csv_report(report, file_path):
    """
    Export available numerical and tabular report data as CSV.
    """

    directory = os.path.dirname(file_path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    rows = []

    metrics = report.get("evaluation_metrics") or {}

    for metric, value in metrics.items():
        if isinstance(value, (int, float)):
            rows.append({
                "section": "Evaluation Metrics",
                "name": metric,
                "value": value
            })

    importance = report.get("feature_importance")

    if isinstance(importance, pd.DataFrame):
        for _, row in importance.iterrows():
            rows.append({
                "section": "Feature Importance",
                "name": row["feature"],
                "value": row["importance"]
            })

    permutation = report.get("permutation_importance")

    if isinstance(permutation, pd.DataFrame):
        for _, row in permutation.iterrows():
            rows.append({
                "section": "Permutation Importance",
                "name": row["feature"],
                "value": row["importance_mean"]
            })

    validation = report.get("model_validation") or {}

    for section in ("train_metrics", "test_metrics"):
        for metric, value in validation.get(section, {}).items():
            rows.append({
                "section": section,
                "name": metric,
                "value": value
            })

    pd.DataFrame(
        rows,
        columns=["section", "name", "value"]
    ).to_csv(file_path, index=False)

    return file_path


def export_text_report(report, file_path):
    """
    Export a readable text report.
    """

    directory = os.path.dirname(file_path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    lines = [
        report.get("report_title", "ModelLab Report"),
        "=" * 50,
        f"Generated: {report.get('generated_at', 'N/A')}",
        ""
    ]

    for section, content in report.items():
        if section in ("report_title", "generated_at"):
            continue

        lines.append(section.replace("_", " ").title())
        lines.append("-" * 40)

        if isinstance(content, pd.DataFrame):
            lines.append(content.to_string(index=False))
        else:
            lines.append(json.dumps(content, indent=4, default=str))

        lines.append("")

    with open(file_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    return file_path