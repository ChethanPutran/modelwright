"""The evaluation report as a PDF: summary, headline metrics, per-class table, confusion matrix, insights, mistakes."""

from __future__ import annotations

from typing import Any

from matplotlib.axes import Axes

from backend.core.features.reports.pdf import PdfDocument

MAX_MATRIX_CLASSES = 30  # beyond this the matrix is unreadable on a page; the table still lists every class
MATRIX_CELL_INCHES = 0.32
MAX_MISTAKES = 10
MAX_ANNOTATED_CLASSES = 12  # cell counts are written into matrices up to this size


def _matrix(axes: Axes, labels: list[str], matrix: list[list[int]]) -> None:
    axes.imshow(matrix, cmap="Blues")
    axes.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7)
    axes.set_yticks(range(len(labels)), labels, fontsize=7)
    axes.set_xlabel("Predicted", fontsize=8)
    axes.set_ylabel("True", fontsize=8)
    peak = max((max(row) for row in matrix if row), default=0)
    if len(labels) <= MAX_ANNOTATED_CLASSES:
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                axes.text(
                    j,
                    i,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if peak and value > peak / 2 else "black",
                )


def _tested_on(summary: dict[str, Any]) -> str:
    where = summary.get("dataset_name") or ""
    return f"Played in {where}" if summary.get("task") == "policy" else f"{where} · {summary.get('split')} split"


def render_evaluation_report(report: dict[str, Any]) -> bytes:
    """``report`` is the EvaluationReport view (``EvaluationReports.get``)."""
    summary = report["summary"]
    name = summary.get("model_name")
    policy = summary.get("task") == "policy"
    unnamed = f"the policy for {summary.get('dataset_name')}" if policy else summary.get("model_uri") or "model"
    model = f"{name} v{summary['model_version']}" if name else unnamed
    doc = PdfDocument(f"Evaluation report {summary['report_id'][:8]}", "Modelwright evaluation report")
    doc.heading_block(f"Evaluation of {model}", _tested_on(summary))
    doc.facts(
        [
            ("Report", str(summary["report_id"])),
            ("Model", str(summary.get("model_uri") or "")),
            ("Environment", str(summary.get("dataset_name") or ""))
            if policy
            else ("Dataset", str(summary.get("dataset_uri") or "")),
            ("Samples", f"{summary.get('samples', 0):,} {summary.get('sample_unit') or ''}".strip()),
            ("Task", str(summary.get("task") or "")),
            ("Run", f"#{summary['run_number']}" if summary.get("run_number") else str(summary.get("execution_id"))),
            ("Created", str(summary.get("created_at") or "")),
        ]
    )
    if report.get("tiles"):
        doc.heading("Metrics")
        baseline = report.get("baseline")
        header = ["Metric", "Value"] + (["Change"] if baseline else [])
        rows = []
        for tile in report["tiles"]:
            decimals = int(tile.get("decimals") or 3)
            row = [tile["label"], f"{tile['value']:.{decimals}f}"]
            if baseline:
                row.append(f"{tile['delta']:+.{decimals}f}" if tile.get("delta") is not None else "")
            rows.append(row)
        doc.table(header, rows, [0.5, 0.25, 0.25] if baseline else [0.6, 0.4])
        if baseline:
            doc.paragraph(f"Changes are against report {baseline['report_id']}.", color="#5f6368")
    if report.get("insights"):
        doc.heading("Insights")
        doc.bullets(report["insights"])
    if policy and report.get("slices"):
        labels = {t["key"]: t["label"] for t in report["tiles"]}
        keys = list(report["slices"][0]["metrics"])
        doc.heading("By condition")
        doc.table(
            ["Condition", "Episodes", *(labels.get(k, k) for k in keys)],
            [[s["name"], s["samples"], *(f"{s['metrics'][k]:.3f}" for k in keys)] for s in report["slices"]],
            [0.34, 0.12, *([0.54 / len(keys)] * len(keys))],
        )
    if report.get("per_class"):
        doc.heading("Per class")
        doc.table(
            ["Class", "Support", "Precision", "Recall", "F1"],
            [
                [c["name"], c["support"], f"{c['precision']:.3f}", f"{c['recall']:.3f}", f"{c['f1']:.3f}"]
                for c in report["per_class"]
            ],
            [0.4, 0.15, 0.15, 0.15, 0.15],
        )
    matrix = report.get("confusion_matrix")
    if matrix and 0 < len(matrix["labels"]) <= MAX_MATRIX_CLASSES:
        doc.heading("Confusion matrix")
        size = min(5.5, max(2.0, MATRIX_CELL_INCHES * len(matrix["labels"])))
        doc.chart(size, lambda axes: _matrix(axes, matrix["labels"], matrix["matrix"]), width=size + 1.0)
    outputs = report.get("text_outputs") or []
    if outputs:
        doc.heading("Sample outputs")
        doc.table(
            ["Input", "Expected", "Output"],
            [[o["input"], " / ".join(o["expected"]), o["output"]] for o in outputs],
            [0.34, 0.33, 0.33],
        )
    mistakes = report.get("mistakes_preview") or []
    if mistakes:
        doc.heading(f"Most confident mistakes ({report.get('mistakes_total', len(mistakes))} in all)")
        doc.table(
            ["Sample", "True", "Predicted", "Confidence"],
            [
                [
                    m.get("file") or m.get("sample_id"),
                    m.get("true_class"),
                    m.get("predicted_class"),
                    f"{float(m.get('confidence') or 0):.2f}",
                ]
                for m in mistakes[:MAX_MISTAKES]
            ],
            [0.4, 0.2, 0.2, 0.2],
        )
    return doc.bytes()
