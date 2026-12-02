"""PDF evaluation report builder service."""

import io
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ..models import GenerationJob


def build_experiment_pdf_report(job: GenerationJob) -> bytes:
    """Generate a comprehensive PDF evaluation report for a completed GenerationJob."""

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    dataset_name = job.dataset.name if job.dataset else "Built-in Student Academic Dataset"
    dataset_desc = (
        job.dataset.description
        if job.dataset and job.dataset.description
        else "Student academic benchmark dataset."
    )

    elements = [
        Paragraph("Synthetic Tabular Data Research Evaluation Report", styles["Title"]),
        Spacer(1, 8),
        Paragraph("1. Dataset Description & Quality Analysis", styles["Heading2"]),
        Paragraph(f"<b>Dataset:</b> {dataset_name} ({job.training_row_count} training rows)", styles["Normal"]),
        Paragraph(f"<b>Description:</b> {dataset_desc}", styles["Normal"]),
        Paragraph(f"<b>SHA-256 Fingerprint:</b> {job.dataset_fingerprint or 'N/A'}", styles["Normal"]),
        Spacer(1, 6),
        Paragraph("2. Preprocessing Decisions", styles["Heading2"]),
        Paragraph(f"<b>Decisions:</b> {job.preprocessing_decisions}", styles["Normal"]),
        Spacer(1, 6),
        Paragraph("3. Model Configuration & Generation Details", styles["Heading2"]),
        Paragraph(
            f"<b>Experiment ID:</b> {job.id} | <b>Model:</b> {job.get_model_type_display()} | "
            f"<b>SDV:</b> {job.sdv_version or 'N/A'} | <b>Seed:</b> {job.random_seed} | "
            f"<b>Rows:</b> {job.num_rows} | <b>Duration:</b> {job.duration_seconds or 0:.2f}s | "
            f"<b>Validation Passed:</b> {job.validation_passed}",
            styles["Normal"],
        ),
        Spacer(1, 10),
    ]

    eval_data = job.evaluation_json or {}
    for section_title, key in [
        ("4. Statistical Fidelity Results", "fidelity"),
        ("5. Privacy Risk Indicators (Empirical, Not Formal DP)", "privacy"),
    ]:
        section_dict = eval_data.get(key, {})
        if section_dict:
            elements.append(Paragraph(section_title, styles["Heading2"]))
            rows = [["Metric", "Value"]] + [
                [str(k), str(v)]
                for k, v in section_dict.items()
                if not isinstance(v, dict)
            ]
            table = Table(rows, colWidths=[260, 180])
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B1426")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ]
                )
            )
            elements.append(table)
            elements.append(Spacer(1, 10))

    ml_util = eval_data.get("ml_utility", {})
    if ml_util and (ml_util.get("trtr") or ml_util.get("tstr")):
        elements.append(Paragraph("6. Downstream ML Utility (Leak-Free TRTR vs TSTR)", styles["Heading2"]))
        trtr = ml_util.get("trtr", {})
        tstr = ml_util.get("tstr", {})
        keys = sorted(set(trtr.keys()) | set(tstr.keys()))
        rows = [["Metric", "TRTR (Real Baseline)", "TSTR (Synthetic)"]] + [
            [k, str(trtr.get(k, "—")), str(tstr.get(k, "—"))] for k in keys
        ]
        table = Table(rows, colWidths=[180, 130, 130])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D9488")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        elements.append(table)
        elements.append(Spacer(1, 10))

    suitability = eval_data.get("suitability_assessment", {})
    if suitability:
        elements.append(Paragraph("7. Suitability Assessment & Limitations", styles["Heading2"]))
        for item in suitability.get("preserved_well", []):
            elements.append(Paragraph(f"• Preserved: {item}", styles["Normal"]))
        for item in suitability.get("not_preserved_well", []):
            elements.append(Paragraph(f"• Drift: {item}", styles["Normal"]))
        elements.append(Paragraph(f"<b>Privacy Note:</b> {suitability.get('privacy_assessment', '')}", styles["Normal"]))
        elements.append(Paragraph(f"<b>ML Utility Note:</b> {suitability.get('ml_utility_assessment', '')}", styles["Normal"]))

    doc.build(elements)
    return buffer.getvalue()
