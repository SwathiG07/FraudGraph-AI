"""Deterministic report assembly and conservative rule-based findings."""

from fraudgraph.orchestration.schemas import (
    Evidence,
    Finding,
    InvestigationReport,
    InvestigationRequest,
)


def assemble_report(
    request: InvestigationRequest, evidence: tuple[Evidence, ...], max_findings: int = 50
) -> InvestigationReport:
    """Create a stable report from validated evidence without model-generated claims."""
    findings: list[Finding] = []
    profile = next((item for item in evidence if item.kind == "dataset_profile"), None)
    if profile:
        data = dict(profile.summary)
        for issue in data["detected_leakage_issues"]:
            findings.append(
                Finding(
                    code="data.leakage_detected",
                    title="Potential target leakage detected",
                    description=(
                        "A feature column exactly matches the selected target values; "
                        f"review positional column {issue['column_index']}."
                    ),
                    severity="high",
                    confidence="moderate",
                    evidence_ids=(profile.evidence_id,),
                )
            )
        for warning in data["heuristic_leakage_warnings"]:
            findings.append(
                Finding(
                    code="data.leakage_heuristic",
                    title="Heuristic leakage warning",
                    description=(
                        "A name-based heuristic flagged a feature column; "
                        f"review positional column {warning['column_index']}."
                    ),
                    severity="moderate",
                    confidence="low",
                    evidence_ids=(profile.evidence_id,),
                    heuristic=True,
                )
            )
        if data["duplicate_row_count"]:
            findings.append(
                Finding(
                    code="data.duplicate_rows",
                    title="Duplicate rows found",
                    description=(
                        f"The dataset contains {data['duplicate_row_count']} duplicate rows."
                    ),
                    severity="low",
                    confidence="high",
                    evidence_ids=(profile.evidence_id,),
                )
            )
        if data["missing_cell_ratio"] > 0:
            findings.append(
                Finding(
                    code="data.missing_values",
                    title="Missing values found",
                    description=(
                        f"Missing cells account for {data['missing_cell_ratio']:.1%} "
                        "of the dataset."
                    ),
                    severity="moderate" if data["missing_cell_ratio"] >= 0.1 else "low",
                    confidence="high",
                    evidence_ids=(profile.evidence_id,),
                )
            )
        if data["constant_column_count"]:
            findings.append(
                Finding(
                    code="data.constant_columns",
                    title="Constant columns found",
                    description=(
                        f"{data['constant_column_count']} column(s) have a single observed value."
                    ),
                    severity="informational",
                    confidence="high",
                    evidence_ids=(profile.evidence_id,),
                )
            )
        if data["outlier_column_count"]:
            findings.append(
                Finding(
                    code="data.numeric_outliers",
                    title="Numerical outliers detected",
                    description=(
                        f"The profiler detected outliers in {data['outlier_column_count']} "
                        "numerical column(s); review them in context."
                    ),
                    severity="informational",
                    confidence="moderate",
                    evidence_ids=(profile.evidence_id,),
                )
            )
        target = data.get("target")
        if target and target["imbalance_detected"]:
            findings.append(
                Finding(
                    code="target.class_imbalance",
                    title="Target classes are imbalanced",
                    description=(
                        f"The selected target has an observed class imbalance ratio of "
                        f"{target['imbalance_ratio']:.2f}:1."
                    ),
                    severity="informational",
                    confidence="high",
                    evidence_ids=(profile.evidence_id,),
                )
            )

    for item in evidence:
        if item.kind == "anomaly_summary":
            values = dict(item.summary)
            findings.append(
                Finding(
                    code="temporal.anomaly_signal",
                    title="Anomaly signal present",
                    description=(
                        f"The {values['algorithm']} detector marked "
                        f"{values['anomaly_count']} of {values['scored_row_count']} "
                        "scored observations as anomalous. This is a review signal only."
                    ),
                    severity="informational",
                    confidence="low",
                    evidence_ids=(item.evidence_id,),
                    heuristic=True,
                )
            )
    findings.sort(key=lambda value: (value.code, value.title, value.evidence_ids))
    findings = findings[:max_findings]
    evidence_phases = sorted({item.provenance.phase for item in evidence}, key=int)
    limitations = [
        "This report is decision support and does not determine whether fraud occurred.",
        "Offline mode generates the dataset profile. Other phase evidence must be supplied.",
    ]
    if not request.target_column:
        limitations.append(
            "No target was selected; class metrics and imbalance were not evaluated."
        )
    if len(evidence_phases) < 6:
        limitations.append("Evidence does not cover every Phase 1–6 analysis capability.")
    return InvestigationReport(
        schema_version=1,
        investigation_id=request.investigation_id,
        dataset_name=request.dataset.source_name,
        row_count=request.dataset.row_count,
        column_count=request.dataset.column_count,
        target_column=request.target_column,
        evidence=evidence,
        findings=tuple(findings),
        limitations=tuple(limitations),
        recommended_actions=(
            "Have an authorized analyst review the cited evidence and source context.",
            "Confirm data quality, prediction-time availability, and policies before action.",
        ),
    )
