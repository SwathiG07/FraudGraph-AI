"""Human-readable rendering for a validated dataset profile."""

from fraudgraph.ingestion.schemas import DatasetProfile


def render_quality_report(profile: DatasetProfile) -> str:
    """Render a concise quality report without exposing source row samples."""
    lines = [
        f"Dataset quality report: {profile.source_name}",
        f"Format: {profile.file_format.upper()} | Rows: {profile.row_count:,} | "
        f"Columns: {profile.column_count:,} | Size: {profile.size_bytes:,} bytes",
        f"Quality score: {profile.quality.score:.1f}/100 (heuristic; see penalties below)",
        "",
        "Quality indicators:",
        f"  Missing cells: {profile.quality.missing_cell_ratio:.1%}",
        f"  Duplicate rows: {profile.duplicate_row_count:,} "
        f"({profile.quality.duplicate_row_ratio:.1%} of rows)",
        f"  Constant columns: {profile.quality.constant_column_ratio:.1%}",
        f"  High-cardinality columns: {profile.quality.high_cardinality_column_ratio:.1%}",
        "  Score penalties: "
        + (
            ", ".join(f"{name} -{amount:.1f}" for name, amount in profile.quality.penalties)
            or "none"
        ),
        "",
        "Columns:",
    ]
    for column in profile.columns:
        flags = []
        if column.identifier_suggested:
            flags.append("possible identifier")
        if column.target_suggested:
            flags.append("possible target")
        if column.constant:
            flags.append("constant")
        if column.high_cardinality:
            flags.append("high cardinality")
        suffix = f" [{'; '.join(flags)}]" if flags else ""
        lines.append(
            f"  - {column.name}: {column.inferred_type}; missing "
            f"{column.missing_count:,} ({column.missing_percentage:.1f}%); "
            f"distinct {column.distinct_count:,}{suffix}"
        )
        if column.numeric is not None:
            numeric = column.numeric
            lines.append(
                f"      min={numeric.minimum:g}, median={numeric.median:g}, "
                f"mean={numeric.mean:g}, max={numeric.maximum:g}, "
                f"IQR outliers={numeric.outlier_count:,}"
            )
        if column.categorical is not None and column.categorical.top_values:
            values = ", ".join(
                f"{item.value!r} ({item.count:,})" for item in column.categorical.top_values[:5]
            )
            lines.append(f"      common values: {values}")
        if column.datetime_minimum is not None:
            lines.append(
                f"      observed range: {column.datetime_minimum} to {column.datetime_maximum}"
            )

    if profile.duplicate_column_groups:
        lines.extend(["", "Identical columns:"])
        lines.extend(
            f"  - {', '.join(group)} have identical values"
            for group in profile.duplicate_column_groups
        )

    if profile.target_analysis is None:
        lines.extend(["", "Target analysis: not run; no target column was selected."])
        lines.extend(["Leakage assessment: not run; select a target to evaluate feature leakage."])
    else:
        target = profile.target_analysis
        lines.extend(["", f"Target analysis: {target.column_name} ({target.task_type})"])
        lines.append(f"  {target.note}")
        if target.class_counts:
            distribution = ", ".join(
                f"{item.value!r}: {item.count:,} ({item.proportion:.1%})"
                for item in target.class_counts
            )
            lines.append(f"  Class counts: {distribution}")
            lines.append(
                f"  Majority/minority ratio: {target.imbalance_ratio:.2f}:1; "
                f"imbalance flagged: {'yes' if target.imbalance_detected else 'no'}"
            )

        lines.extend(["", "Leakage assessment:"])
        if profile.leakage.detected_issues:
            lines.append("  Detected issues (direct evidence):")
            for finding in profile.leakage.detected_issues:
                lines.append(
                    f"    - {finding.column_name}: {finding.explanation} {finding.evidence}"
                )
        else:
            lines.append("  Detected issues: none found by exact target-copy checks.")
        if profile.leakage.heuristic_warnings:
            lines.append("  Heuristic warnings (review prediction-time availability):")
            for finding in profile.leakage.heuristic_warnings:
                lines.append(
                    f"    - {finding.column_name}: {finding.explanation} {finding.evidence}"
                )
        else:
            lines.append("  Heuristic warnings: none from column names.")

    lines.extend(
        [
            "",
            "Interpretation: type, target, identifier, high-cardinality, and name-based leakage "
            "signals are heuristics. Review them against dataset meaning and prediction timing.",
        ]
    )
    return "\n".join(lines)
