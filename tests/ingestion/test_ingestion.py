"""Unit tests for safe CSV ingestion and deterministic dataset profiling."""

import json
from pathlib import Path

import pytest

from fraudgraph.ingestion import (
    CSVIngestionConfig,
    DatasetIngestionError,
    ProfilingConfig,
    load_csv,
    profile_dataset,
    render_quality_report,
)
from fraudgraph.ingestion.schemas import TabularDataset
from main import main


def write_csv(tmp_path: Path, name: str, contents: str, encoding: str = "utf-8") -> Path:
    path = tmp_path / name
    path.write_text(contents, encoding=encoding, newline="")
    return path


def test_loads_csv_and_preserves_original_bytes(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "sample.csv", "amount,kind\n12.5,card\n8.0,cash\n")
    original = path.read_bytes()

    dataset = load_csv(path)

    assert dataset.columns == ("amount", "kind")
    assert dataset.rows == (("12.5", "card"), ("8.0", "cash"))
    assert dataset.row_count == 2
    assert dataset.size_bytes == len(original)
    assert path.read_bytes() == original


def test_loads_utf8_bom_and_semicolon_delimiter(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "sample.csv", "name;amount\nMira;10\n", encoding="utf-8-sig")

    dataset = load_csv(path)

    assert dataset.columns == ("name", "amount")
    assert dataset.rows == (("Mira", "10"),)


def test_accepts_quoted_delimiters_and_newlines(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "quoted.csv", 'name,note\nMira,"a, note\ncontinued"\n')

    dataset = load_csv(path)

    assert dataset.rows == (("Mira", "a, note\ncontinued"),)


@pytest.mark.parametrize(
    ("name", "contents", "code"),
    [
        ("empty.csv", "", "empty_file"),
        ("header.csv", "\n", "missing_header"),
        ("unnamed.csv", "a,\n1,2\n", "empty_column_name"),
        ("duplicate.csv", "a, a \n1,2\n", "duplicate_column_names"),
        ("width.csv", "a,b\n1\n", "row_width_mismatch"),
        ("quote.csv", 'a,b\n1,"unterminated\n', "csv_parse_error"),
    ],
)
def test_rejects_invalid_csv_structure(tmp_path: Path, name: str, contents: str, code: str) -> None:
    with pytest.raises(DatasetIngestionError) as error:
        load_csv(write_csv(tmp_path, name, contents))
    assert error.value.code == code


def test_rejects_unsupported_extension(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "sample.tsv", "a\t1\n")
    with pytest.raises(DatasetIngestionError, match="Only .csv") as error:
        load_csv(path)
    assert error.value.code == "unsupported_format"


def test_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(DatasetIngestionError) as error:
        load_csv(tmp_path / "directory.csv")
    assert error.value.code == "not_a_file"


def test_rejects_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "invalid.csv"
    path.write_bytes(b"name\n\xff\n")
    with pytest.raises(DatasetIngestionError) as error:
        load_csv(path)
    assert error.value.code == "encoding_error"


def test_enforces_file_row_and_column_limits(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "sample.csv", "a,b\n1,2\n3,4\n")
    checks = [
        (CSVIngestionConfig(max_file_size_bytes=4), "file_too_large"),
        (CSVIngestionConfig(max_rows=1), "too_many_rows"),
        (CSVIngestionConfig(max_columns=1), "too_many_columns"),
    ]
    for config, expected_code in checks:
        with pytest.raises(DatasetIngestionError) as error:
            load_csv(path, config)
        assert error.value.code == expected_code


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_file_size_bytes": 0},
        {"max_rows": 0},
        {"max_columns": -1},
    ],
)
def test_ingestion_limits_must_be_positive(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        CSVIngestionConfig(**kwargs)


def test_profiles_types_missing_duplicates_and_quality(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "quality.csv",
        "amount,kind,constant,amount_copy\n"
        "1,card,x,1\n2,card,x,2\n3,card,x,3\n4,card,x,4\n"
        "5,card,x,5\n6,card,x,6\n7,card,x,7\n8,card,x,8\n"
        "1000,,x,1000\n1,card,x,1\n",
    )

    profile = profile_dataset(load_csv(path))
    columns = {column.name: column for column in profile.columns}

    assert columns["amount"].inferred_type == "numerical"
    assert columns["amount"].numeric is not None
    assert columns["amount"].numeric.outlier_count == 1
    assert sum(item.count for item in columns["amount"].numeric.histogram) == 10
    assert columns["kind"].inferred_type == "categorical"
    assert columns["kind"].missing_count == 1
    assert columns["constant"].constant is True
    assert columns["amount"].missing_count == 0
    assert profile.duplicate_row_count == 1
    assert ("amount", "amount_copy") in profile.duplicate_column_groups
    assert profile.quality.missing_cell_ratio == pytest.approx(1 / 40)
    assert 0 <= profile.quality.score <= 100


def test_detects_high_cardinality_and_identifier_suggestions(tmp_path: Path) -> None:
    rows = "\n".join(f"{index},value-{index}" for index in range(25))
    path = write_csv(tmp_path, "ids.csv", f"record_id,description\n{rows}\n")

    profile = profile_dataset(load_csv(path))
    columns = {column.name: column for column in profile.columns}

    assert columns["record_id"].identifier_suggested is True
    assert columns["description"].high_cardinality is True


def test_detects_datetime_and_mixed_data_types(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "mixed.csv",
        "created_at,mixed\n2026-01-01T10:00:00+05:30,1\n2026-01-02T08:00:00Z,unknown\n",
    )

    profile = profile_dataset(load_csv(path))
    columns = {column.name: column for column in profile.columns}

    assert columns["created_at"].inferred_type == "datetime"
    assert columns["created_at"].datetime_minimum is not None
    assert columns["created_at"].datetime_maximum is not None
    assert columns["mixed"].inferred_type == "categorical"


def test_empty_data_rows_produce_valid_profile(tmp_path: Path) -> None:
    profile = profile_dataset(load_csv(write_csv(tmp_path, "headers.csv", "a,b\n")))

    assert profile.row_count == 0
    assert all(column.inferred_type == "unknown" for column in profile.columns)
    assert profile.quality.score == 0


def test_class_imbalance_only_when_target_is_selected(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "labels.csv",
        "score,fraud_label,post_event\n1,0,done\n2,0,done\n3,0,done\n4,1,done\n",
    )
    dataset = load_csv(path)

    without_target = profile_dataset(dataset)
    with_target = profile_dataset(dataset, target_column="fraud_label")

    assert without_target.target_analysis is None
    assert with_target.target_analysis is not None
    assert with_target.target_analysis.task_type == "classification"
    assert with_target.target_analysis.imbalance_ratio == 3
    assert with_target.target_analysis.imbalance_detected is True
    assert with_target.leakage.detected_issues == ()
    assert [finding.column_name for finding in with_target.leakage.heuristic_warnings] == [
        "post_event"
    ]


def test_exact_target_copy_is_separated_from_heuristic_warning(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "leakage.csv",
        "label,copy,chargeback_date\n0,0,2026-01-01\n1,1,2026-01-02\n",
    )

    profile = profile_dataset(load_csv(path), target_column="label")

    assert [item.column_name for item in profile.leakage.detected_issues] == ["copy"]
    assert [item.column_name for item in profile.leakage.heuristic_warnings] == ["chargeback_date"]


def test_target_must_exist(tmp_path: Path) -> None:
    dataset = load_csv(write_csv(tmp_path, "sample.csv", "a\n1\n"))
    with pytest.raises(ValueError, match="does not exist"):
        profile_dataset(dataset, target_column="fraud")


def test_low_cardinality_numeric_target_is_classification(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "numeric_target.csv", "outcome,amount\n0,1.5\n1,2.5\n")

    result = profile_dataset(load_csv(path), target_column="outcome").target_analysis

    assert result is not None
    assert result.task_type == "classification"
    assert [item.value for item in result.class_counts] == ["0", "1"]


def test_target_with_many_numeric_values_is_regression(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "regression.csv", "amount\n" + "\n".join(str(i) for i in range(30)))

    result = profile_dataset(load_csv(path), target_column="amount").target_analysis

    assert result is not None
    assert result.task_type == "regression"
    assert result.class_counts == ()


def test_numeric_profile_handles_extreme_finite_float_range(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "extremes.csv", "value\n-1e308\n1e308\n")

    numeric = profile_dataset(load_csv(path)).columns[0].numeric

    assert numeric is not None
    assert numeric.median == 0
    assert sum(item.count for item in numeric.histogram) == 2
    assert all(item.lower <= item.upper for item in numeric.histogram)


def test_profile_serialises_and_report_is_human_readable(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "sample.csv", "kind\ncard\ncash\ncard\n")
    profile = profile_dataset(load_csv(path), target_column="kind")

    encoded = json.dumps(profile.to_dict())
    report = render_quality_report(profile)

    assert '"source_name": "sample.csv"' in encoded
    assert "Dataset quality report: sample.csv" in report
    assert "Class counts" in report
    assert "Detected issues" in report
    assert "Heuristic warnings" in report


def test_schema_rejects_malformed_dataset() -> None:
    with pytest.raises(ValueError, match="match the column count"):
        TabularDataset("bad.csv", ("a", "b"), (("one",),), 10, "csv")


def test_cli_emits_structured_json_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_csv(tmp_path, "cli.csv", "label,value\n0,3\n1,4\n")

    exit_code = main(["profile-csv", str(path), "--target", "label", "--json"])
    response = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert response["source_name"] == "cli.csv"
    assert response["target_analysis"]["column_name"] == "label"


def test_cli_reports_invalid_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["profile-csv", str(tmp_path / "missing.csv")])

    assert exit_code == 2
    assert "Error [not_a_file]" in capsys.readouterr().out


@pytest.mark.parametrize(
    "kwargs",
    [
        {"high_cardinality_min_unique": 1},
        {"high_cardinality_min_ratio": 0},
        {"max_class_count": 1},
        {"imbalance_ratio_threshold": 0.5},
        {"histogram_bins": 0},
    ],
)
def test_profiling_configuration_is_validated(kwargs: dict[str, float | int]) -> None:
    with pytest.raises(ValueError):
        ProfilingConfig(**kwargs)
