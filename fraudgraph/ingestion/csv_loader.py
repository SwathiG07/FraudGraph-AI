"""Bounded, read-only CSV ingestion."""

import csv
import io
from dataclasses import dataclass
from pathlib import Path

from fraudgraph.ingestion.errors import DatasetIngestionError
from fraudgraph.ingestion.schemas import TabularDataset

_SNIFF_DELIMITERS = ",;\t|"


@dataclass(frozen=True)
class CSVIngestionConfig:
    """Resource limits applied before and during CSV parsing."""

    max_file_size_bytes: int = 25 * 1024 * 1024
    max_rows: int = 1_000_000
    max_columns: int = 5_000

    def __post_init__(self) -> None:
        if type(self.max_file_size_bytes) is not int or self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be greater than zero")
        if type(self.max_rows) is not int or self.max_rows <= 0:
            raise ValueError("max_rows must be greater than zero")
        if type(self.max_columns) is not int or self.max_columns <= 0:
            raise ValueError("max_columns must be greater than zero")


def load_csv(path: str | Path, config: CSVIngestionConfig | None = None) -> TabularDataset:
    """Read a UTF-8 CSV without changing the source file.

    Reads are bounded by the configured byte limit. Rows with a different number
    of cells than the header are rejected instead of silently shifted or dropped.
    """
    limits = config or CSVIngestionConfig()
    source = Path(path)
    if source.suffix.lower() != ".csv":
        raise DatasetIngestionError("unsupported_format", "Only .csv files are supported.")

    try:
        if not source.is_file():
            raise DatasetIngestionError("not_a_file", "The dataset path must be a readable file.")
        file_size = source.stat().st_size
        if file_size > limits.max_file_size_bytes:
            raise DatasetIngestionError(
                "file_too_large",
                f"File is {file_size} bytes; the configured limit is "
                f"{limits.max_file_size_bytes} bytes.",
            )
        with source.open("rb") as file_handle:
            raw = file_handle.read(limits.max_file_size_bytes + 1)
    except DatasetIngestionError:
        raise
    except OSError as exc:
        raise DatasetIngestionError(
            "file_unreadable", "The dataset file could not be read."
        ) from exc

    if len(raw) > limits.max_file_size_bytes:
        raise DatasetIngestionError(
            "file_too_large",
            "The dataset grew beyond the configured file-size limit while reading.",
        )
    if not raw:
        raise DatasetIngestionError("empty_file", "The dataset file is empty.")

    try:
        text = raw.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise DatasetIngestionError(
            "encoding_error", "CSV files must use UTF-8 encoding (an optional BOM is supported)."
        ) from exc

    delimiter = _detect_delimiter(text)
    try:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        header = next(reader, None)
        if not header or all(not name.strip() for name in header):
            raise DatasetIngestionError(
                "missing_header", "The CSV must contain a non-empty header row."
            )
        columns = tuple(name.strip() for name in header)
        if len(columns) > limits.max_columns:
            raise DatasetIngestionError(
                "too_many_columns",
                f"CSV contains {len(columns)} columns; the configured limit is "
                f"{limits.max_columns}.",
            )
        if any(not name for name in columns):
            raise DatasetIngestionError("empty_column_name", "Every CSV column must have a name.")
        if len(set(columns)) != len(columns):
            raise DatasetIngestionError(
                "duplicate_column_names", "Column names must be unique after trimming whitespace."
            )

        records: list[tuple[str | None, ...]] = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(columns):
                raise DatasetIngestionError(
                    "row_width_mismatch",
                    f"Record ending near line {reader.line_num} has {len(row)} fields; "
                    f"the header has {len(columns)}.",
                )
            records.append(tuple(_normalise_cell(value) for value in row))
            if len(records) > limits.max_rows:
                raise DatasetIngestionError(
                    "too_many_rows",
                    f"CSV exceeds the configured limit of {limits.max_rows} data rows.",
                )
    except DatasetIngestionError:
        raise
    except (csv.Error, StopIteration) as exc:
        raise DatasetIngestionError(
            "csv_parse_error", "The CSV contains malformed quoting or fields."
        ) from exc

    try:
        return TabularDataset(
            source_name=source.name,
            columns=columns,
            rows=tuple(records),
            size_bytes=len(raw),
            file_format="csv",
        )
    except (OSError, ValueError) as exc:
        raise DatasetIngestionError(
            "dataset_schema_error", "The parsed dataset failed schema validation."
        ) from exc


def _detect_delimiter(text: str) -> str:
    sample = text[:8192]
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _normalise_cell(value: str) -> str | None:
    if value.strip().casefold() in {"", "na", "n/a", "null", "none", "nan"}:
        return None
    return value
