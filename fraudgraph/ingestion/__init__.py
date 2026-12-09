"""Dataset ingestion and intelligence APIs."""

from fraudgraph.ingestion.csv_loader import CSVIngestionConfig, load_csv
from fraudgraph.ingestion.errors import DatasetIngestionError
from fraudgraph.ingestion.profiler import ProfilingConfig, profile_dataset
from fraudgraph.ingestion.report import render_quality_report
from fraudgraph.ingestion.schemas import DatasetProfile, TabularDataset

__all__ = [
    "CSVIngestionConfig",
    "DatasetIngestionError",
    "DatasetProfile",
    "ProfilingConfig",
    "TabularDataset",
    "load_csv",
    "profile_dataset",
    "render_quality_report",
]
