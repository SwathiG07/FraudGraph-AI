"""Leakage-aware data preparation and feature engineering."""

from fraudgraph.preprocessing.config import PreprocessingConfig, SplitConfig
from fraudgraph.preprocessing.errors import PreprocessingError
from fraudgraph.preprocessing.pipeline import FittedPreprocessor, prepare_dataset
from fraudgraph.preprocessing.schemas import (
    DataSplit,
    FeatureMetadata,
    PreprocessedData,
    PreprocessingManifest,
)
from fraudgraph.preprocessing.splitting import split_dataset

__all__ = [
    "DataSplit",
    "FeatureMetadata",
    "FittedPreprocessor",
    "PreprocessedData",
    "PreprocessingConfig",
    "PreprocessingError",
    "PreprocessingManifest",
    "SplitConfig",
    "prepare_dataset",
    "split_dataset",
]
