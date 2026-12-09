"""Trusted-local model artifact persistence."""

import json
from pathlib import Path
from typing import Any

import joblib

from fraudgraph.automl.errors import AutoMLError
from fraudgraph.automl.model import ModelBundle
from fraudgraph.automl.schemas import AutoMLResult


def save_automl_result(result: AutoMLResult, destination: str | Path) -> Path:
    """Save the fitted model and readable result metadata to an artifact directory."""
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.model_bundle, directory / "model_bundle.joblib", compress=3)
    (directory / "results.json").write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return directory


def load_model_bundle(path: str | Path) -> ModelBundle:
    """Load a bundle from a trusted local artifact file or artifact directory."""
    source = Path(path)
    if source.is_dir():
        source = source / "model_bundle.joblib"
    try:
        bundle: Any = joblib.load(source)
    except (OSError, ValueError, EOFError) as exc:
        raise AutoMLError(f"Could not read model artifact {source}.") from exc
    if not isinstance(bundle, ModelBundle):
        raise AutoMLError("The file does not contain a FraudGraph model bundle.")
    return bundle
