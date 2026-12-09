"""Bounded SHAP explanations over the saved estimator and fitted preprocessor."""

import importlib.util
from typing import Any

import numpy as np

from fraudgraph.automl.model import ModelBundle
from fraudgraph.explainability.config import ExplainabilityConfig
from fraudgraph.explainability.errors import (
    ExplainabilityError,
    OptionalExplainabilityDependencyError,
)
from fraudgraph.explainability.schemas import (
    FeatureContribution,
    GlobalExplanation,
    GlobalImportance,
    LocalExplanation,
)
from fraudgraph.ingestion.schemas import TabularDataset


def explain_local(
    bundle: ModelBundle,
    dataset: TabularDataset,
    row_index: int,
    background_dataset: TabularDataset,
    partition: str = "inference",
    background_partition: str = "unspecified",
    config: ExplainabilityConfig | None = None,
) -> LocalExplanation:
    """Explain one raw row using the bundle's existing transform and model."""
    settings = config or ExplainabilityConfig()
    if type(row_index) is not int or not 0 <= row_index < dataset.row_count:
        raise ExplainabilityError("row_index must identify an existing raw input row")
    values, baseline, output_scale, transformed = _compute_shap(
        bundle, dataset, (row_index,), background_dataset, settings
    )
    prediction = bundle.predict(_slice_dataset(dataset, (row_index,))).predictions[0]
    names = bundle.preprocessor.manifest.metadata.transformed_feature_names
    originals = _original_names(bundle, names)
    row = transformed[0]
    contributions = tuple(
        FeatureContribution(
            feature=name,
            original_feature=original,
            value=_json_value(row[position]),
            contribution=float(values[0, position]),
            direction=(
                "positive"
                if values[0, position] > 0
                else "negative"
                if values[0, position] < 0
                else "neutral"
            ),
        )
        for position, (name, original) in enumerate(zip(names, originals, strict=True))
    )
    positive = tuple(
        sorted(
            (item for item in contributions if item.contribution > 0),
            key=lambda x: x.contribution,
            reverse=True,
        )
    )
    negative = tuple(
        sorted(
            (item for item in contributions if item.contribution < 0), key=lambda x: x.contribution
        )
    )
    return LocalExplanation(
        model_name=bundle.model_name,
        dataset_partition=partition,
        row_index=row_index,
        positive_label=bundle.positive_label,
        predicted_probability=prediction.positive_probability,
        threshold=bundle.threshold,
        predicted_class=prediction.predicted_label,
        baseline_value=baseline,
        output_scale=output_scale,
        contributions=contributions,
        positive_contributors=positive,
        negative_contributors=negative,
        metadata={
            "background_partition": background_partition,
            "dataset": dataset.source_name,
            "background_sample_count": min(background_dataset.row_count, settings.background_size),
            "transformed_feature_count": len(names),
            "shap_version": _shap_version(),
            "interpretation": "SHAP attribution is not evidence of causation.",
        },
    )


def explain_global(
    bundle: ModelBundle,
    dataset: TabularDataset,
    background_dataset: TabularDataset,
    partition: str = "inference",
    background_partition: str = "unspecified",
    config: ExplainabilityConfig | None = None,
) -> GlobalExplanation:
    """Return global mean absolute SHAP importance and visualization-ready values."""
    settings = config or ExplainabilityConfig()
    sample_indices = _sample_indices(
        dataset.row_count, settings.max_explanation_samples, settings.random_state
    )
    values, baseline, output_scale, transformed = _compute_shap(
        bundle, dataset, sample_indices, background_dataset, settings
    )
    names = bundle.preprocessor.manifest.metadata.transformed_feature_names
    originals = _original_names(bundle, names)
    grouped: dict[str, list[int]] = {}
    for index, original in enumerate(originals):
        key = original if settings.global_grouping else names[index]
        grouped.setdefault(key, []).append(index)
    ranked = []
    for feature, positions in grouped.items():
        contributions = values[:, positions].sum(axis=1)
        ranked.append(
            GlobalImportance(
                feature=feature if settings.global_grouping else names[positions[0]],
                original_feature=feature,
                mean_absolute_contribution=float(np.mean(np.abs(contributions))),
                mean_contribution=float(np.mean(contributions)),
            )
        )
    ranked.sort(key=lambda item: (-item.mean_absolute_contribution, item.feature))
    return GlobalExplanation(
        model_name=bundle.model_name,
        dataset_partition=partition,
        sample_count=len(sample_indices),
        background_count=min(background_dataset.row_count, settings.background_size),
        output_scale=output_scale,
        ranked_importance=tuple(ranked),
        feature_names=tuple(names),
        contribution_values=tuple(tuple(float(value) for value in row) for row in values),
        feature_values=tuple(tuple(_json_value(value) for value in row) for row in transformed),
        metadata={
            "background_partition": background_partition,
            "dataset": dataset.source_name,
            "sampled_row_indices": sample_indices,
            "baseline_value": baseline,
            "shap_version": _shap_version(),
            "interpretation": (
                "Mean absolute contribution is predictive attribution, not causation."
            ),
        },
    )


def _compute_shap(
    bundle: ModelBundle,
    dataset: TabularDataset,
    row_indices: tuple[int, ...],
    background_dataset: TabularDataset,
    config: ExplainabilityConfig,
) -> tuple[np.ndarray, float, str, np.ndarray]:
    shap = _import_shap()
    if bundle.model_name == "hist_gradient_boosting":
        raise ExplainabilityError(
            "SHAP does not currently support this HistGradientBoosting estimator reliably. "
            "No model-agnostic substitute was generated; use validation permutation importance."
        )
    try:
        background_indices = _sample_indices(
            background_dataset.row_count, config.background_size, config.random_state
        )
        background = _dense(bundle.preprocessor.transform(background_dataset, background_indices))
        transformed = _dense(bundle.preprocessor.transform(dataset, row_indices))
        classes = tuple(str(value) for value in bundle.estimator.classes_)
        positive_index = classes.index(bundle.positive_label)
        if bundle.model_name in {"random_forest", "extra_trees"}:
            explainer = shap.TreeExplainer(
                bundle.estimator,
                data=background,
                feature_perturbation="interventional",
                model_output="probability",
            )
            explanation = explainer(transformed)
            values, baseline = _select_shap_output(
                explanation.values, explanation.base_values, positive_index, transformed.shape
            )
            scale = "probability"
        elif bundle.model_name == "logistic_regression":
            explainer = shap.LinearExplainer(bundle.estimator, background)
            explanation = explainer(transformed)
            values, baseline = _select_shap_output(
                explanation.values, explanation.base_values, positive_index, transformed.shape
            )
            if (
                len(classes) == 2
                and positive_index == 0
                and np.asarray(explanation.values).ndim == 2
            ):
                values = -values
                baseline = -baseline
            scale = "log_odds"
        else:
            raise ExplainabilityError(f"SHAP explanation is unsupported for {bundle.model_name}.")
        if (
            values.shape != transformed.shape
            or not np.isfinite(values).all()
            or not np.isfinite(baseline)
        ):
            raise ExplainabilityError("SHAP returned invalid values or feature alignment.")
        return values, baseline, scale, transformed
    except ExplainabilityError:
        raise
    except Exception as exc:
        raise ExplainabilityError(
            f"SHAP could not explain {bundle.model_name}; no substitute explanation was "
            f"generated: {exc}"
        ) from exc


def _select_shap_output(
    values: Any, base_values: Any, output_index: int, expected_shape: tuple[int, int]
) -> tuple[np.ndarray, float]:
    if isinstance(values, list):
        values = values[output_index]
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 3:
        array = array[:, :, output_index]
    if array.shape != expected_shape:
        raise ExplainabilityError(
            f"SHAP output shape {array.shape} does not match rows/features {expected_shape}."
        )
    bases = np.asarray(base_values, dtype=np.float64)
    if bases.ndim == 2:
        baseline = float(bases[0, output_index])
    elif bases.ndim == 1 and bases.size > 1:
        baseline = float(bases[output_index])
    elif bases.ndim == 1:
        baseline = float(bases[0])
    else:
        baseline = float(bases)
    return array, baseline


def _import_shap() -> Any:
    if importlib.util.find_spec("shap") is None:
        raise OptionalExplainabilityDependencyError(
            'SHAP is optional. Install it with `python -m pip install -e ".[explainability]"`.'
        )
    try:
        import shap
    except Exception as exc:
        raise OptionalExplainabilityDependencyError(
            "SHAP could not be imported in this environment. Install or repair the optional "
            'dependency with `python -m pip install -e ".[explainability]"`.'
        ) from exc

    return shap


def _shap_version() -> str:
    shap = _import_shap()
    return str(shap.__version__)


def _sample_indices(row_count: int, limit: int, seed: int) -> tuple[int, ...]:
    if row_count < 1:
        raise ExplainabilityError("Explanation requires at least one dataset row.")
    if row_count <= limit:
        return tuple(range(row_count))
    generator = np.random.default_rng(seed)
    return tuple(sorted(int(item) for item in generator.choice(row_count, limit, replace=False)))


def _dense(matrix: Any) -> np.ndarray:
    dense = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    if dense.ndim != 2 or dense.shape[0] < 1:
        raise ExplainabilityError("Transformed explanation features must be a non-empty matrix.")
    return np.asarray(dense, dtype=np.float64)


def _slice_dataset(dataset: TabularDataset, row_indices: tuple[int, ...]) -> TabularDataset:
    return TabularDataset(
        source_name=dataset.source_name,
        columns=dataset.columns,
        rows=tuple(dataset.rows[index] for index in row_indices),
        size_bytes=dataset.size_bytes,
        file_format=dataset.file_format,
    )


def _original_names(bundle: ModelBundle, names: tuple[str, ...]) -> tuple[str, ...]:
    raw_features = bundle.preprocessor.manifest.metadata.input_features
    originals = []
    for name in names:
        match = next(
            (
                feature
                for feature in raw_features
                if name.endswith("__" + feature) or name.startswith("categorical__" + feature + "_")
            ),
            None,
        )
        if match is None:
            match = name.split("__", 1)[-1]
        originals.append(match)
    return tuple(originals)


def _json_value(value: Any) -> float | str | None:
    if value is None:
        return None
    if isinstance(value, (str, np.str_)):
        return str(value)
    number = float(value)
    return number if np.isfinite(number) else None
