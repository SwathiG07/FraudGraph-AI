"""Opt-in, lazy-loaded Optuna search using training and validation partitions only."""

import importlib.util
from typing import Any

import numpy as np

from fraudgraph.automl.config import AutoMLConfig, ModelName, OptunaConfig
from fraudgraph.automl.errors import AutoMLError, OptionalDependencyError
from fraudgraph.automl.evaluation import evaluate_predictions
from fraudgraph.automl.registry import build_estimator, default_parameters
from fraudgraph.automl.schemas import TuningResult, TuningTrial
from fraudgraph.automl.utils import positive_probabilities, predicted_labels
from fraudgraph.preprocessing.schemas import PreprocessedData


def tune_model(
    prepared: PreprocessedData,
    model_name: ModelName,
    config: AutoMLConfig,
    optuna_config: OptunaConfig,
    positive_label: str | None = None,
) -> TuningResult:
    """Search bounded model parameters; each trial sees train and validation only."""
    if importlib.util.find_spec("optuna") is None:
        raise OptionalDependencyError(
            "Optuna tuning was requested but Optuna is not installed. "
            "Install fraudgraph-ai[tuning]."
        )
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    label = positive_label or str(sorted({str(value) for value in prepared.y_train})[-1])
    trial_results: list[TuningTrial] = []
    weights = None
    if config.use_preprocessing_class_weights and prepared.class_weights:
        mapping = dict(prepared.class_weights)
        weights = np.asarray([mapping.get(str(item), 1.0) for item in prepared.y_train])

    def objective(trial: Any) -> float:
        parameters = _search_parameters(trial, model_name, config)
        estimator = build_estimator(model_name, parameters)
        try:
            if weights is None:
                estimator.fit(prepared.X_train, prepared.y_train)
            else:
                estimator.fit(prepared.X_train, prepared.y_train, sample_weight=weights)
            scores, classes = positive_probabilities(estimator, prepared.X_validation, label)
            predictions = predicted_labels(estimator, prepared.X_validation, label, 0.5)
            metrics = evaluate_predictions(
                prepared.y_validation, predictions, scores, classes, label, 0.5
            )
            value = getattr(metrics, optuna_config.metric)
            if value is None or not np.isfinite(value):
                raise AutoMLError(
                    f"Tuning metric {optuna_config.metric} is undefined on validation data."
                )
            trial_results.append(TuningTrial(trial.number, "complete", float(value), parameters))
            return float(value)
        except Exception as exc:
            trial_results.append(
                TuningTrial(
                    trial.number, "failed", None, parameters, f"{type(exc).__name__}: {exc}"
                )
            )
            raise

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=optuna_config.sampler_seed),
    )
    study.optimize(
        objective,
        n_trials=optuna_config.n_trials,
        timeout=optuna_config.timeout_seconds,
        n_jobs=1,
        catch=(ValueError, TypeError, AutoMLError),
    )
    completed = [trial for trial in study.trials if trial.state.name == "COMPLETE"]
    if not completed:
        raise AutoMLError(f"Optuna produced no successful {model_name} trials.")
    return TuningResult(
        model_name=model_name,
        metric=optuna_config.metric,
        best_parameters=dict(study.best_params),
        best_value=float(study.best_value),
        trials=tuple(trial_results),
        sampler_seed=optuna_config.sampler_seed,
    )


def _search_parameters(trial: Any, model_name: ModelName, config: AutoMLConfig) -> dict[str, Any]:
    parameters = default_parameters(model_name, config)
    if model_name == "logistic_regression":
        parameters["C"] = trial.suggest_float("C", 1e-3, 100.0, log=True)
    elif model_name in {"random_forest", "extra_trees"}:
        parameters["n_estimators"] = trial.suggest_int("n_estimators", 50, 200, step=50)
        parameters["max_depth"] = trial.suggest_categorical("max_depth", [None, 6, 12, 20])
        parameters["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 5)
    else:
        parameters["max_iter"] = trial.suggest_int("max_iter", 50, 150, step=25)
        parameters["learning_rate"] = trial.suggest_float("learning_rate", 0.03, 0.2, log=True)
        parameters["max_leaf_nodes"] = trial.suggest_int("max_leaf_nodes", 7, 31, step=8)
    return parameters
