"""Explicit CPU-conscious scikit-learn model registry."""

from typing import Any

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression

from fraudgraph.automl.config import AutoMLConfig, ModelName
from fraudgraph.automl.errors import AutoMLError


def default_parameters(model_name: ModelName, config: AutoMLConfig) -> dict[str, Any]:
    """Return the fully specified, reproducible parameters for one model family."""
    if model_name == "logistic_regression":
        return {
            "C": config.logistic_c,
            "max_iter": config.logistic_max_iter,
            "solver": "lbfgs",
            "random_state": config.random_state,
        }
    if model_name in {"random_forest", "extra_trees"}:
        return {
            "n_estimators": config.tree_n_estimators,
            "max_depth": config.tree_max_depth,
            "min_samples_leaf": config.tree_min_samples_leaf,
            "n_jobs": 1,
            "random_state": config.random_state,
        }
    if model_name == "hist_gradient_boosting":
        return {
            "max_iter": config.hist_max_iter,
            "learning_rate": config.hist_learning_rate,
            "max_leaf_nodes": config.hist_max_leaf_nodes,
            "l2_regularization": config.hist_l2_regularization,
            "random_state": config.random_state,
        }
    raise AutoMLError(f"Unsupported model family: {model_name!r}.")


def build_estimator(model_name: ModelName, parameters: dict[str, Any]) -> Any:
    """Construct a new estimator without fitting or mutating global state."""
    if model_name == "logistic_regression":
        return LogisticRegression(**parameters)
    if model_name == "random_forest":
        return RandomForestClassifier(**parameters)
    if model_name == "extra_trees":
        return ExtraTreesClassifier(**parameters)
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(**parameters)
    raise AutoMLError(f"Unsupported model family: {model_name!r}.")
