"""Command-line entry point for FraudGraph AI."""

import argparse
import json
import logging
import math
from collections.abc import Sequence

from fraudgraph.automl import AutoMLConfig, OptunaConfig, ThresholdConfig, train_and_compare
from fraudgraph.automl.artifacts import load_model_bundle, save_automl_result
from fraudgraph.automl.errors import AutoMLError
from fraudgraph.config import configure_logging
from fraudgraph.explainability import (
    ExplainabilityConfig,
    diagnose_raw_dataset,
    explain_global,
    explain_local,
)
from fraudgraph.explainability.errors import ExplainabilityError
from fraudgraph.health import get_health
from fraudgraph.ingestion import (
    CSVIngestionConfig,
    DatasetIngestionError,
    load_csv,
    profile_dataset,
    render_quality_report,
)
from fraudgraph.preprocessing import PreprocessingConfig, SplitConfig, prepare_dataset


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FraudGraph AI dataset tools")
    commands = parser.add_subparsers(dest="command")
    profile_parser = commands.add_parser("profile-csv", help="validate and profile a CSV dataset")
    profile_parser.add_argument("path", help="path to a local .csv file")
    profile_parser.add_argument("--target", help="target column selected by the user")
    profile_parser.add_argument(
        "--max-file-size-mb",
        type=_positive_megabytes,
        default=25.0,
        help="maximum accepted file size in MiB (default: 25)",
    )
    profile_parser.add_argument(
        "--max-rows", type=int, default=1_000_000, help="maximum accepted data rows"
    )
    profile_parser.add_argument(
        "--max-columns", type=int, default=5_000, help="maximum accepted columns"
    )
    profile_parser.add_argument(
        "--json", action="store_true", help="print the structured profile as JSON"
    )
    train_parser = commands.add_parser("train-automl", help="compare classification models")
    train_parser.add_argument("path", help="path to a local CSV dataset")
    train_parser.add_argument("--target", required=True, help="target column name")
    train_parser.add_argument("--max-file-size-mb", type=_positive_megabytes, default=25.0)
    train_parser.add_argument("--max-rows", type=int, default=1_000_000)
    train_parser.add_argument("--max-columns", type=int, default=5_000)
    train_parser.add_argument("--positive-label", help="explicit positive class value")
    train_parser.add_argument(
        "--models",
        nargs="+",
        choices=("logistic_regression", "random_forest", "extra_trees", "hist_gradient_boosting"),
    )
    train_parser.add_argument(
        "--split", choices=("auto", "random", "stratified", "chronological"), default="auto"
    )
    train_parser.add_argument("--timestamp-column", help="required when --split chronological")
    train_parser.add_argument(
        "--threshold",
        choices=("default", "max_f1", "max_f2", "min_fpr_at_min_recall", "cost_sensitive"),
        default="default",
    )
    train_parser.add_argument("--minimum-recall", type=float, default=0.8)
    train_parser.add_argument("--false-positive-cost", type=float, default=1.0)
    train_parser.add_argument("--false-negative-cost", type=float, default=5.0)
    train_parser.add_argument(
        "--class-weights", action="store_true", help="use training-partition balanced weights"
    )
    train_parser.add_argument(
        "--trials", type=int, default=0, help="opt-in Optuna trials per candidate"
    )
    train_parser.add_argument(
        "--artifacts", default="artifacts/automl", help="output artifact directory"
    )
    global_parser = commands.add_parser("explain-global", help="generate global SHAP importance")
    _add_model_data_args(global_parser)
    global_parser.add_argument("--max-samples", type=int, default=50)
    global_parser.add_argument(
        "--partition",
        choices=("training", "validation", "test", "inference", "unspecified"),
        default="inference",
    )
    local_parser = commands.add_parser("explain-local", help="explain one raw input row")
    _add_model_data_args(local_parser)
    local_parser.add_argument("--row-index", type=int, required=True)
    local_parser.add_argument(
        "--partition",
        choices=("training", "validation", "test", "inference", "unspecified"),
        default="inference",
    )
    diagnostic_parser = commands.add_parser(
        "diagnose-model", help="report labeled prediction diagnostics"
    )
    diagnostic_parser.add_argument("model", help="saved model bundle or artifact directory")
    diagnostic_parser.add_argument("path", help="labeled CSV partition for diagnostics")
    diagnostic_parser.add_argument("--target", required=True)
    diagnostic_parser.add_argument(
        "--partition", choices=("training", "validation", "test", "inference"), required=True
    )
    return parser


def _add_model_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("model", help="saved model bundle or artifact directory")
    parser.add_argument("path", help="raw CSV rows to explain")
    parser.add_argument("--background", required=True, help="raw training/background CSV")
    parser.add_argument("--background-size", type=int, default=40)
    parser.add_argument(
        "--background-partition",
        choices=("training", "validation", "test", "inference", "unspecified"),
        default="unspecified",
    )
    parser.add_argument("--max-file-size-mb", type=_positive_megabytes, default=25.0)
    parser.add_argument("--max-rows", type=int, default=1_000_000)
    parser.add_argument("--max-columns", type=int, default=5_000)


def _positive_megabytes(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive finite number") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    """Run the health check or a local CSV profile without changing its source."""
    configure_logging()
    args = _build_parser().parse_args(argv)
    if args.command is None:
        logging.getLogger(__name__).info("Starting health check")
        print(json.dumps(get_health(), sort_keys=True))
        return 0

    try:
        if args.command in {"explain-global", "explain-local", "diagnose-model"}:
            max_mb = getattr(args, "max_file_size_mb", 25.0)
            max_rows = getattr(args, "max_rows", 1_000_000)
            max_columns = getattr(args, "max_columns", 5_000)
            ingestion_config = CSVIngestionConfig(
                max_file_size_bytes=int(max_mb * 1024 * 1024),
                max_rows=max_rows,
                max_columns=max_columns,
            )
            bundle = load_model_bundle(args.model)
            dataset = load_csv(args.path, ingestion_config)
            if args.command == "diagnose-model":
                result = diagnose_raw_dataset(bundle, dataset, args.target, args.partition)
            else:
                background = load_csv(args.background, ingestion_config)
                xai_config = ExplainabilityConfig(
                    background_size=args.background_size,
                    max_explanation_samples=getattr(args, "max_samples", 1),
                )
                if args.command == "explain-global":
                    result = explain_global(
                        bundle,
                        dataset,
                        background,
                        partition=args.partition,
                        background_partition=args.background_partition,
                        config=xai_config,
                    )
                else:
                    result = explain_local(
                        bundle,
                        dataset,
                        args.row_index,
                        background,
                        partition=args.partition,
                        background_partition=args.background_partition,
                        config=xai_config,
                    )
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
            return 0

        max_bytes = int(args.max_file_size_mb * 1024 * 1024)
        dataset = load_csv(
            args.path,
            CSVIngestionConfig(
                max_file_size_bytes=max_bytes,
                max_rows=args.max_rows,
                max_columns=args.max_columns,
            ),
        )
        if args.command == "train-automl":
            prepared = prepare_dataset(
                dataset,
                args.target,
                PreprocessingConfig(
                    imbalance_strategy="balanced_class_weight" if args.class_weights else "none"
                ),
                SplitConfig(strategy=args.split, timestamp_column=args.timestamp_column),
            )
            result = train_and_compare(
                prepared,
                AutoMLConfig(
                    candidate_models=tuple(
                        args.models
                        or (
                            "logistic_regression",
                            "random_forest",
                            "extra_trees",
                            "hist_gradient_boosting",
                        )
                    ),
                    positive_label=args.positive_label,
                ),
                ThresholdConfig(
                    strategy=args.threshold,
                    minimum_recall=args.minimum_recall,
                    false_positive_cost=args.false_positive_cost,
                    false_negative_cost=args.false_negative_cost,
                ),
                OptunaConfig(n_trials=args.trials) if args.trials else None,
            )
            save_automl_result(result, args.artifacts)
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
            return 0
        profile = profile_dataset(dataset, target_column=args.target)
    except (DatasetIngestionError, ValueError, AutoMLError, ExplainabilityError) as exc:
        if isinstance(exc, DatasetIngestionError):
            print(f"Error [{exc.code}]: {exc.message}")
        else:
            print(f"Error: {exc}")
        return 2

    if args.json:
        print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(render_quality_report(profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
