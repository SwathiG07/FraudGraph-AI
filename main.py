"""Command-line entry point for FraudGraph AI."""

import argparse
import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path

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
from fraudgraph.graph import (
    GraphConfig,
    GraphError,
    build_historical_graph_features,
    build_transaction_graph,
)
from fraudgraph.health import get_health
from fraudgraph.ingestion import (
    CSVIngestionConfig,
    DatasetIngestionError,
    load_csv,
    profile_dataset,
    render_quality_report,
)
from fraudgraph.preprocessing import PreprocessingConfig, SplitConfig, prepare_dataset
from fraudgraph.preprocessing.schemas import DataSplit
from fraudgraph.temporal import (
    AnomalyConfig,
    AnomalyError,
    TemporalError,
    TemporalFeatureConfig,
    append_temporal_features,
    engineer_temporal_features,
    fit_anomaly_detector,
    score_anomaly_detector,
)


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
    graph_build_parser = commands.add_parser("graph-build", help="build a static transaction graph")
    _add_graph_args(graph_build_parser)
    graph_analyze_parser = commands.add_parser(
        "graph-analyze", help="report transaction graph structure"
    )
    _add_graph_args(graph_analyze_parser)
    graph_features_parser = commands.add_parser(
        "graph-features", help="generate as-of-transaction graph features"
    )
    _add_graph_args(graph_features_parser, timestamp_required=True)
    graph_features_parser.add_argument(
        "--split-manifest", help="JSON DataSplit from the existing Phase 2 workflow"
    )
    temporal_parser = commands.add_parser(
        "temporal-features", help="generate causal transaction-history features"
    )
    _add_temporal_args(temporal_parser)
    temporal_parser.add_argument("--split-manifest", help="Phase 2 DataSplit JSON")
    temporal_parser.add_argument("--output", help="write JSON output to this path")
    detect_parser = commands.add_parser(
        "detect-anomalies", help="fit an unsupervised anomaly detector on training rows"
    )
    _add_anomaly_args(detect_parser, split_required=True)
    analyze_parser = commands.add_parser(
        "temporal-analyze", help="generate temporal features and score anomalies"
    )
    _add_temporal_args(analyze_parser)
    _add_anomaly_args(
        analyze_parser,
        add_path=False,
        split_required=True,
        features_required=False,
        add_output=False,
    )
    analyze_parser.add_argument("--output", help="write JSON output to this path")
    return parser


def _add_temporal_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("path", help="path to a local CSV dataset")
    parser.add_argument("--timestamp-column", required=True)
    parser.add_argument("--account-column")
    parser.add_argument("--amount-column")
    parser.add_argument("--merchant-column")
    parser.add_argument("--device-column")
    parser.add_argument("--window-hours", nargs="+", type=float, default=(1.0, 24.0, 168.0))
    parser.add_argument("--minimum-history", type=int, default=3)
    parser.add_argument("--max-file-size-mb", type=_positive_megabytes, default=25.0)
    parser.add_argument("--max-rows", type=int, default=250_000)
    parser.add_argument("--max-columns", type=int, default=5_000)


def _add_anomaly_args(
    parser: argparse.ArgumentParser,
    add_path: bool = True,
    split_required: bool = False,
    features_required: bool = True,
    add_output: bool = True,
) -> None:
    if add_path:
        parser.add_argument("path", help="path to a local CSV dataset")
    parser.add_argument("--split-manifest", required=split_required, help="Phase 2 DataSplit JSON")
    parser.add_argument(
        "--features", nargs="+", required=features_required, help="numeric input columns"
    )
    parser.add_argument(
        "--algorithm",
        choices=("isolation_forest", "lof", "statistical"),
        default="isolation_forest",
    )
    parser.add_argument("--partition", choices=("training", "validation", "test"), default="test")
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--n-neighbors", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--identifier-column")
    parser.add_argument("--no-mask-identifiers", action="store_true")
    parser.add_argument("--hash-salt", default="")
    if add_output:
        parser.add_argument("--output", help="write JSON output to this path")
    if add_path:
        parser.add_argument("--max-file-size-mb", type=_positive_megabytes, default=25.0)
        parser.add_argument("--max-rows", type=int, default=250_000)
        parser.add_argument("--max-columns", type=int, default=5_000)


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


def _add_graph_args(parser: argparse.ArgumentParser, timestamp_required: bool = False) -> None:
    parser.add_argument("path", help="path to a local CSV dataset")
    parser.add_argument("--account-column")
    parser.add_argument("--device-column")
    parser.add_argument("--merchant-column")
    parser.add_argument("--transaction-id-column")
    parser.add_argument("--ip-column")
    parser.add_argument(
        "--target-column", help="target name used only to guard against target-derived graph inputs"
    )
    parser.add_argument("--timestamp-column", required=timestamp_required)
    parser.add_argument("--max-file-size-mb", type=_positive_megabytes, default=25.0)
    parser.add_argument("--max-rows", type=int, default=250_000)
    parser.add_argument("--max-memory-mb", type=_positive_megabytes, default=1024.0)
    parser.add_argument("--max-columns", type=int, default=5_000)
    parser.add_argument("--max-nodes", type=int, default=500_000)
    parser.add_argument("--max-edges", type=int, default=1_000_000)
    parser.add_argument("--max-accounts-per-shared-entity-analysis", type=int, default=1_000)
    parser.add_argument("--max-account-pairs-analyzed", type=int, default=100_000)
    parser.add_argument("--suspicious-device-account-threshold", type=int, default=3)
    parser.add_argument("--suspicious-merchant-account-threshold", type=int, default=5)
    parser.add_argument("--suspicious-account-device-threshold", type=int, default=5)
    parser.add_argument("--suspicious-cluster-accounts-threshold", type=int, default=3)
    parser.add_argument("--suspicious-combo-min-devices", type=int, default=1)
    parser.add_argument("--suspicious-combo-min-merchants", type=int, default=1)
    parser.add_argument("--suspicious-cluster-density-threshold", type=float, default=0.5)
    parser.add_argument("--no-mask-identifiers", action="store_true")
    parser.add_argument("--hash-salt", default="")
    parser.add_argument("--output", help="write JSON output to this path; default prints to stdout")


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

    if args.command in {"temporal-features", "detect-anomalies", "temporal-analyze"}:
        try:
            report = _run_temporal_command(args)
            serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            if args.output:
                output = Path(args.output)
                protected = {Path(args.path).resolve()}
                if args.split_manifest:
                    protected.add(Path(args.split_manifest).resolve())
                if output.resolve() in protected:
                    print(
                        "Error: Output path must not overwrite a source dataset or split manifest."
                    )
                    return 2
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(serialized, encoding="utf-8")
            else:
                print(serialized)
            return 0
        except (
            DatasetIngestionError,
            TemporalError,
            AnomalyError,
            GraphError,
            OSError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            if isinstance(exc, DatasetIngestionError):
                print(f"Error [{exc.code}]: {exc.message}")
            else:
                print(f"Error: {exc}")
            return 2

    if args.command in {"graph-build", "graph-analyze", "graph-features"}:
        try:
            result = _run_graph_command(args)
        except (
            DatasetIngestionError,
            GraphError,
            OSError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            if isinstance(exc, DatasetIngestionError):
                print(f"Error [{exc.code}]: {exc.message}")
            else:
                print(f"Error: {exc}")
            return 2
        serialized = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            output = Path(args.output)
            protected_inputs = {Path(args.path).resolve()}
            if args.command == "graph-features" and args.split_manifest:
                protected_inputs.add(Path(args.split_manifest).resolve())
            if output.resolve() in protected_inputs:
                print(
                    "Error: Graph output path must not overwrite an input dataset "
                    "or split manifest."
                )
                return 2
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(serialized, encoding="utf-8")
        else:
            print(serialized)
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


def _run_graph_command(args: argparse.Namespace) -> dict[str, object]:
    limits = CSVIngestionConfig(
        max_file_size_bytes=int(args.max_file_size_mb * 1024 * 1024),
        max_rows=args.max_rows,
        max_columns=args.max_columns,
    )
    dataset = load_csv(args.path, limits)
    config = GraphConfig(
        account_column=args.account_column,
        device_column=args.device_column,
        merchant_column=args.merchant_column,
        transaction_id_column=args.transaction_id_column,
        timestamp_column=args.timestamp_column,
        ip_column=args.ip_column,
        target_column=args.target_column,
        max_rows=args.max_rows,
        max_estimated_memory_bytes=int(args.max_memory_mb * 1024 * 1024),
        max_nodes=args.max_nodes,
        max_edges=args.max_edges,
        max_accounts_per_shared_entity_analysis=args.max_accounts_per_shared_entity_analysis,
        max_account_pairs_analyzed=args.max_account_pairs_analyzed,
        suspicious_device_account_threshold=args.suspicious_device_account_threshold,
        suspicious_merchant_account_threshold=args.suspicious_merchant_account_threshold,
        suspicious_account_device_threshold=args.suspicious_account_device_threshold,
        suspicious_cluster_accounts_threshold=args.suspicious_cluster_accounts_threshold,
        suspicious_combo_min_devices=args.suspicious_combo_min_devices,
        suspicious_combo_min_merchants=args.suspicious_combo_min_merchants,
        suspicious_cluster_density_threshold=args.suspicious_cluster_density_threshold,
        mask_identifiers=not args.no_mask_identifiers,
        hash_salt=args.hash_salt,
    )
    if args.command == "graph-features":
        split = _load_split_manifest(args.split_manifest) if args.split_manifest else None
        result = build_historical_graph_features(dataset, config, split=split)
        return result.to_dict()
    result = build_transaction_graph(dataset, config)
    if args.command == "graph-analyze":
        return result.report.to_dict()
    return result.to_dict()


def _run_temporal_command(args: argparse.Namespace) -> dict[str, object]:
    limits = CSVIngestionConfig(
        max_file_size_bytes=int(args.max_file_size_mb * 1024 * 1024),
        max_rows=args.max_rows,
        max_columns=args.max_columns,
    )
    dataset = load_csv(args.path, limits)
    if args.command == "temporal-features":
        split = _load_split_manifest(args.split_manifest) if args.split_manifest else None
        result = engineer_temporal_features(dataset, _temporal_config(args), split=split)
        return result.to_dict()

    split = _load_split_manifest(args.split_manifest)
    temporal_result = None
    model_data = dataset
    feature_columns = tuple(args.features or ())
    if args.command == "temporal-analyze":
        temporal_result = engineer_temporal_features(dataset, _temporal_config(args), split=split)
        model_data = append_temporal_features(dataset, temporal_result)
        if not feature_columns:
            feature_columns = temporal_result.metadata.generated_columns
    detector = fit_anomaly_detector(
        model_data,
        split,
        feature_columns,
        algorithm=args.algorithm,
        config=AnomalyConfig(
            contamination=args.contamination,
            random_state=args.random_state,
            n_estimators=args.n_estimators,
            n_neighbors=args.n_neighbors,
            top_n=args.top_n,
        ),
    )
    report = score_anomaly_detector(
        detector,
        model_data,
        split,
        partition=args.partition,
        temporal_features=temporal_result,
        account_column=args.identifier_column or getattr(args, "account_column", None),
        mask_identifiers=not args.no_mask_identifiers,
        hash_salt=args.hash_salt,
    )
    if temporal_result is None:
        return report.to_dict()
    return {
        "temporal_feature_metadata": temporal_result.to_dict()["metadata"],
        "anomaly_report": report.to_dict(),
    }


def _temporal_config(args: argparse.Namespace) -> TemporalFeatureConfig:
    return TemporalFeatureConfig(
        timestamp_column=args.timestamp_column,
        account_column=args.account_column,
        amount_column=args.amount_column,
        merchant_column=args.merchant_column,
        device_column=args.device_column,
        rolling_windows_hours=tuple(args.window_hours),
        minimum_history=args.minimum_history,
    )


def _load_split_manifest(path: str) -> DataSplit:
    try:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return DataSplit(
            train_indices=tuple(values["train_indices"]),
            validation_indices=tuple(values["validation_indices"]),
            test_indices=tuple(values["test_indices"]),
            strategy=values["strategy"],
            row_count=values["row_count"],
            target_column=values["target_column"],
            target_task=values["target_task"],
            timestamp_column=values.get("timestamp_column"),
        )
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise GraphError(f"Invalid Phase 2 DataSplit JSON manifest {path!r}.") from exc


if __name__ == "__main__":
    raise SystemExit(main())
