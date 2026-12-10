"""Command line entry points for the project's reproducible workflow."""

import argparse
from pathlib import Path

from .artifacts import resolve_run
from .data import prepare_data


def main():
    parser = argparse.ArgumentParser(prog="gridcast")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("data", help="Download and audit official hourly CSV files")
    ingest.add_argument("--refresh", action="store_true")
    train = commands.add_parser("train", help="Fit models, freeze selection and score the holdout")
    train.add_argument("--experiment", type=Path, default=Path("configs/experiment.json"))
    train.add_argument("--battery", type=Path, default=Path("configs/battery.json"))
    train.add_argument("--track", action="store_true", help="Record results in local MLflow")
    replay = commands.add_parser("dispatch", help="Replay five dispatch strategies on the published holdout")
    replay.add_argument("--workers", type=int, default=4)
    forecast = commands.add_parser("predict", help="Forecast a new UTC day from available history only")
    forecast.add_argument("--origin", required=True, help="ISO-8601 timestamp at 00:00 UTC")
    forecast.add_argument("--history", type=Path, help="Optional CSV with target_utc and load_mw")
    commands.add_parser("week", help="Fit and evaluate the extended 168-hour horizon")

    args = parser.parse_args()
    if args.command == "data":
        outcome = prepare_data(args.data_dir, refresh=args.refresh)
        print(f"{outcome['raw_rows']:,} PJM rows, {outcome['missing_load_after_reindexing']} missing loads")
    elif args.command == "train":
        from .experiment import run_experiment

        run_experiment(args.data_dir, args.artifacts_dir, args.experiment, args.battery, args.track)
    elif args.command == "dispatch":
        from .dispatch import run_dispatch

        run_dispatch(resolve_run(args.artifacts_dir), args.workers)
    elif args.command == "predict":
        import json

        from .predict import predict_new

        result = predict_new(resolve_run(args.artifacts_dir), args.history or args.data_dir / "pjm_hourly.parquet",
                             args.origin)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    elif args.command == "week":
        from .week import run_week

        run_week(args.data_dir, resolve_run(args.artifacts_dir))


if __name__ == "__main__":
    main()
