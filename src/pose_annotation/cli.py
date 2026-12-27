"""Command-line interface.

Examples
--------
Compare annotations (fast, no TensorFlow needed)::

    python -m pose_annotation compare --output-dir results

Train one model on one annotation source::

    python -m pose_annotation train --model dense --dataset mp2 --epochs 500

Train every model on both sources with the paper's epoch counts::

    python -m pose_annotation benchmark --output-dir results
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .annotation_metrics import paper_annotation_metrics, per_joint_metrics
from .data import DATASET_FILES, load_pair, missing_joint_mask
from .models import MODEL_NAMES


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def plot_error_distribution(distances: np.ndarray, valid: np.ndarray, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(distances[valid], bins=60, range=(0, 600), color="#6a3d9a", alpha=0.8)
    ax.axvline(50, color="crimson", linestyle="--", linewidth=1, label="50 px threshold")
    ax.set_xlabel("Per-joint Euclidean distance (px)")
    ax.set_ylabel("Joints")
    ax.set_title("MediaPipe vs. manual MPII keypoints (annotated joints)")
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_per_joint(per_joint: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [row["joint"] for row in per_joint]
    medians = [row["median_distance_px"] for row in per_joint]
    colors = ["#e31a1c" if "proxy" in src else "#1f78b4" for src in _sources()]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, medians, color=colors)
    ax.axhline(50, color="crimson", linestyle="--", linewidth=1, label="50 px threshold")
    ax.set_ylabel("Median distance (px)")
    ax.set_title("Median MediaPipe error by joint (red = proxy landmark)")
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _sources():
    from .data import MEDIAPIPE_SOURCES

    return MEDIAPIPE_SOURCES


def cmd_compare(args: argparse.Namespace) -> int:
    manual, auto = load_pair(args.data_dir)
    paper = paper_annotation_metrics(manual.coords, auto.coords, threshold=args.threshold)
    all_cols = paper_annotation_metrics(manual.coords, auto.coords, threshold=args.threshold, notebook_slice=False)
    per_joint = per_joint_metrics(manual.joints, auto.joints, threshold=args.threshold)
    missing = missing_joint_mask(manual.joints)

    payload = {
        "rows": len(manual),
        "paper_metrics_as_computed_in_notebook": paper.as_dict(),
        "same_metrics_all_32_coordinates": all_cols.as_dict(),
        "per_joint": per_joint.as_dict(),
        "manual_joints_unannotated": int(missing.sum()),
        "rows_with_unannotated_joint": int(missing.any(axis=1).sum()),
    }

    print(f"Rows compared: {len(manual):,}")
    print("Paper metrics, reproduced with the original notebook's computation:")
    print(f"  Point Variance: {paper.point_variance:.4f}")
    print(f"  Mean Squared Error (MSE): {paper.mse:.4f}")
    print(f"  Point-wise Error Rate (Threshold: {args.threshold:g}px): {paper.error_rate:.2%}")
    print("Same metrics using all 32 coordinate columns:")
    print(f"  Point Variance: {all_cols.point_variance:.4f}  MSE: {all_cols.mse:.4f}  Error Rate: {all_cols.error_rate:.2%}")
    print("Per-joint view (unannotated manual joints excluded):")
    print(f"  Joints evaluated: {per_joint.joints_evaluated:,}")
    print(f"  Joints farther than {args.threshold:g}px: {per_joint.error_rate:.2%}")
    print(f"  Median / mean joint distance: {per_joint.median_distance:.2f} / {per_joint.mean_distance:.2f} px")

    if args.output_dir:
        out = Path(args.output_dir)
        _write_json(out / "annotation_metrics.json", payload)
        with (out / "per_joint_metrics.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(per_joint.per_joint[0].keys()))
            writer.writeheader()
            writer.writerows(per_joint.per_joint)
        if not args.no_plots:
            valid = ~missing
            plot_error_distribution(per_joint.distances, valid, out / "figures" / "per_joint_error_distribution.png")
            plot_per_joint(per_joint.per_joint, out / "figures" / "median_error_by_joint.png")
        print(f"Wrote results to {out}/")
    return 0


def _result_row(result) -> dict:
    d = result.as_dict()
    d.pop("history", None)
    return d


def cmd_train(args: argparse.Namespace) -> int:
    from .training import TrainConfig, train_and_evaluate

    config = TrainConfig(
        model=args.model,
        dataset=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        include_saved_index=not args.drop_saved_index,
        data_dir=args.data_dir,
    )
    result = train_and_evaluate(config, verbose=args.verbose)
    row = _result_row(result)
    print(json.dumps(row, indent=2))
    if args.output_dir:
        out = Path(args.output_dir)
        _write_json(out / f"{args.model}_{args.dataset}.json", result.as_dict())
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .training import TrainConfig, train_and_evaluate

    out = Path(args.output_dir)
    rows = []
    for model in args.models:
        for dataset in DATASET_FILES:
            config = TrainConfig(
                model=model,
                dataset=dataset,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                include_saved_index=not args.drop_saved_index,
                data_dir=args.data_dir,
            )
            print(f"Training {model} on {dataset}...", flush=True)
            result = train_and_evaluate(config, verbose=args.verbose)
            _write_json(out / f"{model}_{dataset}.json", result.as_dict())
            rows.append(_result_row(result))
            print(
                f"  test accuracy {result.test_accuracy:.4f}  precision {result.precision:.4f}  "
                f"recall {result.recall:.4f}  f1 {result.f1:.4f}  kappa {result.cohen_kappa:.4f}",
                flush=True,
            )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "benchmark.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out / 'benchmark.csv'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pose_annotation", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    compare = sub.add_parser("compare", help="Compare MediaPipe keypoints with manual MPII annotations")
    compare.add_argument("--data-dir", default=None, help="Directory containing the processed CSVs (default: data/)")
    compare.add_argument("--threshold", type=float, default=50.0, help="Pixel threshold for error rates (default: 50)")
    compare.add_argument("--output-dir", default=None, help="Write JSON, CSV and figures here")
    compare.add_argument("--no-plots", action="store_true", help="Skip figures")
    compare.set_defaults(func=cmd_compare)

    def add_train_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--epochs", type=int, default=None, help="Override the paper's epoch count")
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--data-dir", default=None)
        p.add_argument("--drop-saved-index", action="store_true", help="Do not feed the saved CSV index column as a feature")
        p.add_argument("--output-dir", default=None)
        p.add_argument("--verbose", type=int, default=0)

    train = sub.add_parser("train", help="Train and evaluate one model on one annotation source")
    train.add_argument("--model", choices=MODEL_NAMES, required=True)
    train.add_argument("--dataset", choices=sorted(DATASET_FILES), required=True)
    add_train_args(train)
    train.set_defaults(func=cmd_train)

    bench = sub.add_parser("benchmark", help="Train every selected model on both annotation sources")
    bench.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    add_train_args(bench)
    bench.set_defaults(output_dir="results/local_benchmark", func=cmd_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
