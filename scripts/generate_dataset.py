"""Generate the synthetic academic assessment CSV dataset and ground-truth metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

from factor_analysis.data import generate_factor_data, save_dataset_csv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic CSV dataset from the Gaussian Orthogonal Factor Model."
    )
    parser.add_argument("--n-samples", type=int, default=600, help="Number of observations.")
    parser.add_argument("--seed", type=int, default=15, help="Random seed for reproducibility.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/synthetic_academic_scores.csv"),
        help="Destination path for the CSV dataset.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/ground_truth.json"),
        help="Destination path for ground-truth JSON metadata.",
    )
    args = parser.parse_args()

    dataset = generate_factor_data(n_samples=args.n_samples, random_state=args.seed)
    csv_path = save_dataset_csv(dataset, csv_path=args.output, metadata_path=args.metadata)
    print(
        f"Generated {len(dataset.observations)} observations across "
        f"{len(dataset.feature_names)} variables ({len(dataset.factor_names)} latent factors)."
    )
    print(f"Saved CSV dataset to: {csv_path}")
    print(f"Saved metadata to:    {args.metadata}")


if __name__ == "__main__":
    main()
