#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path


DATASET = "seonyseony/alleyfloodnet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the AlleyFloodNet dataset from Kaggle."
    )
    parser.add_argument(
        "--output-dir",
        default="data/alleyfloodnet",
        help="Directory where the dataset will be downloaded.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded zip file instead of extracting it.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print(
            "Missing dependency: install the Kaggle API with `pip install kaggle`.",
            file=sys.stderr,
        )
        return 1

    try:
        api = KaggleApi()
        api.authenticate()
    except Exception as exc:
        print(
            "Kaggle authentication failed. Set KAGGLE_USERNAME and KAGGLE_KEY "
            "or place kaggle.json in ~/.kaggle/.",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 1

    api.dataset_download_files(
        DATASET,
        path=str(output_dir),
        unzip=not args.keep_zip,
        quiet=False,
    )

    print(f"Downloaded {DATASET} to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
