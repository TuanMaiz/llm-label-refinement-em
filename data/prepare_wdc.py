"""Serialize the WDC Products benchmark (80% corner cases, small train, 100% unseen test).

Download the official pair-wise zip from https://webdatacommons.org/largescaleproductcorpus/wdc-products/
and run:

    python -m data.prepare_wdc --source data/raw/wdc_products/80pair.zip \
        --output data/cache/wdc_products/serialized

Writes train.jsonl, validation.jsonl and test.jsonl. The output is byte-identical to the files
used in the paper (checked by tests/test_wdc_serialization_compatibility.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data.er_dataset_loader import WDCProductsConfig, load_wdc_products_pairwise
from data.serialize_pairs import write_serialized_pairs


def prepare(source: Path, output: Path) -> dict[str, int]:
    splits = load_wdc_products_pairwise(
        source, WDCProductsConfig(corner_cases=80, train_size="small", test_unseen=100))
    return {split: write_serialized_pairs(splits[split], output / f"{split}.jsonl")
            for split in ("train", "validation", "test")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="official WDC Products pair-wise zip")
    parser.add_argument("--output", type=Path, default=Path("data/cache/wdc_products/serialized"))
    args = parser.parse_args()
    print(prepare(args.source, args.output))


if __name__ == "__main__":
    main()
