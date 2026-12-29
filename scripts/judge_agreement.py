import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

from backend.evaluation.report import judge_agreement


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Agreement between the judge's faithfulness verdicts and hand labels "
        "(human_label 1 for supported, 0 for not supported) in a judge_samples.csv file."
    )
    parser.add_argument("samples", type=Path)
    args = parser.parse_args(argv)
    if not args.samples.is_file():
        raise SystemExit(f"{args.samples} does not exist")
    with args.samples.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    result = judge_agreement(records)
    print(f"Labelled: {result['labelled']} of {len(records)}")
    if result["agreement"] is None:
        print("No labelled rows: fill human_label with 1 or 0.")
        return 1
    print(f"Agreement: {result['agreement']:.0%}")
    kappa = result["kappa"]
    print("Cohen's kappa: " + ("undefined (one label only)" if kappa is None else f"{kappa:.2f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
