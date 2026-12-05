"""Print a compact summary from the experiment runner's JSON report."""

import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(report):
    print(f"Commit {report.get('git_commit') or 'unknown'} · {report.get('cpu') or 'CPU unknown'}")
    for mode, pairings in report["matches"].items():
        totals = {}
        terminations = Counter()
        for pair in pairings:
            for name, result in pair["outcomes"].items():
                totals.setdefault(name, Counter()).update(result)
            terminations.update(pair["termination_counts"])
        print(f"\n{mode} · {sum(terminations.values())} games · {dict(terminations)}")

        def points(result):
            finished = result["win"] + result["draw"] + result["loss"]
            return 100 * (result["win"] + 0.5 * result["draw"]) / finished if finished else -1

        for name, result in sorted(totals.items(), key=lambda item: (-points(item[1]), item[0])):
            score = f"{points(result):.1f}%" if points(result) >= 0 else "—"
            print(f"  {name:24} {result['win']:4} W {result['draw']:4} D {result['loss']:4} L "
                  f"{result['unfinished']:4} unfinished · {score} of finished points")
    print("\nCPU inference medians")
    for name, value in report["inference"].items():
        print(f"  {name:24} {value['evaluation']['median_us']:8.2f} µs")
    for name, metrics in report.get("engines", {}).items():
        for split in ("validation", "test"):
            if split in metrics:
                print(f"  {name} {split} · MAE {metrics[split]['mae_cp']:.2f} cp · "
                      f"RMSE {metrics[split]['rmse_cp']:.2f} cp")
    for name, reason in report.get("skipped", {}).items():
        print(f"  skipped {name}: {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    with args.report.open(encoding="utf-8") as file:
        summarize(json.load(file))


if __name__ == "__main__":
    main()
