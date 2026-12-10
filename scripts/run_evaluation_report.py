import argparse
from pathlib import Path
from fraud.evaluation.reporting import (
    flatten_holdout, flatten_benchmark, flatten_option_a, make_report, plot_holdout
)

def main():
    p = argparse.ArgumentParser(description="Build evaluation outputs from existing report JSONs.")
    p.add_argument("--holdout", required=True)
    p.add_argument("--benchmark", nargs="+")
    p.add_argument("--option-a")
    p.add_argument("--thresholds", help="Saved threshold/budget JSON, retained as a source artifact.")
    p.add_argument("--out", default="reports/evaluation")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    holdout = flatten_holdout(a.holdout)
    bench = [row for path in (a.benchmark or []) for row in flatten_benchmark(path)]
    option = flatten_option_a(a.option_a) if a.option_a else []
    make_report(out, holdout, bench, option)
    if not a.no_plots: plot_holdout(out, holdout)
    if a.thresholds:
        import shutil
        shutil.copy2(a.thresholds, out / "source_thresholds.json")
    print(f"Evaluation outputs written to: {out.resolve()}")

if __name__ == "__main__":
    main()

