"""Rebuild the primary comparison and Table I's CAMB tests from source."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "cutoff-numerics"
TRANSFER = ROOT / "sky/stress_transfer.csv"
DIGEST = "c1d5c106fbae711730f6030f8d213d79488654c5276294c4193bd3fed87ed791"


def run(directory, script, *args):
    print(f"\nRunning {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, script, *args], cwd=directory, check=True,
                   env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2",
                            PYTHONDONTWRITEBYTECODE="1"))


def value(file, column, **where):
    with file.open(newline="") as stream:
        matches = [float(r[column]) for r in csv.DictReader(stream)
                   if r["grid"] == "refined" and
                   all(float(r[key]) == x for key, x in where.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row in {file} for {where}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("audit-run"),
                        help="new directory for the calculation and its outputs")
    args = parser.parse_args()
    if hashlib.sha256(TRANSFER.read_bytes()).hexdigest() != DIGEST:
        parser.error("The terminal transfer table does not match the paper.")
    dest = args.out.resolve()
    if dest.exists():
        parser.error(f"{dest} already exists. Choose a new --out directory.")
    dest.mkdir(parents=True)
    for component in ("core", "statcheck"):
        (dest / component).mkdir()
        for source in (SOURCE / component).glob("*.py"):
            shutil.copyfile(source, dest / component / source.name)
    shutil.copyfile(SOURCE / "primary_benchmarks.py", dest / "primary_benchmarks.py")
    core, work = dest / "core", dest / "work"
    work.mkdir()
    shutil.copyfile(TRANSFER, core / TRANSFER.name)
    run(core, "generate.py", "--output", "../work/angular_all.npz")
    run(core, "scalar_grid.py", "--out", "../work/scalar.npz")
    run(core, "scalar_grid.py", "--out", "../work/scalar3.npz", "--accuracy", "3")
    run(core, "shared_grid.py")
    run(core, "shared_grid.py", "--tag", "refined", "--scalar", "scalar3.npz",
        "--nstep", "521", "--order", "8")
    run(dest, "primary_benchmarks.py", "--out", "work/primary.csv")
    run(dest, "statcheck/staircase.py", "--core", "core", "--out", "work")
    print(f"\nRefined CAMB grid. Files in {work}")
    print("B-mode power vs unmodified:", value(work/"primary.csv", "power", alpha=1e5, b=0))
    for h in (0, 0.485):
        print(f"Joint power ceiling at h={h}:", value(work/"pair.csv", "pair_upper", h=h))
    for col in ("size_bound", "power"):
        print(f"Rule {col} at h=0.5:", value(work/"staircase.csv", col, h=0.5))


if __name__ == "__main__":
    main()
