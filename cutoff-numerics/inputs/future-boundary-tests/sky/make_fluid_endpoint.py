"""Extend the manuscript's free-fluid terminal transfer over the sky integration band."""

import argparse
import sys
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tensor-directory", default=".", help="folder containing tensor_example.py"
    )
    parser.add_argument("--output", default="fluid_endpoint.csv")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.tensor_directory).resolve()))
    from tensor_example import transfer

    q = np.unique(np.r_[np.arange(0, 100.001, 0.02), np.arange(100.04, 160.001, 0.04)])
    signed = np.concatenate(
        [transfer(group) for group in np.array_split(q, (len(q) + 349) // 350)]
    )
    np.savetxt(
        args.output,
        np.column_stack((q, signed)),
        header="q,T_inf",
        comments="",
        delimiter=",",
        fmt="%.13g",
    )


if __name__ == "__main__":
    main()
