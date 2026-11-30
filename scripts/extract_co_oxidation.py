"""Extract initial, intermediate, and final CO-oxidation snapshots."""

import argparse
import csv
import sys
from pathlib import Path

from ase.io import write

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sno2_chgnet.co_oxidation import select_representative_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-interval-fs", type=float, default=100.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, (index, frame) in zip(
        ["a_initial", "b_OCO_intermediate", "c_final"],
        select_representative_frames(args.trajectory),
    ):
        filename = f"{label}.cif"
        write(str(args.output / filename), frame)
        rows.append({
            "filename": filename,
            "trajectory_frame": index,
            "simulation_time_fs": index * args.frame_interval_fs,
        })
    with open(args.output / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
