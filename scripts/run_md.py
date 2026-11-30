"""Run one portable CHGNet Langevin MD simulation from a CIF structure."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ase.io import read
from sno2_chgnet.calculator import load_chgnet_calculator
from sno2_chgnet.md import run_langevin_md


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure", type=Path)
    parser.add_argument("temperature", type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--timestep-fs", type=float, default=1.0)
    parser.add_argument("--friction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--track-co", action="store_true")
    args = parser.parse_args()

    atoms = read(str(args.structure))
    calculator = load_chgnet_calculator(device=args.device)
    run_langevin_md(
        atoms,
        calculator,
        temperature_K=args.temperature,
        output_dir=args.output,
        total_steps=args.steps,
        timestep_fs=args.timestep_fs,
        friction=args.friction,
        seed=args.seed,
        track_co=args.track_co,
    )


if __name__ == "__main__":
    main()
