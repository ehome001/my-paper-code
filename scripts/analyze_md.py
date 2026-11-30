"""Apply manuscript Eq. (4) to an existing md_energies.npz file."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sno2_chgnet.calculations import thermal_correction
from sno2_chgnet.adsorbates import N_ADSORBATE_ATOMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--e-ads-0k", type=float, required=True)
    parser.add_argument("--e-system-0k", type=float, required=True)
    parser.add_argument("--adsorbate", choices=N_ADSORBATE_ATOMS, required=True)
    parser.add_argument("--n-total", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with np.load(args.npz, allow_pickle=False) as data:
        value = thermal_correction(
            args.e_ads_0k,
            args.e_system_0k,
            data["potential"],
            args.n_total,
            N_ADSORBATE_ATOMS[args.adsorbate],
        )
    result = {"E_ads_T_eV": value, "definition": "manuscript Eq. (4), second-half average"}
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
