"""Screen adsorbate orientations on one selected SnO2 surface site."""

import argparse
import json
import sys
from pathlib import Path

from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sno2_chgnet.adsorbates import ORIENTATIONS, gas_phase_energy, place_adsorbate_on_site
from sno2_chgnet.calculations import adsorption_energy, relax_atoms
from sno2_chgnet.calculator import load_chgnet_calculator
from sno2_chgnet.surfaces import identify_surface_sites, pick_site_near_center


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adsorbate", choices=ORIENTATIONS)
    parser.add_argument("--slab", type=Path, default=ROOT / "structures/initial/SnO2_110_2x2_relaxed.cif")
    parser.add_argument("--site", choices=["Sn5c", "Sn6c", "O2c", "O3c"], default="Sn5c")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=float, default=2.5)
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--device", default=None)
    parser.add_argument("--single-point-gas", action="store_true", help="Use the legacy unrelaxed gas reference instead of the manuscript protocol")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    slab = read(str(args.slab))
    calculator = load_chgnet_calculator(device=args.device)
    slab.calc = calculator
    e_slab = float(slab.get_potential_energy())
    e_gas, gas = gas_phase_energy(
        args.adsorbate, calculator, relax=not args.single_point_gas, fmax=args.fmax
    )
    write(str(args.output / "gas_reference.cif"), gas)

    site_index = pick_site_near_center(slab, identify_surface_sites(slab)[args.site])
    results = []
    best = None
    for orientation in ORIENTATIONS[args.adsorbate]:
        system = place_adsorbate_on_site(
            slab, site_index, args.adsorbate, orientation, args.height
        )
        system, e_system, _ = relax_atoms(system, calculator, fmax=args.fmax)
        value = adsorption_energy(e_system, e_slab, e_gas)
        write(str(args.output / f"relaxed_{orientation}.cif"), system)
        record = {"orientation": orientation, "E_system_eV": e_system, "E_ads_eV": value}
        results.append(record)
        if best is None or value < best["E_ads_eV"]:
            best = record

    summary = {
        "adsorbate": args.adsorbate,
        "site": args.site,
        "site_index": int(site_index),
        "E_slab_eV": e_slab,
        "E_gas_eV": e_gas,
        "gas_geometry_relaxed": not args.single_point_gas,
        "results": results,
        "best": best,
    }
    with open(args.output / "results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
