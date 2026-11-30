"""Compute ordered CO coverage configurations on equivalent Sn5c sites."""

import argparse
import json
import sys
from pathlib import Path

from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sno2_chgnet.adsorbates import gas_phase_energy, make_adsorbate
from sno2_chgnet.calculations import coverage_adsorption_energy, relax_atoms
from sno2_chgnet.calculator import load_chgnet_calculator
from sno2_chgnet.surfaces import identify_surface_sites


def select_distant_subset(slab, indices, n_select):
    """Preserve the legacy greedy site-selection algorithm."""
    if n_select >= len(indices):
        return list(indices)
    positions = slab.positions[indices][:, :2]
    selected = [0]
    remaining = set(range(1, len(indices)))
    while len(selected) < n_select:
        candidate = max(
            remaining,
            key=lambda i: min(
                ((positions[i] - positions[j]) ** 2).sum() for j in selected
            ),
        )
        selected.append(candidate)
        remaining.remove(candidate)
    return [indices[i] for i in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slab", type=Path, default=ROOT / "structures/initial/SnO2_110_2x2_relaxed.cif")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--single-point-gas", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    slab = read(str(args.slab))
    calculator = load_chgnet_calculator(device=args.device)
    slab.calc = calculator
    e_slab = float(slab.get_potential_energy())
    e_co, _ = gas_phase_energy("CO", calculator, relax=not args.single_point_gas)
    sites = identify_surface_sites(slab)["Sn5c"]
    results = []
    for n_co in range(1, len(sites) + 1):
        system = slab.copy()
        for index in select_distant_subset(slab, sites, n_co):
            molecule = make_adsorbate("CO", "C_down")
            position = slab.positions[index]
            molecule.translate([position[0], position[1], position[2] + 2.5])
            system += molecule
        system, e_system, _ = relax_atoms(system, calculator)
        value = coverage_adsorption_energy(e_system, e_slab, e_co, n_co)
        write(str(args.output / f"coverage_{n_co}co.cif"), system)
        results.append({
            "coverage_ML": n_co / len(sites),
            "n_CO": n_co,
            "n_Sn5c": len(sites),
            "E_system_eV": e_system,
            "E_ads_per_CO_eV": value,
        })
        print(f"theta={n_co / len(sites):.2f}: E_ads={value:.6f} eV/CO")
    with open(args.output / "coverage_results.json", "w", encoding="utf-8") as handle:
        json.dump({"E_slab_eV": e_slab, "E_CO_gas_eV": e_co, "results": results}, handle, indent=2)


if __name__ == "__main__":
    main()
