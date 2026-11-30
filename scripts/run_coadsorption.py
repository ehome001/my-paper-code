"""Calculate site-specific CO+X interaction energies with Eq. (3).

All four X orientations are screened for both the isolated X/slab and CO+X/slab
systems. CO remains C-down at the central Sn5c site, matching the unified legacy
workflow. Other site combinations require separate convergence checks.
"""

import argparse
import json
import sys
from pathlib import Path

from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sno2_chgnet.adsorbates import ORIENTATIONS, gas_phase_energy, make_adsorbate, place_adsorbate_on_site
from sno2_chgnet.calculations import interaction_energy, relax_atoms
from sno2_chgnet.calculator import load_chgnet_calculator
from sno2_chgnet.surfaces import identify_surface_sites, pick_different_site, pick_site_near_center


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coadsorbate", choices=[x for x in ORIENTATIONS if x != "CO"])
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
    sites = identify_surface_sites(slab)["Sn5c"]
    co_site = pick_site_near_center(slab, sites)
    x_site = pick_different_site(slab, sites, co_site)

    relax_gas = not args.single_point_gas
    e_co, _ = gas_phase_energy("CO", calculator, relax=relax_gas)
    e_x, _ = gas_phase_energy(args.coadsorbate, calculator, relax=relax_gas)
    co_single, e_co_system, _ = relax_atoms(
        place_adsorbate_on_site(slab, co_site, "CO", "C_down"), calculator
    )
    write(str(args.output / "single_CO.cif"), co_single)

    records = []
    for orientation in ORIENTATIONS[args.coadsorbate]:
        x_single, e_x_system, _ = relax_atoms(
            place_adsorbate_on_site(slab, x_site, args.coadsorbate, orientation), calculator
        )
        system = co_single.copy()
        molecule = make_adsorbate(args.coadsorbate, orientation)
        position = slab.positions[x_site]
        molecule.translate([
            position[0], position[1],
            position[2] + 2.5 - molecule.positions[:, 2].min(),
        ])
        system += molecule
        coadsorbed, e_ab, _ = relax_atoms(system, calculator)
        value = interaction_energy(e_ab, e_co_system, e_x_system, e_slab)
        write(str(args.output / f"single_{orientation}.cif"), x_single)
        write(str(args.output / f"coads_{orientation}.cif"), coadsorbed)
        records.append({
            "orientation": orientation,
            "E_X_system_eV": e_x_system,
            "E_CO_X_system_eV": e_ab,
            "E_int_eV": value,
        })
        print(f"{orientation}: E_int={value:.6f} eV")

    best = min(records, key=lambda row: row["E_int_eV"])
    summary = {
        "pair": f"CO + {args.coadsorbate}",
        "CO_site": int(co_site),
        "X_site": int(x_site),
        "E_slab_eV": e_slab,
        "E_CO_gas_eV": e_co,
        "E_X_gas_eV": e_x,
        "E_CO_system_eV": e_co_system,
        "gas_geometries_relaxed": relax_gas,
        "definition": "E_AB - E_A - E_B + E_slab; separately relaxed orientations",
        "results": records,
        "best_interaction": best,
    }
    with open(args.output / "results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
