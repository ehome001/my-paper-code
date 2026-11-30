"""Initial molecular geometries and orientation conventions from legacy code."""

import numpy as np
from ase import Atoms
from ase.optimize import BFGS

ORIENTATIONS = {
    "CO": ["C_down", "O_down", "horizontal_x", "horizontal_y"],
    "CO2": ["vertical", "horizontal_x", "horizontal_y"],
    "H2O": ["O_down", "H_down", "horizontal_x", "horizontal_y"],
    "N2": ["vertical", "horizontal_x", "horizontal_y"],
    "O2": ["vertical", "horizontal_x", "horizontal_y"],
    "H2": ["vertical", "horizontal_x", "horizontal_y"],
    "HCl": ["H_down", "Cl_down", "horizontal_x", "horizontal_y"],
    "HF": ["H_down", "F_down", "horizontal_x", "horizontal_y"],
    "HCN": ["N_down", "H_down", "horizontal_x", "horizontal_y"],
    "NO": ["N_down", "O_down", "horizontal_x", "horizontal_y"],
}

N_ADSORBATE_ATOMS = {
    "CO": 2, "CO2": 3, "H2O": 3, "N2": 2, "O2": 2, "H2": 2,
    "HCl": 2, "HF": 2, "HCN": 3, "NO": 2,
}


def _diatomic(formula, distance, orientation, down=None):
    if down is not None:
        first, second = formula[0], formula[1]
        symbols = [first, second] if down == first else [second, first]
        return Atoms(symbols, positions=[[0, 0, 0], [0, 0, distance]])
    if orientation == "horizontal_x":
        return Atoms(formula, positions=[[0, 0, 0], [distance, 0, 0]])
    if orientation == "horizontal_y":
        return Atoms(formula, positions=[[0, 0, 0], [0, distance, 0]])
    return Atoms(formula, positions=[[0, 0, 0], [0, 0, distance]])


def make_adsorbate(name, orientation="default"):
    """Return an isolated molecule in one of the screened orientations."""
    if name == "CO":
        if orientation in ("C_down", "O_down"):
            return _diatomic("CO", 1.128, orientation, down=orientation[0])
        return _diatomic("CO", 1.128, orientation)
    if name == "O2":
        return _diatomic("O2", 1.21, orientation)
    if name == "N2":
        return _diatomic("N2", 1.098, orientation)
    if name == "H2":
        return _diatomic("H2", 0.74, orientation)
    if name == "HCl":
        if orientation in ("H_down", "Cl_down"):
            return _diatomic("HCl", 1.275, orientation, down=orientation.split("_")[0])
        return _diatomic("HCl", 1.275, orientation)
    if name == "HF":
        if orientation in ("H_down", "F_down"):
            return _diatomic("HF", 0.917, orientation, down=orientation.split("_")[0])
        return _diatomic("HF", 0.917, orientation)
    if name == "NO":
        if orientation in ("N_down", "O_down"):
            return _diatomic("NO", 1.151, orientation, down=orientation[0])
        return _diatomic("NO", 1.151, orientation)
    if name == "CO2":
        d = 1.162
        positions = {
            "vertical": [[0, 0, -d], [0, 0, 0], [0, 0, d]],
            "horizontal_x": [[-d, 0, 0], [0, 0, 0], [d, 0, 0]],
            "horizontal_y": [[0, -d, 0], [0, 0, 0], [0, d, 0]],
            "default": [[0, 0, -d], [0, 0, 0], [0, 0, d]],
        }
        if orientation not in positions:
            raise ValueError(f"Unsupported CO2 orientation: {orientation}")
        return Atoms("OCO", positions=positions[orientation])
    if name == "H2O":
        d = 0.958
        half_angle = np.radians(104.5) / 2
        x = d * np.sin(half_angle)
        z = d * np.cos(half_angle)
        base = [[0, 0, 0], [x, 0, z], [-x, 0, z]]
        if orientation == "H_down":
            base = [[0, 0, 0], [x, 0, -z], [-x, 0, -z]]
        elif orientation == "horizontal_x":
            base = [[a, c, b] for a, b, c in base]
        elif orientation == "horizontal_y":
            base = [[b, a, c] for a, b, c in base]
        elif orientation not in ("O_down", "default"):
            raise ValueError(f"Unsupported H2O orientation: {orientation}")
        return Atoms("OHH", positions=base)
    if name == "HCN":
        d_hc, d_cn = 1.066, 1.155
        if orientation == "N_down":
            positions = [[0, 0, d_hc + d_cn], [0, 0, d_cn], [0, 0, 0]]
        elif orientation == "horizontal_x":
            positions = [[0, 0, 0], [d_hc, 0, 0], [d_hc + d_cn, 0, 0]]
        elif orientation == "horizontal_y":
            positions = [[0, 0, 0], [0, d_hc, 0], [0, d_hc + d_cn, 0]]
        else:
            positions = [[0, 0, 0], [0, 0, d_hc], [0, 0, d_hc + d_cn]]
        return Atoms("HCN", positions=positions)
    raise ValueError(f"Unknown adsorbate: {name}")


def place_adsorbate_on_site(slab, site_index, name, orientation="default", height=2.5):
    """Place the molecule's lowest atom at the requested height above a site."""
    position = slab.positions[site_index]
    molecule = make_adsorbate(name, orientation)
    bottom_z = molecule.positions[:, 2].min()
    molecule.translate([position[0], position[1], position[2] + height - bottom_z])
    system = slab.copy() + molecule
    system.pbc = True
    return system


def gas_phase_energy(name, calculator, relax=True, fmax=0.05, max_steps=200):
    """Return the isolated-molecule energy in a periodic box.

    relax=True follows the final manuscript. Most legacy scripts instead used
    a single-point energy of the initial geometry; this difference is recorded
    in docs/manuscript_alignment.md and can change absolute reference energies.
    """
    molecule = make_adsorbate(name)
    molecule.center(vacuum=10.0)
    molecule.pbc = True
    molecule.calc = calculator
    if relax:
        BFGS(molecule, logfile=None).run(fmax=fmax, steps=max_steps)
    return float(molecule.get_potential_energy()), molecule
