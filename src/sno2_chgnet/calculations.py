"""Energy definitions, geometry relaxation, and thermal corrections."""

import time

import numpy as np
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from .surfaces import fixed_bottom_mask


def relax_atoms(
    atoms,
    calculator,
    fmax=0.05,
    max_steps=200,
    fix_bottom=True,
    bottom_fraction=0.15,
    trajectory=None,
):
    """Relax a structure with ASE BFGS and optionally fix the bottom region."""
    atoms.calc = calculator
    if fix_bottom:
        atoms.set_constraint(FixAtoms(mask=fixed_bottom_mask(atoms, bottom_fraction)))
    start = time.time()
    BFGS(atoms, trajectory=trajectory, logfile=None).run(fmax=fmax, steps=max_steps)
    elapsed = time.time() - start
    energy = float(atoms.get_potential_energy())
    return atoms, energy, elapsed


def adsorption_energy(e_system, e_slab, e_gas):
    """Eq. (1): E_ads = E(adsorbate/slab) - E(slab) - E(gas)."""
    return float(e_system - e_slab - e_gas)


def coverage_adsorption_energy(e_system, e_slab, e_gas, n_adsorbates):
    """Eq. (2): average adsorption energy per adsorbate."""
    if n_adsorbates <= 0:
        raise ValueError("n_adsorbates must be positive")
    return float((e_system - e_slab - n_adsorbates * e_gas) / n_adsorbates)


def interaction_energy(e_ab, e_a, e_b, e_slab):
    """Eq. (3): negative values indicate a stabilizing interaction."""
    return float(e_ab - e_a - e_b + e_slab)


def thermal_correction(
    e_ads_0k,
    e_system_0k,
    potential_per_atom,
    n_total,
    n_adsorbate_atoms,
):
    """Apply Eq. (4), averaging the second half of per-atom potential energies.

    The result is the manuscript's heuristic potential-energy metric, not an
    adsorption free energy. n_adsorbate_atoms must be the actual atom count:
    CO=2, CO2=3, H2O=3, HCN=3, and NO=2.
    """
    values = np.asarray(potential_per_atom, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("potential_per_atom must be a one-dimensional time series")
    if not 0 < n_adsorbate_atoms <= n_total:
        raise ValueError("Require 0 < n_adsorbate_atoms <= n_total")
    equilibrated = values[len(values) // 2 :]
    e_system_t = float(np.mean(equilibrated)) * n_total
    return float(
        e_ads_0k
        + (e_system_t - e_system_0k) * n_adsorbate_atoms / n_total
    )
