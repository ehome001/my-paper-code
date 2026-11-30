"""Langevin NVT molecular dynamics with portable, explicit outputs."""

import json
from pathlib import Path

import numpy as np
from ase import units
from ase.constraints import FixAtoms
from ase.io import write
from ase.io.trajectory import TrajectoryWriter
from ase.md import MDLogger
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import (
    MaxwellBoltzmannDistribution,
    Stationary,
    ZeroRotation,
)

from .surfaces import fixed_bottom_mask


def run_langevin_md(
    atoms,
    calculator,
    temperature_K,
    output_dir,
    total_steps=10000,
    timestep_fs=1.0,
    friction=0.01,
    log_interval=50,
    trajectory_interval=100,
    seed=None,
    track_co=False,
):
    """Run MD and save NPZ time series, an ASE trajectory, and final structure.

    Defaults match the manuscript: 1 fs time step, 10 ps total time, 0.01 fs^-1
    friction, and energy sampling every 50 fs. The legacy HCN/NO script exposed
    a 5000-step default despite its logs showing 10000-step production runs;
    this shared implementation always uses the explicit total_steps argument.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atoms.calc = calculator
    atoms.pbc = True
    atoms.set_constraint(FixAtoms(mask=fixed_bottom_mask(atoms)))

    if seed is not None:
        np.random.seed(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K)
    Stationary(atoms)
    ZeroRotation(atoms)

    timestep = timestep_fs * units.fs
    dynamics = Langevin(
        atoms,
        timestep=timestep,
        temperature_K=temperature_K,
        friction=friction,
    )
    trajectory_path = output_dir / "md_trajectory.traj"
    writer = TrajectoryWriter(str(trajectory_path), mode="w")
    logger = MDLogger(
        dynamics,
        atoms,
        str(output_dir / "md_log.txt"),
        header=True,
        stress=False,
        peratom=True,
        mode="w",
    )
    dynamics.attach(logger, interval=log_interval)
    dynamics.attach(lambda: writer.write(atoms), interval=trajectory_interval)

    keys = ["time_ps", "potential", "kinetic", "total", "temperature"]
    if track_co:
        keys += ["co_distance", "co_height", "c_sn_distance"]
    energies = {key: [] for key in keys}
    n_total = len(atoms)
    c_index = n_total - 2 if track_co else None
    o_index = n_total - 1 if track_co else None

    def collect():
        step = dynamics.get_number_of_steps()
        potential = atoms.get_potential_energy() / n_total
        kinetic = atoms.get_kinetic_energy() / n_total
        energies["time_ps"].append(step * timestep_fs / 1000.0)
        energies["potential"].append(potential)
        energies["kinetic"].append(kinetic)
        energies["total"].append(potential + kinetic)
        energies["temperature"].append(atoms.get_temperature())
        if track_co:
            energies["co_distance"].append(
                atoms.get_distance(c_index, o_index, mic=True)
            )
            slab_top = atoms.positions[:-2, 2].max()
            energies["co_height"].append(
                atoms.positions[[c_index, o_index], 2].mean() - slab_top
            )
            sn_indices = [i for i in range(n_total - 2) if atoms.symbols[i] == "Sn"]
            energies["c_sn_distance"].append(
                min(atoms.get_distances(c_index, sn_indices, mic=True))
            )

    dynamics.attach(collect, interval=log_interval)
    try:
        dynamics.run(total_steps)
    finally:
        writer.close()

    arrays = {key: np.asarray(value, dtype=float) for key, value in energies.items()}
    np.savez(output_dir / "md_energies.npz", **arrays)
    write(str(output_dir / "final_structure.cif"), atoms)

    half = len(arrays["potential"]) // 2
    metrics = {
        "temperature_target_K": float(temperature_K),
        "total_steps": int(total_steps),
        "timestep_fs": float(timestep_fs),
        "friction_fs^-1": float(friction),
        "seed": seed,
        "n_atoms": n_total,
        "potential_mean_eV_per_atom": float(arrays["potential"].mean()),
        "potential_second_half_mean_eV_per_atom": float(
            arrays["potential"][half:].mean()
        ),
        "temperature_mean_K": float(arrays["temperature"].mean()),
        "temperature_second_half_mean_K": float(arrays["temperature"][half:].mean()),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return arrays, metrics
