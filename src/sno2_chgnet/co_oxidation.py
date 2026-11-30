"""Geometry-based analysis of CO oxidation in existing ASE trajectories."""

import numpy as np
from ase.io import Trajectory


def abstracted_lattice_oxygen(frame, cutoff=1.6):
    """Return lattice O indices bonded to the final C atom of a CO system."""
    n_atoms = len(frame)
    c_index = n_atoms - 2
    distances = frame.get_distances(c_index, range(n_atoms - 2), mic=True)
    return [
        i
        for i in range(n_atoms - 2)
        if frame.symbols[i] == "O" and distances[i] < cutoff
    ]


def reaction_onset(md_energies, break_distance=3.0, remain_above=2.6):
    """Return the first persistent C-Sn separation time in ps, or None."""
    time_ps = np.asarray(md_energies["time_ps"])
    distances = np.asarray(md_energies["c_sn_distance"])
    for i, distance in enumerate(distances):
        if distance > break_distance and np.all(distances[i:] > remain_above):
            return float(time_ps[i])
    return None


def select_representative_frames(trajectory_path, oxygen_cutoff=1.6):
    """Select initial, first O-C-O intermediate, and final frames.

    This reproduces the geometric selection logic needed for Figure 5. It does
    not calculate energies or assert a quantitative reaction barrier.
    """
    trajectory = Trajectory(str(trajectory_path))
    if len(trajectory) == 0:
        raise ValueError("The trajectory contains no frames")
    first_reacted = None
    for index in range(len(trajectory)):
        frame = trajectory[index]
        if abstracted_lattice_oxygen(frame, cutoff=oxygen_cutoff):
            first_reacted = index
            break
    if first_reacted is None:
        raise ValueError("No lattice-oxygen abstraction event was detected")
    indices = [0, first_reacted, len(trajectory) - 1]
    return [(i, trajectory[i]) for i in indices]
