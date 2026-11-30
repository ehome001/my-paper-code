"""Rutile SnO2 bulk and surface construction.

The (110) builder preserves the production logic in chgnet_co_sno2_md.py.
Generic facet and stoichiometry-variant helpers are provided for transparency,
but the original production files for those calculations were not present in
the legacy directory; see docs/manuscript_alignment.md.
"""

from ase import Atoms
from ase.neighborlist import NeighborList, natural_cutoffs

A_RUTILE = 4.737
C_RUTILE = 3.186
U_OXYGEN = 0.307


def build_sno2_bulk():
    """Return the six-atom rutile SnO2 unit cell used in the calculations."""
    u = U_OXYGEN
    return Atoms(
        symbols=["Sn", "Sn", "O", "O", "O", "O"],
        scaled_positions=[
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (u, u, 0.0),
            (1.0 - u, 1.0 - u, 0.0),
            (0.5 - u, 0.5 + u, 0.5),
            (0.5 + u, 0.5 - u, 0.5),
        ],
        cell=[(A_RUTILE, 0, 0), (0, A_RUTILE, 0), (0, 0, C_RUTILE)],
        pbc=True,
    )


def build_sno2_slab(miller_index=(1, 1, 0), size=(2, 2, 5), vacuum=15.0):
    """Build a symmetric pymatgen slab and convert it to an ASE supercell.

    Only (1, 1, 0) with size=(2, 2, 5) is linked to supplied legacy outputs.
    Other Miller indices require independent validation of termination,
    thickness, and fixed-layer choices before production use.
    """
    from pymatgen.core.structure import Lattice, Structure
    from pymatgen.core.surface import SlabGenerator
    from pymatgen.io.ase import AseAtomsAdaptor

    lattice = Lattice.from_parameters(
        A_RUTILE, A_RUTILE, C_RUTILE, 90, 90, 90
    )
    u = U_OXYGEN
    structure = Structure(
        lattice,
        ["Sn", "Sn", "O", "O", "O", "O"],
        [
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (u, u, 0.0),
            (1.0 - u, 1.0 - u, 0.0),
            (0.5 - u, 0.5 + u, 0.5),
            (0.5 + u, 0.5 - u, 0.5),
        ],
    )

    target_sn_count = 2 * size[2]
    selected = None
    slabs = []
    for scale in (3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2):
        generator = SlabGenerator(
            structure,
            miller_index=tuple(miller_index),
            min_slab_size=size[2] * scale,
            min_vacuum_size=vacuum,
            center_slab=True,
        )
        slabs = generator.get_slabs(symmetrize=True, tol=0.1)
        for slab in slabs:
            n_sn = sum(site.specie.symbol == "Sn" for site in slab)
            n_o = sum(site.specie.symbol == "O" for site in slab)
            if n_sn == target_sn_count and n_o == 2 * n_sn:
                selected = slab
                break
        if selected is not None:
            break

    if selected is None:
        if not slabs:
            raise RuntimeError("pymatgen did not generate a symmetric slab")
        selected = slabs[0]
        print("Warning: using the first symmetric slab; verify its stoichiometry")

    selected = selected.get_orthogonal_c_slab()
    atoms = AseAtomsAdaptor().get_atoms(selected).repeat((size[0], size[1], 1))
    atoms.pbc = True
    atoms.calc = None
    return atoms


def build_sno2_110_slab(size=(2, 2, 5), vacuum=15.0):
    """Build the SnO2(110) slab used by the supplied production outputs."""
    return build_sno2_slab((1, 1, 0), size=size, vacuum=vacuum)


def fixed_bottom_mask(atoms, fraction=0.15):
    """Return the legacy bottom-region mask used during MD."""
    z = atoms.positions[:, 2]
    threshold = z.min() + fraction * (z.max() - z.min())
    return z < threshold


def identify_surface_sites(slab, top_width=2.0):
    """Identify Sn5c, Sn6c, O2c, and O3c sites by legacy coordination rules."""
    z = slab.positions[:, 2]
    top_indices = [i for i in range(len(slab)) if z[i] > z.max() - top_width]
    cutoffs = natural_cutoffs(slab, mult=1.1)
    neighbors = NeighborList(cutoffs, self_interaction=False, bothways=True)
    neighbors.update(slab)
    sites = {"Sn5c": [], "Sn6c": [], "O2c": [], "O3c": []}
    for index in top_indices:
        coordination = len(neighbors.get_neighbors(index)[0])
        symbol = slab.symbols[index]
        if symbol == "Sn":
            sites["Sn5c" if coordination <= 7 else "Sn6c"].append(index)
        elif symbol == "O":
            sites["O2c" if coordination <= 2 else "O3c"].append(index)
    return sites


def pick_site_near_center(slab, indices):
    """Pick the listed site closest to the xy center, preserving legacy logic."""
    if not indices:
        raise ValueError("No surface sites were supplied")
    center = (slab.cell[0] + slab.cell[1])[:2] / 2
    return min(indices, key=lambda i: ((slab.positions[i, :2] - center) ** 2).sum())


def pick_different_site(slab, indices, excluded):
    """Pick the separated Sn5c site used by the legacy co-adsorption setup."""
    center = (slab.cell[0] + slab.cell[1])[:2] / 2
    candidates = [i for i in indices if i != excluded]
    if not candidates:
        raise ValueError("No alternative surface site is available")
    excluded_xy = slab.positions[excluded, :2]

    def score(i):
        xy = slab.positions[i, :2]
        separation = ((xy - excluded_xy) ** 2).sum() ** 0.5
        centrality = ((xy - center) ** 2).sum() ** 0.5
        return separation - 0.3 * centrality

    return max(candidates, key=score)


def make_oxygen_poor_110(slab, site_index=None):
    """Return a copy with one bridging O removed and the removed position.

    This is a reconstructed input helper, not a validated copy of the missing
    production script for the manuscript's oxygen-poor model.
    """
    sites = identify_surface_sites(slab)
    if site_index is None:
        site_index = pick_site_near_center(slab, sites["O2c"])
    position = slab.positions[site_index].copy()
    variant = slab.copy()
    del variant[site_index]
    return variant, position


def make_oxygen_rich_110(slab, site_index=None, height=1.5):
    """Return a copy with one O adatom above an Sn5c site.

    This is a reconstructed input helper, not a validated copy of the missing
    production script for the manuscript's oxygen-rich model.
    """
    sites = identify_surface_sites(slab)
    if site_index is None:
        site_index = pick_site_near_center(slab, sites["Sn5c"])
    position = slab.positions[site_index].copy()
    position[2] += height
    variant = slab.copy()
    variant.append(Atoms("O", positions=[position])[0])
    return variant
