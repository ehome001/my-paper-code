# CHGNet-driven adsorption and molecular dynamics on SnO2

Source code, selected structures, processed data, and analysis workflows associated with the manuscript:

**Adsorption of CO and fire-related gases on SnO2 surfaces: a CHGNet-driven molecular dynamics study**

## Scope and status

This repository implements the workflow used to study CO and representative fire-related gases on rutile SnO2 surfaces. It combines the pretrained Crystal Hamiltonian Graph Neural Network (CHGNet) with geometry optimization, Langevin molecular dynamics (MD), adsorption-energy calculations, and a simplified temperature- and pressure-dependent sensor-response model.

**This is a cleaned development and review repository, not a certified end-to-end reproduction package.** The supplied response-model data and numerical plots have been regenerated, six numerical unit tests pass, and representative CO-oxidation snapshots have been extracted from an existing trajectory. The CHGNet production relaxations and MD simulations have not been rerun during repository cleanup. Several legacy outputs do not provide an unambiguous one-to-one audit trail to the manuscript; these items are explicitly recorded in [`docs/manuscript_alignment.md`](docs/manuscript_alignment.md) and in the relevant CSV columns. Resolve those items before describing the repository as a complete reproduction record.

The supplied code loads **CHGNet model 0.3.0** explicitly. The recorded production environment used **CHGNet Python package 0.3.8**; these two version numbers refer to different objects and must not be interchanged.

## Repository contents

```text
SnO2-CHGNet-fire-gas-adsorption/
├── README.md
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── configs/
│   ├── simulation.yaml             # Slab, relaxation, and MD settings
│   └── response.yaml               # Table 1 parameters and discrete T grids
├── src/sno2_chgnet/
│   ├── calculator.py               # Explicit CHGNet 0.3.0 model loading
│   ├── surfaces.py                 # Rutile bulk, slabs, sites, and constraints
│   ├── adsorbates.py               # Molecular geometries and gas references
│   ├── calculations.py             # Eqs. (1)-(4) and BFGS relaxation
│   ├── md.py                       # Langevin NVT production entry point
│   ├── co_oxidation.py             # Geometry-based trajectory analysis
│   └── response_model.py           # Eqs. (5)-(11)
├── scripts/
│   ├── run_adsorption.py           # Orientation screening and E_ads
│   ├── run_coverage.py             # Ordered CO coverage calculations
│   ├── run_coadsorption.py         # Site-specific CO+X interactions
│   ├── run_md.py                   # One finite-temperature MD simulation
│   ├── analyze_md.py               # Apply Eq. (4) to an existing NPZ file
│   ├── extract_co_oxidation.py     # Select Figure 5 representative frames
│   ├── run_response_model.py       # Generate Figure 7 and 8 CSV data
│   └── plot_figures.py             # Plot Figures 3, 4, 7, and 8 from CSV
├── structures/
│   ├── initial/                    # Supplied relaxed SnO2(110) slab input
│   ├── relaxed/single_adsorption/  # Selected legacy final structures
│   ├── relaxed/coverage_coadsorption/
│   └── md_snapshots/               # Initial, O-C-O intermediate, final CO frames
├── data/
│   ├── tables/                     # Manuscript Tables 1-4 with provenance
│   ├── figures/                    # Numerical data for Figures 3, 4, 7, 8
│   ├── processed/                  # Coverage, co-adsorption, oxidation data
│   └── provenance/                 # Small original JSON/TXT records and map
├── figures/                        # Regenerated numerical plots
├── tests/                          # Six numerical unit tests
└── docs/
    ├── reproduction.md             # Installation and execution instructions
    ├── data_dictionary.md          # Actual schemas, units, and conventions
    ├── manuscript_alignment.md     # Verified matches and unresolved discrepancies
    └── raw_data_archive_manifest.csv
```

Large trajectories, virtual environments, cached model files, word-processing files, literature collections, and unrelated legacy projects are intentionally excluded.

## Manuscript-to-file mapping

| Manuscript item | Supplied repository files |
|---|---|
| Table 1: response parameters | `configs/response.yaml`; `data/tables/table1_response_parameters.csv` |
| Table 2: CHGNet-DFT benchmark | `data/tables/table2_chgnet_dft_benchmark.csv`; two CO/(110) structures |
| Table 3: single-molecule adsorption | `data/tables/table3_adsorption_energies.csv`; selected legacy structures with explicit cross-check warnings |
| Table 4: co-adsorption interactions | `data/tables/table4_coadsorption_interactions.csv`; selected structures and finite-temperature provenance |
| Figure 1: surface models | `structures/initial/`; `src/sno2_chgnet/surfaces.py` |
| Figure 2: representative configurations | Selected structures under `structures/relaxed/single_adsorption/`; no automated figure renderer is supplied |
| Figure 3: temperature-dependent adsorption | `data/figures/figure3_adsorption_vs_temperature.csv`; `scripts/plot_figures.py` |
| Figure 4: MD energy time series | `data/figures/figure4_md_energy_timeseries.csv`; `scripts/plot_figures.py` |
| Figure 5: CO oxidation sequence | `structures/md_snapshots/`; `scripts/extract_co_oxidation.py` |
| Figure 6: coverage and co-adsorption | `data/processed/coverage_adsorption.csv`; `structures/relaxed/coverage_coadsorption/` |
| Figures 7-8: normalized response | `src/sno2_chgnet/response_model.py`; `scripts/run_response_model.py`; corresponding CSV files |

The generated PNG files are numerical views of the supplied data, not claims of pixel-identical reproduction of the submitted artwork.

## Installation

Python 3.9.13 was used in the recorded production environment. Create an isolated environment and install the declared dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The recorded versions are Python 3.9.13, ASE 3.26.0, CHGNet package 0.3.8, CHGNet model 0.3.0, PyTorch 2.8.0+cpu, NumPy 1.26.4, pymatgen 2024.5.1, Matplotlib 3.9.4, pandas 2.3.3, and PyYAML 6.0.3. CUDA is selected automatically when available; pass `--device cpu` for a CPU-only run. The original calculations were not rerun in a newly created environment during cleanup.

## Verified lightweight workflow

Run these commands from the repository root. They do not start a CHGNet production calculation.

```bash
python scripts/run_response_model.py
python scripts/plot_figures.py --figure all
```

For the numerical tests, expose `src/` on the module path first:

```bash
# Linux/macOS
PYTHONPATH=src python -m unittest discover -s tests -v

# Windows PowerShell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

All six tests pass in the recorded legacy Python environment. Syntax compilation also passes for `src/`, `scripts/`, and `tests/`.

## Production entry points

The following commands start new CHGNet calculations and write to separate result directories:

```bash
python scripts/run_adsorption.py CO --output results/co_adsorption
python scripts/run_coverage.py --output results/co_coverage
python scripts/run_coadsorption.py O2 --output results/co_o2
python scripts/run_md.py structures/relaxed/single_adsorption/CO_110_Sn5c.cif 300 \
  --output results/co_300K --track-co --seed 42
```

Gas-phase references are relaxed by default to follow the manuscript protocol. `--single-point-gas` preserves the unrelaxed-reference behavior found in many legacy scripts and can change absolute adsorption energies. See [`docs/reproduction.md`](docs/reproduction.md) for analysis commands and details.

The refactored entry points are portable implementations, not byte-for-byte copies of every original production script. They must not be expected to reproduce legacy stochastic trajectories frame by frame. In particular, the legacy outputs did not record random seeds, and the corrected Eq. (4) implementation uses the actual adsorbate atom count.

## Raw trajectory archive

Five 300-700 K CO/Sn5c trajectories and their NPZ files are listed with sizes and SHA256 hashes in `docs/raw_data_archive_manifest.csv`. They are not committed here. The archive DOI fields remain `PENDING`; replace them only after the files have been deposited in a durable repository and the deposited copies have been checked against the manifest.

## Citation and authors

Authors listed in `CITATION.cff`: Hong Yi, Yuhan Jiang, Fei Wang, and Shuangfeng Wang. Please cite the associated manuscript when publication details become available, together with the original CHGNet method:

B. Deng et al., "CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling," *Nature Machine Intelligence* **5** (2023) 1031-1041. https://doi.org/10.1038/s42256-023-00716-3

No manuscript DOI, repository DOI, ORCID, or repository URL has been invented or inserted.

## License

No license has been selected. Add an explicit license before public release if reuse or redistribution is intended; review the terms applicable to any third-party structures or archived data as well.
