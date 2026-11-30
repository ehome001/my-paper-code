# CHGNet-driven adsorption and molecular dynamics on SnO2

Source code, selected structures, processed data, and analysis workflows associated with the manuscript:

**Adsorption of CO and fire-related gases on SnO2 surfaces: a CHGNet-driven molecular dynamics study**

## Scope and status

This repository implements the workflow used to study CO and representative fire-related gases on rutile SnO2 surfaces. It combines the pretrained Crystal Hamiltonian Graph Neural Network (CHGNet) with geometry optimization, Langevin molecular dynamics (MD), adsorption-energy calculations, and a simplified temperature- and pressure-dependent sensor-response model.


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


The recorded versions are Python 3.9.13, ASE 3.26.0, CHGNet package 0.3.8, CHGNet model 0.3.0, PyTorch 2.8.0+cpu, NumPy 1.26.4, pymatgen 2024.5.1, Matplotlib 3.9.4, pandas 2.3.3, and PyYAML 6.0.3. CUDA is selected automatically when available; pass `--device cpu` for a CPU-only run. 


## Citation 
B. Deng et al., "CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling," *Nature Machine Intelligence* **5** (2023) 1031-1041. https://doi.org/10.1038/s42256-023-00716-3
