# photon-prime

**Mode-Free Integer Tensor-Core Electrodynamics for Slanted-Sidewall Nonlocal Metasurfaces**

[![CI](https://github.com/medmo13/photon-prime/actions/workflows/ci.yml/badge.svg)](https://github.com/medmo13/photon-prime/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.0.1-blue)](https://github.com/medmo13/photon-prime/releases/tag/v1.0.1)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0003--4727--3658-a6ce39)](https://orcid.org/0000-0003-4727-3658)

`photon-prime` implements a differentiable, zero-FP64 electrodynamics solver and fabrication-aware inverse-design workflow for slanted-sidewall nonlocal and quasi-BIC metasurfaces, designed to achieve double-precision fidelity on consumer and mobile workstation GPUs with throttled native FP64 throughput.

## Core Capabilities

- **Zero-FP64 Mode-Free Scattering-Matrix RCWA (1D TE & 3D Vector):** Regularized positive-reference thin-slice Redheffer propagation using degree-8 Horner expansion (1D) and degree-16 Paterson–Stockmeyer propagation (3D), powered by signed 7-bit `INT8` Ozaki tensor-core matrix multiplication with mixed-precision iterative refinement and exact Wirtinger adjoints.
- **Exact Conic-Threshold Slanted-Sidewall SSP:** Closed-form threshold inversion mapping plasma-etch sidewall taper angles (75°–90°) and critical-dimension bias directly into differentiable multi-slice permittivity stacks for minimax optimization across fabrication corners.
- **3D Vertical-Symmetry ($\sigma_z$) Physics:** Dispersive Sellmeier c-Si / $\mathrm{SiO_2}$ modeling, Feshbach odd/even operator ratios, Cartesian multipole decomposition (ED, MD, TD, EQ, MQ), and oxide-clad top-to-bottom reflection asymmetry.
- **Foundry Verification Pipeline:** Checkpointed 3D $C_{4v}$ Laplacian inverse design (< 900 MiB VRAM), biomedical cell micrograph evaluation (`scikit-image` `cell.png`, SHA-256 `8d23a7fb81f7cc877cd09f330357fc7f595651306e84e17252f6e0a1b3f61515`), 1 nm-grid `220 nm` SOI GDSII layout export with DRC checks, and independent Meep FDTD scripts.

## Repository Layout

```text
src/photon_prime/
  vector3d/          # 3D bi-periodic RCWA, PS-16 propagator, INT8 Ozaki, Sellmeier, multipoles, 2D SSP
scripts/             # Inverse-design, cell benchmark, GDSII export, and Meep FDTD drivers
tests/               # Automated parity, unitarity, autodiff, and multipole verification suite
results/             # Machine-readable JSON benchmark artifacts and 1 nm-grid GDSII layouts
  phase_b_3d_laplacian/
    design_3d_c4v_laplacian.json
    cell_benchmark_metrics.json
    gds_drc_report.json
    meep_3d_c4v_validation.json
    meep_3d_c4v_res50_spectrum.json
    photon_prime_3d_c4v_laplacian_1550nm.gds
```

## Quickstart

### Environments
This project was verified on Linux with an NVIDIA RTX A500 Laptop GPU (4 GiB VRAM) using three clean environments:
- **PyTorch / CUDA (3D `vector3d` & `INT8` Ozaki):** `python3` with `torch`, `numpy`, `scipy`, `matplotlib`, `Pillow`, `pytest`.
- **JAX / GDSII (`gdstk`):** `.venv` (`python>=3.12,<3.13`, `uv sync`).
- **Meep FDTD (optional independent verification):** isolated conda/mamba environment containing `meep`.

### Run Verification & Quality Checks

```bash
ruff check src tests scripts
pyright src
PYTHONPATH=src python3 -m pytest tests/test_vector3d.py -v
uv run pytest tests/test_1d_solvers.py tests/test_solver_parity.py -v
```

### Reproduce the 3D $C_{4v}$ SOI Laplacian Study

```bash
PYTHONPATH=src python3 scripts/run_3d_c4v_laplacian.py
PYTHONPATH=src python3 scripts/run_3d_cell_benchmark.py
PYTHONPATH=src python3 scripts/export_3d_gds_and_meep.py
```

The input biomedical cell image is fetched directly from the public `scikit-image` v0.22.0 release:
`https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/cell.png`

## Citation

If you use this codebase, GDSII mask layouts, or benchmark datasets, please cite `CITATION.cff`:

- **Author:** Mohammed Benaissa (<med.benaissa.dz@gmail.com>)
- **Affiliation:** Abou Bekr Belkaid University of Tlemcen, Tlemcen, Algeria
- **ORCID:** <https://orcid.org/0000-0003-4727-3658>
- **Repository:** <https://github.com/medmo13/photon-prime> (release `v1.0.1`)

## License

Released under the [MIT License](LICENSE).
