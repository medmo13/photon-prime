"""Centralized configuration for photon_prime solvers and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
DOCS_DIR = ROOT_DIR / "docs"
LITERATURE_DIR = ROOT_DIR / "literature"
MEEP_PYTHON = ROOT_DIR / ".tools" / "envs" / "meep" / "bin" / "python"

JAX_PLATFORM = "cpu"
JAX_ENABLE_X64 = True


@dataclass(frozen=True)
class CanonicalGratingSpec:
    """Dimerized Si-on-SiO2 quasi-BIC grating benchmark geometry (micrometers)."""

    period_x: float = 0.90
    thickness: float = 0.25
    n_si: float = 3.48
    n_sub: float = 1.45
    n_air: float = 1.00
    x1_frac: float = 0.25
    x2_frac: float = 0.75
    w_sym: float = 0.27
    w1_asym: float = 0.30
    w2_asym: float = 0.24
    fmmax_nx: int = 512
    fmmax_num_terms: int = 71
    meep_resolution: int = 80


CANONICAL_GRATING = CanonicalGratingSpec()
