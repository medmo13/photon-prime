"""Pytest verification suite for FMMAX accuracy, autodiff parity, and Meep FDTD agreement."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from photon_prime.benchmarks.fmmax_grating import (
    solve_grating_spectrum,
    verify_autodiff_gradient,
)
from photon_prime.config import CANONICAL_GRATING, RESULTS_DIR, ROOT_DIR


def _load_or_run_parity_metrics() -> dict:
    metrics_path = RESULTS_DIR / "parity_metrics.json"
    if not metrics_path.exists():
        script = ROOT_DIR / "scripts" / "verify_solvers.py"
        subprocess.run([sys.executable, str(script)], check=True)
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def test_fmmax_energy_conservation() -> None:
    wls = np.linspace(1.25, 1.40, 41)
    sym = solve_grating_spectrum(wls, CANONICAL_GRATING.w_sym, CANONICAL_GRATING.w_sym)
    asym = solve_grating_spectrum(wls, CANONICAL_GRATING.w1_asym, CANONICAL_GRATING.w2_asym)
    assert np.max(np.abs(sym["R"] + sym["T"] - 1.0)) < 1e-6
    assert np.max(np.abs(asym["R"] + asym["T"] - 1.0)) < 1e-6


def test_fmmax_harmonic_convergence() -> None:
    wls = np.linspace(1.22, 1.42, 61)
    r71 = solve_grating_spectrum(
        wls, CANONICAL_GRATING.w1_asym, CANONICAL_GRATING.w2_asym, approximate_num_terms=71
    )
    r91 = solve_grating_spectrum(
        wls, CANONICAL_GRATING.w1_asym, CANONICAL_GRATING.w2_asym, approximate_num_terms=91
    )
    assert np.max(np.abs(r71["T"] - r91["T"])) < 1e-3


def test_fmmax_autodiff_matches_finite_difference() -> None:
    res = verify_autodiff_gradient(
        wavelength=1.323,
        w1=CANONICAL_GRATING.w1_asym,
        w2=CANONICAL_GRATING.w2_asym,
    )
    assert res["rel_error"] < 1e-4


def test_cross_solver_parity_metrics() -> None:
    metrics = _load_or_run_parity_metrics()
    assert (RESULTS_DIR / "parity_check_grating.png").exists()
    assert metrics["fmmax_max_energy_err"] < 1e-6
    assert metrics["fmmax_conv_71_vs_91_max"] < 1e-3
    assert metrics["fmmax_grad_rel_error"] < 1e-4
    assert metrics["meep_sym_max_energy_err"] < 1e-2
    assert metrics["meep_asym_max_energy_err"] < 1e-2
    # Dark BIC in symmetric case vs deep q-BIC Fano dip in asymmetric case
    assert metrics["sym_min_T_fmmax"] > 0.45
    assert metrics["sym_min_T_meep"] > 0.45
    assert metrics["asym_min_T_fmmax"] < 0.15
    assert metrics["asym_min_T_meep"] < 0.15
    # Quantitative cross-solver agreement (sub-grid resonance shift, lineshape, off-res, raw)
    assert abs(metrics["delta_lambda0_rel_pct"]) < 0.25
    assert metrics["sym_rms_T"] < 0.005
    assert metrics["asym_off_resonance_rms_T"] < 0.01
    assert metrics["asym_aligned_rms_T"] < 0.015
    assert metrics["asym_rms_T"] < 0.05
