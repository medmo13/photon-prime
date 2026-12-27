"""Unit tests verifying 1D Hermitian eigh, mode-free cos/sinc, mixed, and Ozaki RCWA."""

from __future__ import annotations

import numpy as np

from photon_prime.benchmarks.fmmax_grating import solve_grating_spectrum
from photon_prime.config import CANONICAL_GRATING
from photon_prime.solvers.rcwa_1d_hermitian import solve_spectrum_eigh, transmittance_eigh
from photon_prime.solvers.rcwa_1d_modefree import (
    solve_spectrum_modefree,
    transmittance_modefree,
)


def test_1d_solvers_match_fmmax_float64() -> None:
    wls = np.linspace(1.30, 1.35, 31)
    spec = CANONICAL_GRATING
    fm = solve_grating_spectrum(
        wls, spec.w1_asym, spec.w2_asym, approximate_num_terms=51
    )
    assert fm["num_terms"] == 49

    res_eigh = solve_spectrum_eigh(
        wls, spec.w1_asym, spec.w2_asym, max_order=24, dtype="float64"
    )
    res_mf = solve_spectrum_modefree(
        wls, spec.w1_asym, spec.w2_asym, max_order=24, precision="float64"
    )

    assert np.max(np.abs(res_eigh["R"] + res_eigh["T"] - 1.0)) < 1e-12
    assert np.max(np.abs(res_mf["R"] + res_mf["T"] - 1.0)) < 1e-11
    assert np.max(np.abs(res_eigh["T"] - res_mf["T"])) < 1e-11
    # fmmax.fft._fft2 hardcodes float32 inside fftfreq for centered coordinates (~1e-6 on Q=368 slope)
    assert np.max(np.abs(res_eigh["T"] - fm["T"])) < 5e-6
    assert np.max(np.abs(res_mf["T"] - fm["T"])) < 5e-6


def test_1d_solvers_autodiff_matches_finite_difference() -> None:
    wl = 1.324
    w1, w2 = CANONICAL_GRATING.w1_asym, CANONICAL_GRATING.w2_asym
    eps = 1e-5

    for label, fn in [
        ("eigh_f64", lambda a, b: transmittance_eigh(wl, a, b, dtype="float64")),
        ("modefree_f64", lambda a, b: transmittance_modefree(wl, a, b, precision="float64")),
        ("modefree_mixed", lambda a, b: transmittance_modefree(wl, a, b, precision="mixed")),
        ("modefree_ozaki", lambda a, b: transmittance_modefree(wl, a, b, precision="ozaki")),
    ]:
        val, ad_grad = fn(w1, w2)
        fd_grad = np.array(
            [
                (fn(w1 + eps, w2)[0] - fn(w1 - eps, w2)[0]) / (2.0 * eps),
                (fn(w1, w2 + eps)[0] - fn(w1, w2 - eps)[0]) / (2.0 * eps),
            ],
            dtype=np.float64,
        )
        rel_err = float(np.linalg.norm(ad_grad - fd_grad) / np.linalg.norm(fd_grad))
        assert np.isfinite(val) and np.all(np.isfinite(ad_grad)), f"{label} produced non-finite"
        assert rel_err < 1e-5, f"{label} grad rel_err={rel_err:.3e}"


def test_modefree_mixed_and_ozaki_recover_float64_accuracy() -> None:
    wls = np.linspace(1.315, 1.335, 25)
    spec = CANONICAL_GRATING
    ref = solve_spectrum_modefree(
        wls, spec.w1_asym, spec.w2_asym, max_order=24, precision="float64"
    )
    for prec in ("mixed", "ozaki"):
        res = solve_spectrum_modefree(
            wls, spec.w1_asym, spec.w2_asym, max_order=24, precision=prec
        )
        max_err = float(np.max(np.abs(res["T"] - ref["T"])))
        assert max_err < 1e-10, f"{prec} precision max error {max_err:.3e} >= 1e-10"
