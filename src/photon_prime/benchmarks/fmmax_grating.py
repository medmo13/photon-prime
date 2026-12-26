"""Differentiable FMMAX (RCWA) solver for the canonical 1D q-BIC Si-on-SiO2 grating."""

from __future__ import annotations

import os
from typing import Dict, Tuple

# Ensure CPU/x64 and single-thread BLAS before importing NumPy/JAX to avoid thread oversubscription.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import fmmax
import jax
import jax.numpy as jnp
import numpy as np

from photon_prime.config import CANONICAL_GRATING, CanonicalGratingSpec

jax.config.update("jax_enable_x64", True)

_SPECTRUM_JIT_CACHE: dict = {}


def make_1d_grating_lattice_and_expansion(
    period_x: float,
    approximate_num_terms: int,
) -> Tuple[fmmax.LatticeVectors, fmmax.Expansion]:
    """Create a pure 1D-periodic lattice along x and symmetric Fourier expansion (G_y = 0)."""
    # Choose tiny transverse v so circular/parallelogramic truncation selects only G_y = 0.
    lattice = fmmax.LatticeVectors(
        u=jnp.asarray([period_x, 0.0], dtype=jnp.float64),
        v=jnp.asarray([0.0, 1e-3 * period_x], dtype=jnp.float64),
    )
    expansion = fmmax.generate_expansion(
        primitive_lattice_vectors=lattice,
        approximate_num_terms=approximate_num_terms,
        truncation=fmmax.Truncation.PARALLELOGRAMIC,
    )
    if not np.all(expansion.basis_coefficients[:, 1] == 0):
        raise ValueError(
            "Expected pure 1D expansion (G_y=0), got nonzero y harmonics: "
            f"{np.unique(expansion.basis_coefficients[:, 1])}"
        )
    return lattice, expansion


def _build_dimer_permittivity(
    x: jax.Array,
    w1: float | jax.Array,
    w2: float | jax.Array,
    spec: CanonicalGratingSpec,
    smooth_beta: float | None = None,
) -> jax.Array:
    """Build 1D permittivity profile along x for two Si bars in air."""
    eps_air = spec.n_air**2
    eps_si = spec.n_si**2
    c1 = spec.x1_frac * spec.period_x
    c2 = spec.x2_frac * spec.period_x

    if smooth_beta is None:
        dx = spec.period_x / float(x.shape[0])
        cell_lo = x - 0.5 * dx
        cell_hi = x + 0.5 * dx
        ov1 = jnp.clip((jnp.minimum(cell_hi, c1 + 0.5 * w1) - jnp.maximum(cell_lo, c1 - 0.5 * w1)) / dx, 0.0, 1.0)
        ov2 = jnp.clip((jnp.minimum(cell_hi, c2 + 0.5 * w2) - jnp.maximum(cell_lo, c2 - 0.5 * w2)) / dx, 0.0, 1.0)
        fill = jnp.clip(ov1 + ov2, 0.0, 1.0)
    else:
        m1 = jax.nn.sigmoid(smooth_beta * (0.5 * w1 - jnp.abs(x - c1)))
        m2 = jax.nn.sigmoid(smooth_beta * (0.5 * w2 - jnp.abs(x - c2)))
        fill = jnp.clip(m1 + m2, 0.0, 1.0)

    eps = eps_air + (eps_si - eps_air) * fill
    return eps[:, jnp.newaxis]


def _te_incident_amplitude(num_terms: int) -> jax.Array:
    """Return unit-amplitude TE (Ey-polarized, 0th-order) forward plane-wave vector."""
    # In FMMAX uniform media at kx0=ky0=0, mode index 0 is Ey-polarized (TE)
    # and mode index num_terms is Ex-polarized (TM).
    amp = jnp.zeros((2 * num_terms, 1), dtype=jnp.complex128)
    return amp.at[0, 0].set(1.0 + 0.0j)


def solve_grating_spectrum(
    wavelengths: np.ndarray,
    w1: float,
    w2: float,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    approximate_num_terms: int | None = None,
    nx: int | None = None,
    polar_angle_rad: float = 0.0,
    smooth_beta: float | None = None,
) -> Dict[str, np.ndarray | int]:
    """Compute TE reflectance R(lambda) and transmittance T(lambda) via FMMAX."""
    n_terms_req = approximate_num_terms or spec.fmmax_num_terms
    grid_nx = nx or spec.fmmax_nx

    lattice, expansion = make_1d_grating_lattice_and_expansion(
        period_x=spec.period_x,
        approximate_num_terms=n_terms_req,
    )
    x_grid, _ = fmmax.unit_cell_coordinates(lattice, (grid_nx, 1))
    x_1d = x_grid[:, 0]
    eps_grating = _build_dimer_permittivity(x_1d, w1, w2, spec, smooth_beta=smooth_beta)

    wl_arr = jnp.asarray(wavelengths, dtype=jnp.float64)
    cache_key = (
        spec.period_x,
        spec.thickness,
        spec.n_si,
        spec.n_sub,
        spec.n_air,
        int(expansion.num_terms),
        float(polar_angle_rad),
    )

    if cache_key not in _SPECTRUM_JIT_CACHE:

        def _single_wl(wl: jax.Array, eps_gr: jax.Array) -> Tuple[jax.Array, jax.Array]:
            in_plane_k = fmmax.plane_wave_in_plane_wavevector(
                wavelength=wl,
                polar_angle=jnp.asarray(polar_angle_rad, dtype=jnp.float64),
                azimuthal_angle=jnp.asarray(0.0, dtype=jnp.float64),
                permittivity=jnp.asarray(spec.n_air**2, dtype=jnp.float64),
            )
            solve_air = fmmax.eigensolve_isotropic_media(
                wavelength=wl,
                in_plane_wavevector=in_plane_k,
                primitive_lattice_vectors=lattice,
                permittivity=jnp.asarray([[spec.n_air**2]], dtype=jnp.float64),
                expansion=expansion,
                formulation=fmmax.Formulation.FFT,
            )
            solve_gr = fmmax.eigensolve_isotropic_media(
                wavelength=wl,
                in_plane_wavevector=in_plane_k,
                primitive_lattice_vectors=lattice,
                permittivity=eps_gr,
                expansion=expansion,
                formulation=fmmax.Formulation.FFT,
            )
            solve_sub = fmmax.eigensolve_isotropic_media(
                wavelength=wl,
                in_plane_wavevector=in_plane_k,
                primitive_lattice_vectors=lattice,
                permittivity=jnp.asarray([[spec.n_sub**2]], dtype=jnp.float64),
                expansion=expansion,
                formulation=fmmax.Formulation.FFT,
            )

            s_mat = fmmax.stack_s_matrix(
                layer_solve_results=[solve_air, solve_gr, solve_sub],
                layer_thicknesses=[
                    jnp.asarray(0.0, dtype=jnp.float64),
                    jnp.asarray(spec.thickness, dtype=jnp.float64),
                    jnp.asarray(0.0, dtype=jnp.float64),
                ],
                force_x64_solve=True,
            )

            inc_amp = _te_incident_amplitude(expansion.num_terms)
            refl_amp = s_mat.s21 @ inc_amp
            tran_amp = s_mat.s11 @ inc_amp

            inc_fwd, _ = fmmax.directional_poynting_flux(
                inc_amp, jnp.zeros_like(inc_amp), solve_air
            )
            _, refl_bwd = fmmax.directional_poynting_flux(
                jnp.zeros_like(refl_amp), refl_amp, solve_air
            )
            tran_fwd, _ = fmmax.directional_poynting_flux(
                tran_amp, jnp.zeros_like(tran_amp), solve_sub
            )

            p_inc = jnp.sum(inc_fwd)
            r_tot = jnp.sum(-refl_bwd) / p_inc
            t_tot = jnp.sum(tran_fwd) / p_inc
            return r_tot, t_tot

        _SPECTRUM_JIT_CACHE[cache_key] = jax.jit(jax.vmap(_single_wl, in_axes=(0, None)))

    R_arr, T_arr = _SPECTRUM_JIT_CACHE[cache_key](wl_arr, eps_grating)
    R_np = np.asarray(R_arr, dtype=np.float64)
    T_np = np.asarray(T_arr, dtype=np.float64)

    return {
        "wavelengths": np.asarray(wavelengths, dtype=np.float64),
        "R": R_np,
        "T": T_np,
        "num_terms": int(expansion.num_terms),
        "nx": int(grid_nx),
    }


def verify_autodiff_gradient(
    wavelength: float,
    w1: float,
    w2: float,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    smooth_beta: float = 150.0,
    fd_eps: float = 1e-5,
) -> Dict[str, object]:
    """Verify JAX reverse-mode gradient of T(w1, w2) against central finite differences."""
    lattice, expansion = make_1d_grating_lattice_and_expansion(
        period_x=spec.period_x,
        approximate_num_terms=spec.fmmax_num_terms,
    )
    x_grid, _ = fmmax.unit_cell_coordinates(lattice, (spec.fmmax_nx, 1))
    x_1d = x_grid[:, 0]

    wl = jnp.asarray(wavelength, dtype=jnp.float64)
    in_plane_k = fmmax.plane_wave_in_plane_wavevector(
        wavelength=wl,
        polar_angle=jnp.asarray(0.0, dtype=jnp.float64),
        azimuthal_angle=jnp.asarray(0.0, dtype=jnp.float64),
        permittivity=jnp.asarray(spec.n_air**2, dtype=jnp.float64),
    )
    solve_air = fmmax.eigensolve_isotropic_media(
        wl, in_plane_k, lattice, jnp.asarray([[spec.n_air**2]], dtype=jnp.float64), expansion, fmmax.Formulation.FFT
    )
    solve_sub = fmmax.eigensolve_isotropic_media(
        wl, in_plane_k, lattice, jnp.asarray([[spec.n_sub**2]], dtype=jnp.float64), expansion, fmmax.Formulation.FFT
    )
    inc_amp = _te_incident_amplitude(expansion.num_terms)
    inc_fwd, _ = fmmax.directional_poynting_flux(inc_amp, jnp.zeros_like(inc_amp), solve_air)
    p_inc = jnp.sum(inc_fwd)

    def objective(widths: jax.Array) -> jax.Array:
        eps_gr = _build_dimer_permittivity(
            x_1d, widths[0], widths[1], spec, smooth_beta=smooth_beta
        )
        solve_gr = fmmax.eigensolve_isotropic_media(
            wl, in_plane_k, lattice, eps_gr, expansion, fmmax.Formulation.FFT
        )
        s_mat = fmmax.stack_s_matrix(
            [solve_air, solve_gr, solve_sub],
            [
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(spec.thickness, dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
            ],
            force_x64_solve=True,
        )
        tran_amp = s_mat.s11 @ inc_amp
        tran_fwd, _ = fmmax.directional_poynting_flux(
            tran_amp, jnp.zeros_like(tran_amp), solve_sub
        )
        return jnp.sum(tran_fwd) / p_inc

    jit_obj = jax.jit(objective)
    jit_vg = jax.jit(jax.value_and_grad(objective))

    w_vec = jnp.asarray([w1, w2], dtype=jnp.float64)
    val, ad_grad = jit_vg(w_vec)
    ad_np = np.asarray(ad_grad, dtype=np.float64)

    fd_np = np.zeros(2, dtype=np.float64)
    for i in range(2):
        dw = np.zeros(2, dtype=np.float64)
        dw[i] = fd_eps
        tp = float(jit_obj(jnp.asarray(np.array([w1, w2]) + dw)))
        tm = float(jit_obj(jnp.asarray(np.array([w1, w2]) - dw)))
        fd_np[i] = (tp - tm) / (2.0 * fd_eps)

    rel_err = float(np.linalg.norm(ad_np - fd_np) / np.maximum(np.linalg.norm(fd_np), 1e-12))
    return {
        "T": float(val),
        "ad_grad": ad_np.tolist(),
        "fd_grad": fd_np.tolist(),
        "rel_error": rel_err,
    }
