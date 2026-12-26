"""Fast 1D TE Hermitian (eigh) RCWA solver supporting float64 and float32."""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from photon_prime.config import CANONICAL_GRATING, CanonicalGratingSpec

jax.config.update("jax_enable_x64", True)

_EIGH_SPECTRUM_CACHE: dict = {}
_EIGH_GRAD_CACHE: dict = {}


def _build_dimer_eps_1d(
    x: jax.Array,
    w1: float | jax.Array,
    w2: float | jax.Array,
    spec: CanonicalGratingSpec,
    smooth_beta: float | None,
    real_dtype: jnp.dtype,
) -> jax.Array:
    """Build 1D permittivity profile eps(x) using exact pixel overlap or smooth sigmoid."""
    eps_air = jnp.asarray(spec.n_air**2, dtype=real_dtype)
    eps_si = jnp.asarray(spec.n_si**2, dtype=real_dtype)
    c1 = jnp.asarray(spec.x1_frac * spec.period_x, dtype=real_dtype)
    c2 = jnp.asarray(spec.x2_frac * spec.period_x, dtype=real_dtype)

    if smooth_beta is None:
        dx = jnp.asarray(spec.period_x / float(x.shape[0]), dtype=real_dtype)
        cell_lo = x - 0.5 * dx
        cell_hi = x + 0.5 * dx
        ov1 = jnp.clip(
            (jnp.minimum(cell_hi, c1 + 0.5 * w1) - jnp.maximum(cell_lo, c1 - 0.5 * w1)) / dx,
            0.0,
            1.0,
        )
        ov2 = jnp.clip(
            (jnp.minimum(cell_hi, c2 + 0.5 * w2) - jnp.maximum(cell_lo, c2 - 0.5 * w2)) / dx,
            0.0,
            1.0,
        )
        fill = jnp.clip(ov1 + ov2, 0.0, 1.0)
    else:
        beta = jnp.asarray(smooth_beta, dtype=real_dtype)
        m1 = jax.nn.sigmoid(beta * (0.5 * w1 - jnp.abs(x - c1)))
        m2 = jax.nn.sigmoid(beta * (0.5 * w2 - jnp.abs(x - c2)))
        fill = jnp.clip(m1 + m2, 0.0, 1.0)

    return eps_air + (eps_si - eps_air) * fill


def _eps_toeplitz_matrix(
    eps_1d: jax.Array,
    max_order: int,
    complex_dtype: jnp.dtype,
) -> jax.Array:
    """Construct Hermitian Toeplitz permittivity convolution matrix E[m, n] = eps_hat[m - n]."""
    nx = eps_1d.shape[0]
    eps_hat = (jnp.fft.fft(eps_1d) / nx).astype(complex_dtype)
    orders = jnp.arange(-max_order, max_order + 1)
    idx = (orders[:, jnp.newaxis] - orders[jnp.newaxis, :]) % nx
    return eps_hat[idx]


def _sqrt_radiation_branch(z: jax.Array, complex_dtype: jnp.dtype) -> jax.Array:
    """Compute square root with Im(q) >= 0 and Re(q) >= 0 for forward decaying/propagating branch."""
    q = jnp.sqrt(z.astype(complex_dtype) + jnp.asarray(0.0j, dtype=complex_dtype))
    q = jnp.where(jnp.imag(q) < 0.0, -q, q)
    q = jnp.where((jnp.imag(q) == 0.0) & (jnp.real(q) < 0.0), -q, q)
    return q


def _solve_single_wl_eigh(
    wl: jax.Array,
    eps_mat: jax.Array,
    spec: CanonicalGratingSpec,
    max_order: int,
    polar_angle_rad: float,
    real_dtype: jnp.dtype,
    complex_dtype: jnp.dtype,
) -> Tuple[jax.Array, jax.Array]:
    """Solve 1D TE grating R and T via Hermitian eigendecomposition."""
    n_harm = 2 * max_order + 1
    orders = jnp.arange(-max_order, max_order + 1, dtype=real_dtype)
    k0 = jnp.asarray(2.0 * np.pi, dtype=real_dtype) / wl.astype(real_dtype)
    kx0 = k0 * jnp.asarray(spec.n_air * np.sin(polar_angle_rad), dtype=real_dtype)
    kx = kx0 + orders * jnp.asarray(2.0 * np.pi / spec.period_x, dtype=real_dtype)
    kx_norm = kx / k0

    # Master Hermitian TE operator: A = E - diag((kx / k0)^2)
    A = eps_mat - jnp.diag((kx_norm**2).astype(complex_dtype))
    evals, W = jnp.linalg.eigh(A)
    q_slab = _sqrt_radiation_branch(evals, complex_dtype)

    q_air = _sqrt_radiation_branch(
        jnp.asarray(spec.n_air**2, dtype=real_dtype) - kx_norm**2, complex_dtype
    )
    q_sub = _sqrt_radiation_branch(
        jnp.asarray(spec.n_sub**2, dtype=real_dtype) - kx_norm**2, complex_dtype
    )

    k0_h = (k0 * jnp.asarray(spec.thickness, dtype=real_dtype)).astype(complex_dtype)
    phi = jnp.exp(1.0j * q_slab * k0_h)  # |phi| <= 1

    # Interface reflection at z = h (Slab -> Substrate)
    wq = W * q_slab[jnp.newaxis, :]
    y2_w = q_sub[:, jnp.newaxis] * W
    R2 = jnp.linalg.solve(y2_w + wq, wq - y2_w)

    # Boundary match at z = 0 (Air -> Slab)
    phi_R2_phi = phi[:, jnp.newaxis] * R2 * phi[jnp.newaxis, :]
    eye_n = jnp.eye(n_harm, dtype=complex_dtype)
    U0 = W @ (eye_n + phi_R2_phi)
    V0 = wq @ (eye_n - phi_R2_phi)

    a1 = jnp.zeros((n_harm,), dtype=complex_dtype).at[max_order].set(1.0 + 0.0j)
    rhs = 2.0 * q_air * a1
    c_plus = jnp.linalg.solve(q_air[:, jnp.newaxis] * U0 + V0, rhs)

    b1 = U0 @ c_plus - a1
    a2 = W @ ((eye_n + R2) @ (phi * c_plus))

    re_q0 = jnp.real(q_air[max_order])
    R = jnp.sum(jnp.real(q_air) * (jnp.abs(b1) ** 2)) / re_q0
    T = jnp.sum(jnp.real(q_sub) * (jnp.abs(a2) ** 2)) / re_q0
    return R, T


def solve_spectrum_eigh(
    wavelengths: np.ndarray,
    w1: float,
    w2: float,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    max_order: int = 24,
    nx: int | None = None,
    polar_angle_rad: float = 0.0,
    dtype: str = "float64",
    smooth_beta: float | None = None,
) -> Dict[str, np.ndarray | int]:
    """Compute TE spectrum using 1D Hermitian eigh solver in float64 or float32."""
    real_dtype = jnp.float64 if dtype == "float64" else jnp.float32
    complex_dtype = jnp.complex128 if dtype == "float64" else jnp.complex64
    grid_nx = nx or spec.fmmax_nx

    x_1d = (jnp.arange(grid_nx, dtype=real_dtype) + 0.5) * (spec.period_x / grid_nx)
    eps_1d = _build_dimer_eps_1d(
        x_1d,
        jnp.asarray(w1, dtype=real_dtype),
        jnp.asarray(w2, dtype=real_dtype),
        spec,
        smooth_beta=smooth_beta,
        real_dtype=real_dtype,
    )
    eps_mat = _eps_toeplitz_matrix(eps_1d, max_order, complex_dtype)

    key = (
        spec.period_x,
        spec.thickness,
        spec.n_si,
        spec.n_sub,
        spec.n_air,
        int(max_order),
        float(polar_angle_rad),
        dtype,
    )
    if key not in _EIGH_SPECTRUM_CACHE:
        _EIGH_SPECTRUM_CACHE[key] = jax.jit(
            jax.vmap(
                lambda wl, em: _solve_single_wl_eigh(
                    wl, em, spec, max_order, polar_angle_rad, real_dtype, complex_dtype
                ),
                in_axes=(0, None),
            )
        )

    wl_arr = jnp.asarray(wavelengths, dtype=real_dtype)
    R_arr, T_arr = _EIGH_SPECTRUM_CACHE[key](wl_arr, eps_mat)
    return {
        "wavelengths": np.asarray(wavelengths, dtype=np.float64),
        "R": np.asarray(R_arr, dtype=np.float64),
        "T": np.asarray(T_arr, dtype=np.float64),
        "num_terms": 2 * max_order + 1,
        "dtype": dtype,
    }


def transmittance_eigh(
    wavelength: float,
    w1: float,
    w2: float,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    max_order: int = 24,
    smooth_beta: float | None = 150.0,
    dtype: str = "float64",
) -> Tuple[float, np.ndarray]:
    """Return differentiable transmittance T and gradient dT/d(w1, w2) for 1D eigh."""
    real_dtype = jnp.float64 if dtype == "float64" else jnp.float32
    complex_dtype = jnp.complex128 if dtype == "float64" else jnp.complex64
    grid_nx = spec.fmmax_nx
    x_1d = (jnp.arange(grid_nx, dtype=real_dtype) + 0.5) * (spec.period_x / grid_nx)

    beta_key = None if smooth_beta is None else float(smooth_beta)
    key = (
        spec.period_x,
        spec.thickness,
        spec.n_si,
        spec.n_sub,
        spec.n_air,
        int(max_order),
        beta_key,
        dtype,
    )
    if key not in _EIGH_GRAD_CACHE:

        def _obj(wl: jax.Array, widths: jax.Array) -> jax.Array:
            eps_1d = _build_dimer_eps_1d(
                x_1d, widths[0], widths[1], spec, smooth_beta=smooth_beta, real_dtype=real_dtype
            )
            eps_mat = _eps_toeplitz_matrix(eps_1d, max_order, complex_dtype)
            _, T = _solve_single_wl_eigh(
                wl, eps_mat, spec, max_order, 0.0, real_dtype, complex_dtype
            )
            return T

        _EIGH_GRAD_CACHE[key] = jax.jit(jax.value_and_grad(_obj, argnums=1))

    val, grad = _EIGH_GRAD_CACHE[key](
        jnp.asarray(wavelength, dtype=real_dtype),
        jnp.asarray([w1, w2], dtype=real_dtype),
    )
    return float(val), np.asarray(grad, dtype=np.float64)
