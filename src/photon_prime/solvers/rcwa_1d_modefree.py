"""Eigendecomposition-free 1D TE RCWA solver (cos/sinc + Redheffer doubling).

Supports four precision modes:
- ``float64``: Full double precision (`complex128`).
- ``float32``: Pure single precision (`complex64`).
- ``mixed``: `complex64` LU factorizations + `complex128` iterative refinement (`custom_vjp`).
- ``ozaki``: Batched 6-slice 8-bit Ozaki `float32` GEMMs + `complex64` LU + iterative refinement (`custom_vjp`),
  performing all O(N^3) FLOPs in `float32`/`complex64` while recovering ~11+ digits.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from photon_prime.config import CANONICAL_GRATING, CanonicalGratingSpec
from photon_prime.solvers.rcwa_1d_hermitian import (
    _build_dimer_eps_1d,
    _eps_toeplitz_matrix,
    _sqrt_radiation_branch,
)

jax.config.update("jax_enable_x64", True)

_MF_SPECTRUM_CACHE: dict = {}
_MF_GRAD_CACHE: dict = {}

_OZAKI_SLICES = 6
_OZAKI_BITS = 8
_OZAKI_P_IDX = np.array(
    [p for p in range(_OZAKI_SLICES) for q in range(_OZAKI_SLICES - p)], dtype=np.int32
)
_OZAKI_Q_IDX = np.array(
    [q for p in range(_OZAKI_SLICES) for q in range(_OZAKI_SLICES - p)], dtype=np.int32
)


def _ozaki_slice_real(mat: jax.Array, e_base: jax.Array) -> jax.Array:
    """Decompose real float64 matrix into 6 bit-sliced float32 layers using jax.lax.scan."""

    def _step(rem: jax.Array, k: jax.Array) -> Tuple[jax.Array, jax.Array]:
        step = jnp.exp2(e_base - (k + 1) * _OZAKI_BITS)
        q = jnp.round(rem / step) * step
        return rem - q, q.astype(jnp.float32)

    _, slices = jax.lax.scan(_step, mat, jnp.arange(_OZAKI_SLICES, dtype=jnp.float64))
    return slices  # shape (_OZAKI_SLICES, N, M)


def _rmatmul_ozaki(x: jax.Array, y: jax.Array) -> jax.Array:
    """Multiply two real float64 matrices using a single batched 21-pair float32 matmul."""
    row_max = jnp.maximum(jnp.max(jnp.abs(x), axis=1, keepdims=True), 1e-30)
    col_max = jnp.maximum(jnp.max(jnp.abs(y), axis=0, keepdims=True), 1e-30)
    ex = jnp.ceil(jnp.log2(row_max))
    ey = jnp.ceil(jnp.log2(col_max))

    xs = _ozaki_slice_real(x, ex)
    ys = _ozaki_slice_real(y, ey)
    prods = jnp.matmul(xs[_OZAKI_P_IDX], ys[_OZAKI_Q_IDX]).astype(jnp.float64)
    return jnp.sum(prods, axis=0)


@jax.custom_vjp
def _cmatmul_ozaki(A: jax.Array, B: jax.Array) -> jax.Array:
    """Multiply two complex128 matrices via batched Ozaki float32 GEMMs (~14 digits)."""
    ar, ai = jnp.real(A), jnp.imag(A)
    br, bi = jnp.real(B), jnp.imag(B)
    re = _rmatmul_ozaki(ar, br) - _rmatmul_ozaki(ai, bi)
    im = _rmatmul_ozaki(ar, bi) + _rmatmul_ozaki(ai, br)
    return re + 1.0j * im


def _cmatmul_ozaki_fwd(
    A: jax.Array, B: jax.Array
) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
    return _cmatmul_ozaki(A, B), (A, B)


def _cmatmul_ozaki_bwd(
    res: Tuple[jax.Array, jax.Array], gC: jax.Array
) -> Tuple[jax.Array, jax.Array]:
    A, B = res
    return _cmatmul_ozaki(gC, B.T), _cmatmul_ozaki(A.T, gC)


_cmatmul_ozaki.defvjp(_cmatmul_ozaki_fwd, _cmatmul_ozaki_bwd)


@jax.custom_vjp
def _mixed_solve(M: jax.Array, B: jax.Array) -> jax.Array:
    """Solve M @ X = B using complex64 LU + complex128 iterative refinement."""
    lu_piv = jax.scipy.linalg.lu_factor(M.astype(jnp.complex64))
    X = jax.scipy.linalg.lu_solve(lu_piv, B.astype(jnp.complex64)).astype(jnp.complex128)
    for _ in range(3):
        R = B - (M @ X)
        X = X + jax.scipy.linalg.lu_solve(lu_piv, R.astype(jnp.complex64)).astype(jnp.complex128)
    return X


def _mixed_solve_fwd(
    M: jax.Array, B: jax.Array
) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
    X = _mixed_solve(M, B)
    return X, (M, X)


def _mixed_solve_bwd(
    res: Tuple[jax.Array, jax.Array], gX: jax.Array
) -> Tuple[jax.Array, jax.Array]:
    M, X = res
    gB = _mixed_solve(M.T, gX)
    gM = -(gB @ X.T)
    return gM, gB


_mixed_solve.defvjp(_mixed_solve_fwd, _mixed_solve_bwd)


@jax.custom_vjp
def _ozaki_solve(M: jax.Array, B: jax.Array) -> jax.Array:
    """Solve M @ X = B using complex64 LU + Ozaki float32-GEMM iterative refinement."""
    lu_piv = jax.scipy.linalg.lu_factor(M.astype(jnp.complex64))
    X = jax.scipy.linalg.lu_solve(lu_piv, B.astype(jnp.complex64)).astype(jnp.complex128)
    for _ in range(3):
        R = B - _cmatmul_ozaki(M, X)
        X = X + jax.scipy.linalg.lu_solve(lu_piv, R.astype(jnp.complex64)).astype(jnp.complex128)
    return X


def _ozaki_solve_fwd(
    M: jax.Array, B: jax.Array
) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
    X = _ozaki_solve(M, B)
    return X, (M, X)


def _ozaki_solve_bwd(
    res: Tuple[jax.Array, jax.Array], gX: jax.Array
) -> Tuple[jax.Array, jax.Array]:
    M, X = res
    gB = _ozaki_solve(M.T, gX)
    gM = -_cmatmul_ozaki(gB, X.T)
    return gM, gB


_ozaki_solve.defvjp(_ozaki_solve_fwd, _ozaki_solve_bwd)


def _get_ops(precision: str):
    if precision == "ozaki":
        return _cmatmul_ozaki, _ozaki_solve
    if precision == "mixed":
        return (lambda a, b: a @ b), _mixed_solve
    return (lambda a, b: a @ b), jnp.linalg.solve


def _choose_num_doublings(
    wl_min: float,
    period_x: float,
    thickness: float,
    max_order: int,
    n_si: float,
) -> int:
    """Choose static doubling count K so ||X||_inf = (k0 * dz)^2 ||A||_inf <= 0.20."""
    k0_max = 2.0 * math.pi / wl_min
    kx_norm_max = max_order * (wl_min / period_x)
    a_norm_bound = n_si**2 + kx_norm_max**2
    scale_req = k0_max * thickness * math.sqrt(a_norm_bound) / math.sqrt(0.20)
    return max(4, int(math.ceil(math.log2(max(1.0, scale_req)))))


def _cos_sinc_horner(
    X: jax.Array,
    precision: str,
    poly_degree: int = 8,
) -> Tuple[jax.Array, jax.Array]:
    """Evaluate C = cos(sqrt(X)) and S = sinc(sqrt(X)) via jax.lax.scan Horner iteration."""
    n = X.shape[0]
    dtype = X.dtype
    eye_n = jnp.eye(n, dtype=dtype)
    mm, _ = _get_ops(precision)

    c_coeffs = jnp.asarray(
        [((-1) ** k) / math.factorial(2 * k) for k in range(poly_degree - 1, -1, -1)],
        dtype=dtype,
    )
    s_coeffs = jnp.asarray(
        [((-1) ** k) / math.factorial(2 * k + 1) for k in range(poly_degree - 1, -1, -1)],
        dtype=dtype,
    )
    c_top = jnp.asarray(((-1) ** poly_degree) / math.factorial(2 * poly_degree), dtype=dtype)
    s_top = jnp.asarray(((-1) ** poly_degree) / math.factorial(2 * poly_degree + 1), dtype=dtype)

    def _horner_step(
        carry: Tuple[jax.Array, jax.Array], coeffs: Tuple[jax.Array, jax.Array]
    ) -> Tuple[Tuple[jax.Array, jax.Array], None]:
        C_cur, S_cur = carry
        ck, sk = coeffs
        C_next = mm(C_cur, X) + ck * eye_n
        S_next = mm(S_cur, X) + sk * eye_n
        return (C_next, S_next), None

    (C, S), _ = jax.lax.scan(
        _horner_step, (c_top * eye_n, s_top * eye_n), (c_coeffs, s_coeffs)
    )
    return C, S


def _redheffer_star(
    Sa: Tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    Sb: Tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    precision: str,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Redheffer star product Sa * Sb for S-matrices mapping [a_in; b_out] -> [a_out; b_in]."""
    A11, A12, A21, A22 = Sa
    B11, B12, B21, B22 = Sb
    n = A11.shape[0]
    eye_n = jnp.eye(n, dtype=A11.dtype)
    mm, solve_fn = _get_ops(precision)

    M1 = eye_n - mm(A12, B21)
    M2 = eye_n - mm(B21, A12)

    A12_B22 = mm(A12, B22)
    X12 = solve_fn(M1, jnp.concatenate([A11, A12_B22], axis=1))
    X1, X2 = X12[:, :n], X12[:, n:]

    B21_A11 = mm(B21, A11)
    Y12 = solve_fn(M2, jnp.concatenate([B21_A11, B22], axis=1))
    Y1, Y2 = Y12[:, :n], Y12[:, n:]

    S11 = mm(B11, X1)
    S12 = B12 + mm(B11, X2)
    S21 = A21 + mm(A22, Y1)
    S22 = mm(A22, Y2)
    return S11, S12, S21, S22


def _diagonal_interface_s(
    y_left: jax.Array, y_right: jax.Array
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact diagonal S-matrix at uniform-admittance interface y_left -> y_right."""
    denom = y_left + y_right
    r_lr = (y_left - y_right) / denom
    t_lr = (2.0 * y_left) / denom
    t_rl = (2.0 * y_right) / denom
    return jnp.diag(t_lr), jnp.diag(-r_lr), jnp.diag(r_lr), jnp.diag(t_rl)


def _solve_single_wl_modefree(
    wl: jax.Array,
    eps_mat: jax.Array,
    spec: CanonicalGratingSpec,
    max_order: int,
    n_doublings: int,
    polar_angle_rad: float,
    precision: str,
) -> Tuple[jax.Array, jax.Array]:
    """Solve 1D TE grating R and T via eigendecomposition-free cos/sinc + Redheffer scan."""
    real_dtype = jnp.float32 if precision == "float32" else jnp.float64
    complex_dtype = jnp.complex64 if precision == "float32" else jnp.complex128
    mm, solve_fn = _get_ops(precision)

    n_harm = 2 * max_order + 1
    orders = jnp.arange(-max_order, max_order + 1, dtype=real_dtype)
    k0 = jnp.asarray(2.0 * np.pi, dtype=real_dtype) / wl.astype(real_dtype)
    kx0 = k0 * jnp.asarray(spec.n_air * np.sin(polar_angle_rad), dtype=real_dtype)
    kx = kx0 + orders * jnp.asarray(2.0 * np.pi / spec.period_x, dtype=real_dtype)
    kx_norm = kx / k0

    A = eps_mat.astype(complex_dtype) - jnp.diag((kx_norm**2).astype(complex_dtype))

    dz = jnp.asarray(spec.thickness / (2**n_doublings), dtype=real_dtype)
    k0_dz = k0 * dz
    X = ((k0_dz**2).astype(complex_dtype)) * A

    C, S = _cos_sinc_horner(X, precision=precision, poly_degree=8)
    ik0_dz = jnp.asarray(1.0j, dtype=complex_dtype) * k0_dz.astype(complex_dtype)
    B = ik0_dz * S
    D = ik0_dz * mm(A, S)

    y0 = jnp.sqrt(1.0 + kx_norm**2).astype(complex_dtype)
    inv_y0 = 1.0 / y0

    M11 = C + B * y0[jnp.newaxis, :]
    M12 = C - B * y0[jnp.newaxis, :]
    M21 = inv_y0[:, jnp.newaxis] * (D + C * y0[jnp.newaxis, :])
    M22 = inv_y0[:, jnp.newaxis] * (D - C * y0[jnp.newaxis, :])

    W11 = 0.5 * (M11 + M21)
    W12 = 0.5 * (M12 + M22)
    W21 = 0.5 * (M11 - M21)
    W22 = 0.5 * (M12 - M22)

    eye_n = jnp.eye(n_harm, dtype=complex_dtype)
    sol_w = solve_fn(W22, jnp.concatenate([-W21, eye_n], axis=1))
    S21 = sol_w[:, :n_harm]
    S22 = sol_w[:, n_harm:]
    S11 = W11 + mm(W12, S21)
    S12 = mm(W12, S22)
    S_init = (S11, S12, S21, S22)

    S_slab, _ = jax.lax.scan(
        lambda s, _: (_redheffer_star(s, s, precision=precision), None),
        S_init,
        jnp.arange(n_doublings),
    )

    q_air = _sqrt_radiation_branch(
        jnp.asarray(spec.n_air**2, dtype=real_dtype) - kx_norm**2, complex_dtype
    )
    q_sub = _sqrt_radiation_branch(
        jnp.asarray(spec.n_sub**2, dtype=real_dtype) - kx_norm**2, complex_dtype
    )

    S_air_y0 = _diagonal_interface_s(q_air, y0)
    S_y0_sub = _diagonal_interface_s(y0, q_sub)

    S_tot = _redheffer_star(S_air_y0, S_slab, precision=precision)
    S_tot = _redheffer_star(S_tot, S_y0_sub, precision=precision)

    b1 = S_tot[2][:, max_order]
    a2 = S_tot[0][:, max_order]

    re_q0 = jnp.real(q_air[max_order])
    R = jnp.sum(jnp.real(q_air) * (jnp.abs(b1) ** 2)) / re_q0
    T = jnp.sum(jnp.real(q_sub) * (jnp.abs(a2) ** 2)) / re_q0
    return R, T


def solve_spectrum_modefree(
    wavelengths: np.ndarray,
    w1: float,
    w2: float,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    max_order: int = 24,
    nx: int | None = None,
    polar_angle_rad: float = 0.0,
    precision: str = "float64",
    smooth_beta: float | None = None,
) -> Dict[str, np.ndarray | int | str]:
    """Compute TE spectrum using eigendecomposition-free cos/sinc + Redheffer doubling."""
    if precision not in ("float64", "float32", "mixed", "ozaki"):
        raise ValueError(f"Unsupported precision={precision!r}")

    real_dtype = jnp.float32 if precision == "float32" else jnp.float64
    complex_dtype = jnp.complex64 if precision == "float32" else jnp.complex128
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

    n_doublings = _choose_num_doublings(
        wl_min=float(np.min(wavelengths)),
        period_x=spec.period_x,
        thickness=spec.thickness,
        max_order=max_order,
        n_si=spec.n_si,
    )

    key = (
        spec.period_x,
        spec.thickness,
        spec.n_si,
        spec.n_sub,
        spec.n_air,
        int(max_order),
        int(n_doublings),
        float(polar_angle_rad),
        precision,
    )
    if key not in _MF_SPECTRUM_CACHE:
        _MF_SPECTRUM_CACHE[key] = jax.jit(
            jax.vmap(
                lambda wl, em: _solve_single_wl_modefree(
                    wl, em, spec, max_order, n_doublings, polar_angle_rad, precision
                ),
                in_axes=(0, None),
            )
        )

    wl_arr = jnp.asarray(wavelengths, dtype=real_dtype)
    R_arr, T_arr = _MF_SPECTRUM_CACHE[key](wl_arr, eps_mat)
    return {
        "wavelengths": np.asarray(wavelengths, dtype=np.float64),
        "R": np.asarray(R_arr, dtype=np.float64),
        "T": np.asarray(T_arr, dtype=np.float64),
        "num_terms": 2 * max_order + 1,
        "n_doublings": n_doublings,
        "precision": precision,
    }


def transmittance_modefree(
    wavelength: float,
    w1: float,
    w2: float,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    max_order: int = 24,
    smooth_beta: float | None = 150.0,
    precision: str = "float64",
) -> Tuple[float, np.ndarray]:
    """Return differentiable transmittance T and gradient dT/d(w1, w2) for mode-free RCWA."""
    if precision not in ("float64", "float32", "mixed", "ozaki"):
        raise ValueError(f"Unsupported precision={precision!r}")

    real_dtype = jnp.float32 if precision == "float32" else jnp.float64
    complex_dtype = jnp.complex64 if precision == "float32" else jnp.complex128
    grid_nx = spec.fmmax_nx
    x_1d = (jnp.arange(grid_nx, dtype=real_dtype) + 0.5) * (spec.period_x / grid_nx)

    n_doublings = _choose_num_doublings(
        wl_min=float(wavelength),
        period_x=spec.period_x,
        thickness=spec.thickness,
        max_order=max_order,
        n_si=spec.n_si,
    )

    beta_key = None if smooth_beta is None else float(smooth_beta)
    key = (
        spec.period_x,
        spec.thickness,
        spec.n_si,
        spec.n_sub,
        spec.n_air,
        int(max_order),
        int(n_doublings),
        beta_key,
        precision,
    )
    if key not in _MF_GRAD_CACHE:

        def _obj(wl: jax.Array, widths: jax.Array) -> jax.Array:
            eps_1d = _build_dimer_eps_1d(
                x_1d, widths[0], widths[1], spec, smooth_beta=smooth_beta, real_dtype=real_dtype
            )
            eps_mat = _eps_toeplitz_matrix(eps_1d, max_order, complex_dtype)
            _, T = _solve_single_wl_modefree(
                wl, eps_mat, spec, max_order, n_doublings, 0.0, precision
            )
            return T

        _MF_GRAD_CACHE[key] = jax.jit(jax.value_and_grad(_obj, argnums=1))

    val, grad = _MF_GRAD_CACHE[key](
        jnp.asarray(wavelength, dtype=real_dtype),
        jnp.asarray([w1, w2], dtype=real_dtype),
    )
    return float(val), np.asarray(grad, dtype=np.float64)
