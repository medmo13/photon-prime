"""Batched PyTorch CPU/GPU Mode-Free RCWA solver with Ozaki Tensor-Core support.

Ports the 1D TE Mode-Free RCWA formulation (eigendecomposition-free cos/sinc Horner
expansion + Redheffer star-product doubling) to batched ``(B, N, N)`` PyTorch tensors,
supporting native ``cpu_f64``, ``gpu_f64``, ``gpu_f32``, ``gpu_ozaki_int8``, and
``gpu_ozaki_fp16`` modes, alongside synthetic 2D-scale RCWA and eigensolver baselines.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import numpy as np
import torch

from photon_prime.config import CANONICAL_GRATING, CanonicalGratingSpec
from photon_prime.gpu.triton_ozaki import mixed_precision_csolve, ozaki_cmatmul

PrecisionMode = Literal[
    "cpu_f64",
    "gpu_f64",
    "gpu_f32",
    "gpu_ozaki_int8",
    "gpu_ozaki_fp16",
]


def _get_backend_config(
    mode: PrecisionMode,
    num_slices: int = 8,
    num_refine: int = 3,
) -> tuple[
    torch.device,
    torch.dtype,
    torch.dtype,
    Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
]:
    """Return ``(device, real_dtype, complex_dtype, mm_fn, solve_fn)`` for ``mode``."""
    if mode == "cpu_f64":
        return (
            torch.device("cpu"),
            torch.float64,
            torch.complex128,
            torch.matmul,
            torch.linalg.solve,
        )
    if mode == "gpu_f64":
        return (
            torch.device("cuda"),
            torch.float64,
            torch.complex128,
            torch.matmul,
            torch.linalg.solve,
        )
    if mode == "gpu_f32":
        return (
            torch.device("cuda"),
            torch.float32,
            torch.complex64,
            torch.matmul,
            torch.linalg.solve,
        )
    if mode == "gpu_ozaki_int8":
        return (
            torch.device("cuda"),
            torch.float64,
            torch.complex128,
            lambda a, b: ozaki_cmatmul(a, b, num_slices=num_slices, slice_dtype="int8"),
            lambda a, b: mixed_precision_csolve(
                a, b, num_refine=num_refine, num_slices=num_slices, slice_dtype="int8"
            ),
        )
    if mode == "gpu_ozaki_fp16":
        return (
            torch.device("cuda"),
            torch.float64,
            torch.complex128,
            lambda a, b: ozaki_cmatmul(a, b, num_slices=num_slices, slice_dtype="fp16"),
            lambda a, b: mixed_precision_csolve(
                a, b, num_refine=num_refine, num_slices=num_slices, slice_dtype="fp16"
            ),
        )
    raise ValueError(f"Unsupported mode={mode!r}")


def _build_dimer_eps_1d_torch(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    spec: CanonicalGratingSpec,
    smooth_beta: float | None,
) -> torch.Tensor:
    """Build 1D permittivity profile ``eps(x)`` via exact pixel overlap or sigmoid."""
    eps_air = spec.n_air**2
    eps_si = spec.n_si**2
    c1 = spec.x1_frac * spec.period_x
    c2 = spec.x2_frac * spec.period_x

    if smooth_beta is None:
        dx = spec.period_x / float(x.shape[0])
        cell_lo = x - 0.5 * dx
        cell_hi = x + 0.5 * dx
        ov1 = ((torch.minimum(cell_hi, c1 + 0.5 * w1) - torch.maximum(cell_lo, c1 - 0.5 * w1)) / dx).clamp(0.0, 1.0)
        ov2 = ((torch.minimum(cell_hi, c2 + 0.5 * w2) - torch.maximum(cell_lo, c2 - 0.5 * w2)) / dx).clamp(0.0, 1.0)
        fill = (ov1 + ov2).clamp(0.0, 1.0)
    else:
        beta = float(smooth_beta)
        m1 = torch.sigmoid(beta * (0.5 * w1 - (x - c1).abs()))
        m2 = torch.sigmoid(beta * (0.5 * w2 - (x - c2).abs()))
        fill = (m1 + m2).clamp(0.0, 1.0)

    return eps_air + (eps_si - eps_air) * fill


def _eps_toeplitz_torch(
    eps_1d: torch.Tensor,
    max_order: int,
    complex_dtype: torch.dtype,
) -> torch.Tensor:
    """Construct Hermitian Toeplitz permittivity matrix ``E[m, n] = eps_hat[m - n]``."""
    nx = eps_1d.shape[0]
    eps_hat = (torch.fft.fft(eps_1d) / nx).to(complex_dtype)
    orders = torch.arange(-max_order, max_order + 1, device=eps_1d.device)
    idx = (orders[:, None] - orders[None, :]) % nx
    return eps_hat[idx]


def _sqrt_radiation_branch_torch(z: torch.Tensor, complex_dtype: torch.dtype) -> torch.Tensor:
    """Forward radiation branch ``sqrt(z)`` with ``Im(q) >= 0`` and ``Re(q) >= 0``."""
    q = torch.sqrt(z.to(complex_dtype) + torch.zeros((), dtype=complex_dtype, device=z.device))
    q = torch.where(q.imag < 0.0, -q, q)
    q = torch.where((q.imag == 0.0) & (q.real < 0.0), -q, q)
    return q


def _cos_sinc_horner_batched(
    X: torch.Tensor,
    mm_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    poly_degree: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``C = cos(sqrt(X))`` and ``S = sinc(sqrt(X))`` in batched Horner form."""
    bsz, n, _ = X.shape
    eye_n = torch.eye(n, dtype=X.dtype, device=X.device).unsqueeze(0).expand(bsz, n, n)
    c_top = ((-1) ** poly_degree) / math.factorial(2 * poly_degree)
    s_top = ((-1) ** poly_degree) / math.factorial(2 * poly_degree + 1)

    if bsz * n * n > 1_200_000:
        C_cur = c_top * eye_n
        for k in range(poly_degree - 1, -1, -1):
            ck = ((-1) ** k) / math.factorial(2 * k)
            C_cur = mm_fn(C_cur, X) + ck * eye_n
        S_cur = s_top * eye_n
        for k in range(poly_degree - 1, -1, -1):
            sk = ((-1) ** k) / math.factorial(2 * k + 1)
            S_cur = mm_fn(S_cur, X) + sk * eye_n
        del eye_n
        return C_cur, S_cur

    eye_2b = torch.cat([eye_n, eye_n], dim=0)
    X_2b = torch.cat([X, X], dim=0)
    cs_cur = torch.cat([c_top * eye_n, s_top * eye_n], dim=0)
    del eye_n

    for k in range(poly_degree - 1, -1, -1):
        ck = ((-1) ** k) / math.factorial(2 * k)
        sk = ((-1) ** k) / math.factorial(2 * k + 1)
        scale_2b = torch.cat(
            [
                torch.full((bsz, 1, 1), ck, dtype=X.dtype, device=X.device),
                torch.full((bsz, 1, 1), sk, dtype=X.dtype, device=X.device),
            ],
            dim=0,
        )
        cs_cur = mm_fn(cs_cur, X_2b) + scale_2b * eye_2b
        del scale_2b

    del eye_2b, X_2b
    C_out = cs_cur[:bsz].clone()
    S_out = cs_cur[bsz:].clone()
    del cs_cur
    return C_out, S_out


def _redheffer_star_batched(
    Sa: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Sb: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    mm_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    solve_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched Redheffer star product ``Sa * Sb`` with memory-bounded packing."""
    A11, A12, A21, A22 = Sa
    B11, B12, B21, B22 = Sb
    bsz, n, _ = A11.shape
    eye_n = torch.eye(n, dtype=A11.dtype, device=A11.device).unsqueeze(0).expand(bsz, n, n)

    if bsz * n * n > 1_200_000:
        M1 = eye_n - mm_fn(A12, B21)
        rhs1 = torch.cat([A11, mm_fn(A12, B22)], dim=-1)
        X12 = solve_fn(M1, rhs1)
        del M1, rhs1
        bx12 = mm_fn(B11, X12)
        del X12
        S11 = bx12[..., :n].clone()
        S12 = B12 + bx12[..., n:]
        del bx12

        M2 = eye_n - mm_fn(B21, A12)
        rhs2 = torch.cat([mm_fn(B21, A11), B22], dim=-1)
        Y12 = solve_fn(M2, rhs2)
        del M2, rhs2, eye_n
        ay12 = mm_fn(A22, Y12)
        del Y12
        S21 = A21 + ay12[..., :n]
        S22 = ay12[..., n:].clone()
        del ay12
        return S11, S12, S21, S22

    # Pack 4 matmuls into 1 batched launch: [A12@B21, B21@A12, A12@B22, B21@A11]
    lhs1 = torch.cat([A12, B21, A12, B21], dim=0)
    rhs1 = torch.cat([B21, A12, B22, A11], dim=0)
    prod1 = mm_fn(lhs1, rhs1)
    del lhs1, rhs1
    a12_b21, b21_a12, a12_b22, b21_a11 = torch.split(prod1, bsz, dim=0)
    del prod1

    M1 = eye_n - a12_b21
    M2 = eye_n - b21_a12
    del eye_n, a12_b21, b21_a12
    M_2b = torch.cat([M1, M2], dim=0)
    rhs_2b = torch.cat(
        [torch.cat([A11, a12_b22], dim=-1), torch.cat([b21_a11, B22], dim=-1)],
        dim=0,
    )
    del M1, M2, a12_b22, b21_a11
    sol_2b = solve_fn(M_2b, rhs_2b)
    del M_2b, rhs_2b
    X12, Y12 = sol_2b[:bsz], sol_2b[bsz:]

    # Pack [B11 @ X12, A22 @ Y12] into 1 batched launch
    ba_2b = torch.cat([B11, A22], dim=0)
    xy_2b = torch.cat([X12, Y12], dim=0)
    del sol_2b, X12, Y12
    fin_2b = mm_fn(ba_2b, xy_2b)
    del ba_2b, xy_2b
    bx12, ay12 = fin_2b[:bsz], fin_2b[bsz:]

    S11 = bx12[..., :n].clone()
    S12 = B12 + bx12[..., n:]
    S21 = A21 + ay12[..., :n]
    S22 = ay12[..., n:].clone()
    del fin_2b, bx12, ay12
    return S11, S12, S21, S22


def _diagonal_interface_s_batched(
    y_left: torch.Tensor, y_right: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact diagonal S-matrix ``(B, N, N)`` for uniform interface ``y_left -> y_right``."""
    denom = y_left + y_right
    r_lr = (y_left - y_right) / denom
    t_lr = (2.0 * y_left) / denom
    t_rl = (2.0 * y_right) / denom
    return (
        torch.diag_embed(t_lr),
        torch.diag_embed(-r_lr),
        torch.diag_embed(r_lr),
        torch.diag_embed(t_rl),
    )


def _solve_modefree_batched_core(
    A: torch.Tensor,
    kx_norm: torch.Tensor,
    k0: torch.Tensor,
    thickness: float,
    n_air: float,
    n_sub: float,
    center_idx: int,
    n_doublings: int,
    mm_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    solve_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    poly_degree: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run batched ``cos/sinc`` Horner + Redheffer doubling from ``A (B, N, N)``."""
    bsz, n_harm, _ = A.shape
    complex_dtype = A.dtype
    real_dtype = kx_norm.dtype
    device = A.device

    dz = thickness / (2**n_doublings)
    k0_dz = k0 * dz
    X = ((k0_dz**2)[:, None, None].to(complex_dtype)) * A

    C, S = _cos_sinc_horner_batched(X, mm_fn=mm_fn, poly_degree=poly_degree)
    del X
    ik0_dz = 1.0j * k0_dz[:, None, None].to(complex_dtype)
    B = ik0_dz * S
    D = ik0_dz * mm_fn(A, S)
    del S

    y0 = torch.sqrt(1.0 + kx_norm**2).to(complex_dtype)
    inv_y0 = 1.0 / y0

    y0_row = y0[:, None, :]
    inv_y0_col = inv_y0[:, :, None]

    M11 = C + B * y0_row
    M12 = C - B * y0_row
    M21 = inv_y0_col * (D + C * y0_row)
    M22 = inv_y0_col * (D - C * y0_row)
    del C, B, D

    W11 = 0.5 * (M11 + M21)
    W12 = 0.5 * (M12 + M22)
    W21 = 0.5 * (M11 - M21)
    W22 = 0.5 * (M12 - M22)
    del M11, M12, M21, M22

    eye_n = torch.eye(n_harm, dtype=complex_dtype, device=device).unsqueeze(0).expand(bsz, n_harm, n_harm)
    sol_w = solve_fn(W22, torch.cat([-W21, eye_n], dim=-1))
    S21 = sol_w[..., :n_harm].clone()
    S22 = sol_w[..., n_harm:].clone()
    w12_s = mm_fn(W12, sol_w)
    S11 = W11 + w12_s[..., :n_harm]
    S12 = w12_s[..., n_harm:].clone()
    del W11, W12, W21, W22, sol_w, w12_s, eye_n

    S_slab = (S11, S12, S21, S22)
    del S11, S12, S21, S22
    for _ in range(n_doublings):
        S_slab = _redheffer_star_batched(S_slab, S_slab, mm_fn=mm_fn, solve_fn=solve_fn)

    q_air = _sqrt_radiation_branch_torch(
        torch.as_tensor(n_air**2, dtype=real_dtype, device=device) - kx_norm**2,
        complex_dtype,
    )
    q_sub = _sqrt_radiation_branch_torch(
        torch.as_tensor(n_sub**2, dtype=real_dtype, device=device) - kx_norm**2,
        complex_dtype,
    )

    S_air_y0 = _diagonal_interface_s_batched(q_air, y0)
    S_y0_sub = _diagonal_interface_s_batched(y0, q_sub)

    S_tot = _redheffer_star_batched(S_air_y0, S_slab, mm_fn=mm_fn, solve_fn=solve_fn)
    del S_air_y0, S_slab
    S_tot = _redheffer_star_batched(S_tot, S_y0_sub, mm_fn=mm_fn, solve_fn=solve_fn)
    del S_y0_sub

    b1 = S_tot[2][:, :, center_idx]
    a2 = S_tot[0][:, :, center_idx]

    re_q0 = q_air[:, center_idx].real
    R = torch.sum(q_air.real * (b1.abs() ** 2), dim=-1) / re_q0
    T = torch.sum(q_sub.real * (a2.abs() ** 2), dim=-1) / re_q0
    return R, T


def _compute_n_doublings(
    wavelengths: np.ndarray,
    spec: CanonicalGratingSpec,
    max_order: int,
) -> int:
    """Choose ``2^K`` slices matching ``rcwa_1d_modefree.py``."""
    wl_min = float(np.min(wavelengths))
    norm_est = math.sqrt(spec.n_si**2 + (max_order * wl_min / spec.period_x) ** 2)
    k0_h_norm = (2.0 * math.pi / wl_min) * spec.thickness * norm_est
    return max(4, math.ceil(math.log2(max(1.0, k0_h_norm / math.sqrt(0.20)))))


def transmittance_torch_dimer(
    wavelengths: np.ndarray | torch.Tensor,
    w1: float | torch.Tensor,
    w2: float | torch.Tensor,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    max_order: int = 24,
    nx: int | None = None,
    polar_angle_rad: float = 0.0,
    mode: PrecisionMode = "gpu_ozaki_int8",
    smooth_beta: float | None = None,
    num_slices: int = 8,
    num_refine: int = 3,
    n_doublings: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable batched ``(R, T)`` for the canonical 1D dimer grating."""
    device, real_dtype, complex_dtype, mm_fn, solve_fn = _get_backend_config(
        mode, num_slices=num_slices, num_refine=num_refine
    )

    if isinstance(wavelengths, torch.Tensor):
        wl_t = wavelengths.to(device=device, dtype=real_dtype)
    else:
        wl_t = torch.as_tensor(wavelengths, dtype=real_dtype, device=device)

    w1_t = w1.to(device=device, dtype=real_dtype) if isinstance(w1, torch.Tensor) else torch.as_tensor(w1, dtype=real_dtype, device=device)  # type: ignore[union-attr]
    w2_t = w2.to(device=device, dtype=real_dtype) if isinstance(w2, torch.Tensor) else torch.as_tensor(w2, dtype=real_dtype, device=device)  # type: ignore[union-attr]

    grid_nx = nx or spec.fmmax_nx
    x_1d = (torch.arange(grid_nx, dtype=real_dtype, device=device) + 0.5) * (spec.period_x / grid_nx)
    eps_1d = _build_dimer_eps_1d_torch(x_1d, w1_t, w2_t, spec, smooth_beta=smooth_beta)
    eps_mat = _eps_toeplitz_torch(eps_1d, max_order, complex_dtype)

    if n_doublings is None:
        wl_np = wl_t.detach().cpu().numpy()
        n_doublings = _compute_n_doublings(wl_np, spec, max_order)

    orders = torch.arange(-max_order, max_order + 1, dtype=real_dtype, device=device)
    two_pi = 2.0 * math.pi
    k0 = two_pi / wl_t
    kx0 = k0 * (spec.n_air * math.sin(polar_angle_rad))
    kx = kx0[:, None] + orders[None, :] * (two_pi / spec.period_x)
    kx_norm = kx / k0[:, None]

    A = eps_mat.unsqueeze(0) - torch.diag_embed((kx_norm**2).to(complex_dtype))
    return _solve_modefree_batched_core(
        A=A,
        kx_norm=kx_norm,
        k0=k0,
        thickness=spec.thickness,
        n_air=spec.n_air,
        n_sub=spec.n_sub,
        center_idx=max_order,
        n_doublings=n_doublings,
        mm_fn=mm_fn,
        solve_fn=solve_fn,
    )


def solve_spectrum_torch_dimer(
    wavelengths: np.ndarray,
    w1: float,
    w2: float,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    max_order: int = 24,
    nx: int | None = None,
    polar_angle_rad: float = 0.0,
    mode: PrecisionMode = "gpu_ozaki_int8",
    smooth_beta: float | None = None,
    num_slices: int = 8,
    num_refine: int = 3,
    n_doublings: int | None = None,
) -> dict[str, np.ndarray | int | float | str]:
    """Compute detached NumPy TE spectrum dictionary matching ``exp01`` solver output."""
    if n_doublings is None:
        n_doublings = _compute_n_doublings(wavelengths, spec, max_order)
    with torch.no_grad():
        R, T = transmittance_torch_dimer(
            wavelengths=wavelengths,
            w1=w1,
            w2=w2,
            spec=spec,
            max_order=max_order,
            nx=nx,
            polar_angle_rad=polar_angle_rad,
            mode=mode,
            smooth_beta=smooth_beta,
            num_slices=num_slices,
            num_refine=num_refine,
            n_doublings=n_doublings,
        )
    R_np = R.cpu().numpy()
    T_np = T.cpu().numpy()
    return {
        "wavelengths_um": np.asarray(wavelengths, dtype=np.float64),
        "R": R_np,
        "T": T_np,
        "energy_error": float(np.max(np.abs(R_np + T_np - 1.0))),
        "mode": mode,
        "n_doublings": n_doublings,
    }


def make_synthetic_2d_rcwa_inputs(
    batch_size: int,
    n_dim: int,
    device: torch.device,
    real_dtype: torch.dtype,
    complex_dtype: torch.dtype,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Construct well-conditioned 2D-scale passive RCWA inputs ``(A, kx_norm, k0, n_doublings)``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.arange(n_dim, dtype=torch.float64)
    diff = (idx[:, None] - idx[None, :]).abs()
    decay = torch.exp(-0.25 * diff)

    # Hermitian positive-definite dielectric convolution matrix mimicking passive Si/air 2D cell
    rand_r = torch.randn((n_dim, n_dim), generator=gen, dtype=torch.float64) * 0.15
    rand_i = torch.randn((n_dim, n_dim), generator=gen, dtype=torch.float64) * 0.10
    toe_like = 5.5 * torch.eye(n_dim, dtype=torch.float64) + torch.complex(
        0.5 * (rand_r + rand_r.T) * decay,
        0.5 * (rand_i - rand_i.T) * decay,
    )
    eps_mat = toe_like.to(device=device, dtype=complex_dtype)

    wl = torch.linspace(1.30, 1.35, batch_size, dtype=real_dtype, device=device)
    k0 = (2.0 * math.pi) / wl
    half = (n_dim - 1) / 2.0
    m_vals = (torch.arange(n_dim, dtype=real_dtype, device=device) - half) / max(1.0, math.sqrt(n_dim))
    kx_norm = m_vals[None, :] * (wl[:, None] / 0.90)

    A = eps_mat.unsqueeze(0) - torch.diag_embed((kx_norm**2).to(complex_dtype))
    n_doublings = 7
    return A, kx_norm, k0, n_doublings


def solve_rcwa_synthetic_2d_scale(
    A: torch.Tensor,
    kx_norm: torch.Tensor,
    k0: torch.Tensor,
    n_doublings: int,
    mode: PrecisionMode,
    num_slices: int = 8,
    num_refine: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Mode-Free RCWA on prebuilt 2D-scale matrices ``A (B, N, N)``."""
    _, _, _, mm_fn, solve_fn = _get_backend_config(
        mode, num_slices=num_slices, num_refine=num_refine
    )
    center_idx = A.shape[-1] // 2
    return _solve_modefree_batched_core(
        A=A,
        kx_norm=kx_norm,
        k0=k0,
        thickness=0.25,
        n_air=1.0,
        n_sub=1.45,
        center_idx=center_idx,
        n_doublings=n_doublings,
        mm_fn=mm_fn,
        solve_fn=solve_fn,
    )


def solve_eig_baseline(
    A: torch.Tensor,
    hermitian: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute eigendecomposition baseline mimicking standard 2D RCWA (``eig``) or 1D TE (``eigh``)."""
    if hermitian:
        return torch.linalg.eigh(A)
    return torch.linalg.eig(A)
