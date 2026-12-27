"""Full 3D vector (2D bi-periodic) multi-slice RCWA with Li factorization & INT8 Ozaki backend.

Implements exact Maxwell curl equations under exp(-i*omega*t), scaled magnetic
field H~ = -i * eta0 * H, and normalized vertical coordinate z~ = k0 * z:
  d/dz~ [Ex, Ey]^T = P_l [Hx~, Hy~]^T,    d/dz~ [Hx~, Hy~]^T = Q_l [Ex, Ey]^T.

Key features:
  - Circular 2D Floquet expansion (m^2 + n^2 <= M^2, total size N = 2 * N_G).
  - Choice of scalar FFT or Li/Schuster normal-vector Fourier factorization
    ("normal") eliminating staircase Gibbs ringing at high-contrast boundaries.
  - Mode-free shared-power Paterson-Stockmeyer (deg=16, s=4, default) or
    degree-8 Horner thin-slice Taylor propagator + binary Redheffer
    scattering-matrix reduction, executable with zero native FP64 on Ampere INT8
    Tensor Cores via Triton Ozaki bit-slicing ("gpu_ozaki_int8").
  - Also supports reference complex eigensolver ("eig") on GPU/CPU for parity.
  - Exact 2x2 Jones transmission & reflection matrices (t_ss, t_sp, t_ps, t_pp),
    Cartesian laboratory Jones transfer T_lab(kx, ky), and Poynting-flux conservation.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch

from photon_prime.gpu.triton_ozaki import mixed_precision_csolve, ozaki_cmatmul
from photon_prime.vector3d.materials import eps_sio2_sellmeier

VectorFormulation = Literal["fft", "normal"]
VectorBackend = Literal["cpu_f64", "gpu_f64", "gpu_f32", "gpu_ozaki_int8", "gpu_ozaki_fp16"]
VectorPropagator = Literal["ps16", "horner8"]


@dataclass(frozen=True)
class Metasurface3DSpec:
    """Bi-periodic 3D dielectric metasurface stack specification (um)."""

    period_x: float = 0.96
    period_y: float = 0.96
    thickness: float = 0.22
    n_sup: float = 1.00
    n_sub: float = 1.444
    kappa_si: float = 0.0
    max_order: int = 6
    grid_nx: int = 128
    grid_ny: int = 128


@dataclass
class Vector3DResult:
    """Outputs of a 3D vector multi-slice simulation."""

    J_t: torch.Tensor  # (B, 2, 2) complex zeroth-order Jones transmission [[t_ss, t_sp], [t_ps, t_pp]]
    J_r: torch.Tensor  # (B, 2, 2) complex zeroth-order Jones reflection
    T_lab: torch.Tensor  # (B, 2, 2) complex zeroth-order in fixed lab (x, y) E-basis
    R_s: torch.Tensor  # (B,) total s-polarized reflectance (all orders)
    T_s: torch.Tensor  # (B,) total s-polarized transmittance (all orders)
    R_p: torch.Tensor  # (B,) total p-polarized reflectance (all orders)
    T_p: torch.Tensor  # (B,) total p-polarized transmittance (all orders)
    energy_err: torch.Tensor  # (B,) max(|R_s + T_s - 1|, |R_p + T_p - 1|)


def generate_circular_orders(max_order: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return circularly truncated 2D diffraction orders ``(m_idx, n_idx)`` sorted by radius."""
    rng = range(-max_order, max_order + 1)
    pairs = [(m, n) for m in rng for n in rng if (m * m + n * n) <= (max_order * max_order)]
    # Sort so (0, 0) sits strictly at index 0, followed by ascending radius^2.
    pairs.sort(key=lambda mn: (mn[0] * mn[0] + mn[1] * mn[1], abs(mn[0]), mn[0], mn[1]))
    m_t = torch.tensor([p[0] for p in pairs], dtype=torch.int64, device=device)
    n_t = torch.tensor([p[1] for p in pairs], dtype=torch.int64, device=device)
    return m_t, n_t


def _toep2d_from_grid(
    field_grid: torch.Tensor,
    dm: torch.Tensor,
    dn: torch.Tensor,
    complex_dtype: torch.dtype,
) -> torch.Tensor:
    """Build 2D Toeplitz convolution matrix ``(L, NG, NG)`` from real-space grids ``(L, Nx, Ny)``."""
    nx, ny = field_grid.shape[-2], field_grid.shape[-1]
    fh = torch.fft.fftn(field_grid.to(complex_dtype), dim=(-2, -1)) / float(nx * ny)
    dm_mod = torch.remainder(dm, nx)
    dn_mod = torch.remainder(dn, ny)
    return fh[..., dm_mod, dn_mod]


def _get_backend_ops(
    backend: VectorBackend,
    num_slices: int = 8,
    num_refine: int = 2,
    stabilized_solve: bool = True,
) -> tuple[torch.device, torch.dtype, torch.dtype, Callable, Callable]:
    if backend == "cpu_f64":
        mm = torch.matmul
        sol = torch.linalg.solve
        return torch.device("cpu"), torch.float64, torch.complex128, mm, sol
    if backend == "gpu_f64":
        return torch.device("cuda"), torch.float64, torch.complex128, torch.matmul, torch.linalg.solve
    if backend == "gpu_f32":
        return torch.device("cuda"), torch.float32, torch.complex64, torch.matmul, torch.linalg.solve
    if backend in ("gpu_ozaki_int8", "gpu_ozaki_fp16"):
        slice_dtype = "int8" if backend == "gpu_ozaki_int8" else "fp16"

        def _mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return ozaki_cmatmul(a, b, num_slices=num_slices, slice_dtype=slice_dtype)

        def _sol(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            if stabilized_solve:
                # Row equilibration improves FP32 LU preconditioning across evanescent orders.
                rscale = a.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                return mixed_precision_csolve(
                    a / rscale,
                    b / rscale,
                    num_refine=num_refine,
                    num_slices=num_slices,
                    slice_dtype=slice_dtype,
                )
            return mixed_precision_csolve(
                a, b, num_refine=num_refine, num_slices=num_slices, slice_dtype=slice_dtype
            )

        return torch.device("cuda"), torch.float64, torch.complex128, _mm, _sol
    raise ValueError(f"Unknown backend: {backend}")


def build_layer_pq_matrices(
    eps_layers: torch.Tensor,
    wavelengths_um: torch.Tensor,
    kx0_norm: torch.Tensor,
    ky0_norm: torch.Tensor,
    period_x: float,
    period_y: float,
    max_order: int,
    formulation: VectorFormulation = "normal",
    nx_layers: torch.Tensor | None = None,
    ny_layers: torch.Tensor | None = None,
    mm_fn: Callable = torch.matmul,
    solve_fn: Callable = torch.linalg.solve,
    eps_sup: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble ``P (B, L, 2NG, 2NG)`` and ``Q (B, L, 2NG, 2NG)`` Maxwell operators.

    Args:
        eps_layers: Real or complex permittivity ``(L, Nx, Ny)`` or ``(B, L, Nx, Ny)``.
        wavelengths_um: ``(B,)`` wavelengths in um.
        kx0_norm, ky0_norm: ``(B,)`` dimensionless in-plane wavevectors ``k_par / k0``
            (already including ``n_sup * sin(theta)`` if computed externally, or caller passes directly).
    Returns:
        ``(P, Q, kx_g, ky_g, m_orders, n_orders)`` where ``kx_g, ky_g`` have shape ``(B, NG)``.
    """
    dev = eps_layers.device
    complex_dtype = (
        torch.complex128
        if eps_layers.dtype in (torch.float64, torch.complex128)
        else torch.complex64
    )
    real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32

    m_ord, n_ord = generate_circular_orders(max_order, device=dev)
    ng = m_ord.shape[0]
    dm = m_ord[:, None] - m_ord[None, :]
    dn = n_ord[:, None] - n_ord[None, :]

    if eps_layers.ndim == 3:
        eps_l = eps_layers.unsqueeze(0)  # (1, L, Nx, Ny)
        broadcast_b = True
    elif eps_layers.ndim == 4:
        eps_l = eps_layers
        broadcast_b = False
    else:
        raise ValueError(f"Expected 3D or 4D eps_layers, got shape {eps_layers.shape}")

    nl = eps_l.shape[1]
    bsz = wavelengths_um.shape[0]

    # Fourier permittivity Toeplitz blocks for all layers (L, NG, NG) or (B, L, NG, NG)
    E_z = _toep2d_from_grid(eps_l, dm, dn, complex_dtype)
    eye_ng = torch.eye(ng, dtype=complex_dtype, device=dev)

    if formulation == "fft":
        E_xx = E_z
        E_yy = E_z
        E_xy = torch.zeros_like(E_z)
        E_yx = torch.zeros_like(E_z)
    elif formulation == "normal":
        if nx_layers is None or ny_layers is None:
            raise ValueError("formulation='normal' requires nx_layers and ny_layers unit normals.")
        nxl = nx_layers.unsqueeze(0) if nx_layers.ndim == 3 else nx_layers
        nyl = ny_layers.unsqueeze(0) if ny_layers.ndim == 3 else ny_layers

        eta_grid = 1.0 / eps_l
        eta_mat = _toep2d_from_grid(eta_grid, dm, dn, complex_dtype)
        # Compute E_inv^-1 cleanly via solve
        flat_shape = eta_mat.shape[:-2]
        eta_flat = eta_mat.reshape(-1, ng, ng)
        inv_eta_flat = solve_fn(eta_flat, eye_ng.unsqueeze(0).expand(eta_flat.shape[0], ng, ng))
        Delta = E_z - inv_eta_flat.reshape(*flat_shape, ng, ng)

        Nxx = _toep2d_from_grid(nxl * nxl, dm, dn, complex_dtype)
        Nyy = _toep2d_from_grid(nyl * nyl, dm, dn, complex_dtype)
        Nxy = _toep2d_from_grid(nxl * nyl, dm, dn, complex_dtype)

        # Symmetrized Li normal factorization in [Ex, Ey] basis: E_T = E_z I - 0.5*(Delta N + N Delta)
        # Standard Li: E_ij = E_z delta_ij - N_ik Delta_kj; symmetrization preserves Hermiticity cleanly.
        d_f = Delta.reshape(-1, ng, ng)
        nxx_f = Nxx.reshape(-1, ng, ng)
        nyy_f = Nyy.reshape(-1, ng, ng)
        nxy_f = Nxy.reshape(-1, ng, ng)
        N_2g = torch.cat(
            [
                torch.cat([nxx_f, nxy_f], dim=-1),
                torch.cat([nxy_f, nyy_f], dim=-1),
            ],
            dim=-2,
        )
        zeros_f = torch.zeros_like(d_f)
        D_2g = torch.cat(
            [
                torch.cat([d_f, zeros_f], dim=-1),
                torch.cat([zeros_f, d_f], dim=-1),
            ],
            dim=-2,
        )
        DN = 0.5 * (mm_fn(D_2g, N_2g) + mm_fn(N_2g, D_2g))
        E_shift = DN.reshape(*flat_shape, 2 * ng, 2 * ng)
        E_xx = E_z - E_shift[..., :ng, :ng]
        E_xy = -E_shift[..., :ng, ng:]
        E_yx = -E_shift[..., ng:, :ng]
        E_yy = E_z - E_shift[..., ng:, ng:]
    else:
        raise ValueError(f"Unknown formulation: {formulation}")

    # Expand across batch B if geometry is shared across B wavelengths/angles
    if broadcast_b:
        E_z = E_z.expand(bsz, nl, ng, ng)
        E_xx = E_xx.expand(bsz, nl, ng, ng)
        E_xy = E_xy.expand(bsz, nl, ng, ng)
        E_yx = E_yx.expand(bsz, nl, ng, ng)
        E_yy = E_yy.expand(bsz, nl, ng, ng)

    wls_c = wavelengths_um.to(real_dtype)
    kx0 = kx0_norm.to(real_dtype)
    ky0 = ky0_norm.to(real_dtype)
    kx_g = kx0[:, None] + m_ord[None, :].to(real_dtype) * (wls_c[:, None] / float(period_x))
    ky_g = ky0[:, None] + n_ord[None, :].to(real_dtype) * (wls_c[:, None] / float(period_y))

    kx_c = kx_g.to(complex_dtype)  # (B, NG)
    ky_c = ky_g.to(complex_dtype)

    # E_z^{-1} for all unique (B*L or L) matrices
    if broadcast_b:
        Ez_unique = E_z[0]  # (L, NG, NG)
        Ez_inv_unique = solve_fn(Ez_unique, eye_ng.unsqueeze(0).expand(nl, ng, ng))
        Ez_inv = Ez_inv_unique.unsqueeze(0).expand(bsz, nl, ng, ng)
    else:
        Ez_flat = E_z.reshape(bsz * nl, ng, ng)
        Ez_inv_flat = solve_fn(Ez_flat, eye_ng.unsqueeze(0).expand(bsz * nl, ng, ng))
        Ez_inv = Ez_inv_flat.reshape(bsz, nl, ng, ng)

    # Assemble P (B, L, 2NG, 2NG) and Q (B, L, 2NG, 2NG)
    kx_e = kx_c[:, None, :, None]  # (B, 1, NG, 1)
    ky_e = ky_c[:, None, :, None]
    kx_r = kx_c[:, None, None, :]  # (B, 1, 1, NG)
    ky_r = ky_c[:, None, None, :]

    P00 = -kx_e * Ez_inv * ky_r
    P01 = kx_e * Ez_inv * kx_r - eye_ng
    P10 = eye_ng - ky_e * Ez_inv * ky_r
    P11 = ky_e * Ez_inv * kx_r
    P = torch.cat([torch.cat([P00, P01], dim=-1), torch.cat([P10, P11], dim=-1)], dim=-2)

    kx_ky = torch.diag_embed(kx_c * ky_c)[:, None, :, :].expand(bsz, nl, ng, ng)
    kx_sq = torch.diag_embed(kx_c * kx_c)[:, None, :, :].expand(bsz, nl, ng, ng)
    ky_sq = torch.diag_embed(ky_c * ky_c)[:, None, :, :].expand(bsz, nl, ng, ng)

    Q00 = -kx_ky - E_yx
    Q01 = kx_sq - E_yy
    Q10 = E_xx - ky_sq
    Q11 = kx_ky + E_xy
    Q = torch.cat([torch.cat([Q00, Q01], dim=-1), torch.cat([Q10, Q11], dim=-1)], dim=-2)

    return P, Q, kx_g, ky_g, m_ord, n_ord


def _redheffer_star_batched(
    Sa: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Sb: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    mm_fn: Callable,
    solve_fn: Callable,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Whittaker-Culshaw Redheffer star product: [c_bot+, c_top-] = S [c_top+, c_bot-]."""
    sa11, sa12, sa21, sa22 = Sa
    sb11, sb12, sb21, sb22 = Sb
    m, n, _ = sa11.shape
    eye_n = torch.eye(n, dtype=sa11.dtype, device=sa11.device).unsqueeze(0).expand(m, n, n)

    # x1 = (I - sa12 @ sb21)^-1 @ sa11
    # x2 = (I - sb21 @ sa12)^-1 @ sb22
    x1 = solve_fn(eye_n - mm_fn(sa12, sb21), sa11)
    x2 = solve_fn(eye_n - mm_fn(sb21, sa12), sb22)

    s11 = mm_fn(sb11, x1)
    s12 = sb12 + mm_fn(sb11, mm_fn(sa12, x2))
    s21 = sa21 + mm_fn(sa22, mm_fn(sb21, x1))
    s22 = mm_fn(sa22, x2)
    return s11, s12, s21, s22


def _redheffer_star_chunked(
    Sa: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Sb: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    mm_fn: Callable,
    solve_fn: Callable,
    chunk_elems: int = 900_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m_tot, n, _ = Sa[0].shape
    chunk = max(1, chunk_elems // max(1, n * n))
    if m_tot <= chunk:
        return _redheffer_star_batched(Sa, Sb, mm_fn, solve_fn)
    o11, o12, o21, o22 = [], [], [], []
    for st in range(0, m_tot, chunk):
        en = min(st + chunk, m_tot)
        sp = _redheffer_star_batched(
            (Sa[0][st:en], Sa[1][st:en], Sa[2][st:en], Sa[3][st:en]),
            (Sb[0][st:en], Sb[1][st:en], Sb[2][st:en], Sb[3][st:en]),
            mm_fn,
            solve_fn,
        )
        o11.append(sp[0])
        o12.append(sp[1])
        o21.append(sp[2])
        o22.append(sp[3])
    return torch.cat(o11, 0), torch.cat(o12, 0), torch.cat(o21, 0), torch.cat(o22, 0)


def _redheffer_tree_reduce(
    S_layers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    bsz: int,
    nl: int,
    mm_fn: Callable,
    solve_fn: Callable,
    chunk_elems: int = 900_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = S_layers[0].shape[-1]
    cur: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] = (
        S_layers[0].reshape(bsz, nl, n, n),
        S_layers[1].reshape(bsz, nl, n, n),
        S_layers[2].reshape(bsz, nl, n, n),
        S_layers[3].reshape(bsz, nl, n, n),
    )
    cur_l = nl
    while cur_l > 1:
        n_pairs = cur_l // 2
        sa: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] = (
            cur[0][:, 0 : 2 * n_pairs : 2].reshape(bsz * n_pairs, n, n),
            cur[1][:, 0 : 2 * n_pairs : 2].reshape(bsz * n_pairs, n, n),
            cur[2][:, 0 : 2 * n_pairs : 2].reshape(bsz * n_pairs, n, n),
            cur[3][:, 0 : 2 * n_pairs : 2].reshape(bsz * n_pairs, n, n),
        )
        sb: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] = (
            cur[0][:, 1 : 2 * n_pairs : 2].reshape(bsz * n_pairs, n, n),
            cur[1][:, 1 : 2 * n_pairs : 2].reshape(bsz * n_pairs, n, n),
            cur[2][:, 1 : 2 * n_pairs : 2].reshape(bsz * n_pairs, n, n),
            cur[3][:, 1 : 2 * n_pairs : 2].reshape(bsz * n_pairs, n, n),
        )
        sp = _redheffer_star_chunked(sa, sb, mm_fn, solve_fn, chunk_elems=chunk_elems)
        sp4: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] = (
            sp[0].reshape(bsz, n_pairs, n, n),
            sp[1].reshape(bsz, n_pairs, n, n),
            sp[2].reshape(bsz, n_pairs, n, n),
            sp[3].reshape(bsz, n_pairs, n, n),
        )
        if cur_l % 2 == 1:
            cur = (
                torch.cat([sp4[0], cur[0][:, -1:]], dim=1),
                torch.cat([sp4[1], cur[1][:, -1:]], dim=1),
                torch.cat([sp4[2], cur[2][:, -1:]], dim=1),
                torch.cat([sp4[3], cur[3][:, -1:]], dim=1),
            )
        else:
            cur = sp4
        cur_l = cur[0].shape[1]
    return cur[0].squeeze(1), cur[1].squeeze(1), cur[2].squeeze(1), cur[3].squeeze(1)


def _taylor_cos_sinc_coeffs(deg: int) -> tuple[list[float], list[float]]:
    """Taylor coefficients for ``cos(sqrt(X))`` and ``sinc(sqrt(X))`` up to degree ``deg``."""
    # c_k = (-1)^k / (2k)! ,  s_k = (-1)^k / (2k+1)!
    c_coeffs = [1.0]
    s_coeffs = [1.0]
    for k in range(1, deg + 1):
        c_coeffs.append(-c_coeffs[-1] / (2 * k * (2 * k - 1)))
        s_coeffs.append(-s_coeffs[-1] / ((2 * k) * (2 * k + 1)))
    return c_coeffs, s_coeffs


def _eval_ps_poly(
    X: torch.Tensor,
    coeffs: list[float],
    eye_b: torch.Tensor,
    s_step: int,
    mm_fn: Callable,
) -> torch.Tensor:
    """Evaluate ``sum_{k=0}^deg coeffs[k] * X^k`` via Paterson-Stockmeyer with step ``s_step``."""
    deg = len(coeffs) - 1
    powers = [eye_b, X]
    for _ in range(2, s_step + 1):
        powers.append(mm_fn(powers[-1], X))
    Xs = powers[s_step]
    n_blocks = (deg // s_step) + 1
    acc: torch.Tensor | None = None
    for j in range(n_blocks - 1, -1, -1):
        base = j * s_step
        q = coeffs[base] * powers[0]
        for i in range(1, s_step):
            idx = base + i
            if idx <= deg:
                q = q + coeffs[idx] * powers[i]
        acc = q if acc is None else (q + mm_fn(Xs, acc))
    assert acc is not None
    return acc


def _compute_layer_s_modefree(
    P: torch.Tensor,
    Q: torch.Tensor,
    k0_dz: torch.Tensor,
    y0: torch.Tensor,
    n_sub_doublings: int,
    mm_fn: Callable,
    solve_fn: Callable,
    chunk_elems: int = 900_000,
    propagator: VectorPropagator = "ps16",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-slice scattering matrices in universal evanescent gap basis.

    Supports ``propagator="ps16"`` (shared-power Paterson-Stockmeyer, deg=16, s=4)
    and ``propagator="horner8"`` (degree-8 Horner baseline).
    """
    bsz, nl, n2, _ = P.shape
    ng = n2 // 2
    complex_dtype = P.dtype
    dev = P.device

    scale = float(2**n_sub_doublings)
    tau = (k0_dz / scale)[:, None].expand(bsz, nl).reshape(bsz * nl)

    P_f = P.reshape(bsz * nl, n2, n2)
    Q_f = Q.reshape(bsz * nl, n2, n2)
    y0_f = y0[:, None, :].expand(bsz, nl, ng).reshape(bsz * nl, ng)

    m_tot = bsz * nl
    chunk = max(1, chunk_elems // max(1, n2 * n2))

    if propagator == "ps16":
        deg, s_step = 16, 4
    elif propagator == "horner8":
        deg, s_step = 8, 1
    else:
        raise ValueError(f"Unknown propagator: {propagator}")
    c_coeffs, s_coeffs = _taylor_cos_sinc_coeffs(deg)

    eye_n2 = torch.eye(n2, dtype=complex_dtype, device=dev)
    s11_l, s12_l, s21_l, s22_l = [], [], [], []

    for st in range(0, m_tot, chunk):
        en = min(st + chunk, m_tot)
        cm = en - st
        p_c = P_f[st:en]
        q_c = Q_f[st:en]
        tau_c = tau[st:en][:, None, None].to(complex_dtype)
        y0_c = y0_f[st:en]

        # X = -tau^2 * P @ Q ,  X_tilde = -tau^2 * Q @ P
        pq = mm_fn(p_c, q_c)
        qp = mm_fn(q_c, p_c)
        X = -(tau_c * tau_c) * pq
        Xt = -(tau_c * tau_c) * qp

        eye_b = eye_n2.unsqueeze(0).expand(cm, n2, n2)
        if propagator == "ps16":
            # Shared-power Paterson-Stockmeyer (deg=16, s=4) for C_e and S_e
            powers_x = [eye_b, X]
            for _ in range(2, s_step + 1):
                powers_x.append(mm_fn(powers_x[-1], X))
            Xs = powers_x[s_step]
            n_blocks = (deg // s_step) + 1
            C_e: torch.Tensor | None = None
            S_e: torch.Tensor | None = None
            for j in range(n_blocks - 1, -1, -1):
                base = j * s_step
                qc = c_coeffs[base] * powers_x[0]
                qs = s_coeffs[base] * powers_x[0]
                for i in range(1, s_step):
                    idx = base + i
                    if idx <= deg:
                        qc = qc + c_coeffs[idx] * powers_x[i]
                        qs = qs + s_coeffs[idx] * powers_x[i]
                if C_e is None:
                    C_e = qc
                    S_e = qs
                else:
                    C_e = qc + mm_fn(Xs, C_e)
                    S_e = qs + mm_fn(Xs, S_e)
            assert C_e is not None and S_e is not None
            del powers_x, Xs, X
            C_h = _eval_ps_poly(Xt, c_coeffs, eye_b, s_step, mm_fn)
            del Xt
        else:
            C_e = c_coeffs[8] * eye_b
            S_e = s_coeffs[8] * eye_b
            C_h = c_coeffs[8] * eye_b
            for k in range(7, -1, -1):
                C_e = c_coeffs[k] * eye_b + mm_fn(X, C_e)
                S_e = s_coeffs[k] * eye_b + mm_fn(X, S_e)
                C_h = c_coeffs[k] * eye_b + mm_fn(Xt, C_h)

        # Fundamental propagator M_prop mapping [e(0), h~(0)] -> [e(tau), h~(tau)]
        M11 = C_e
        M12 = tau_c * mm_fn(S_e, p_c)
        M21 = tau_c * mm_fn(q_c, S_e)
        M22 = C_h

        # Transform via non-singular reference gap basis: W0 = I, V0 = [[0, i*Y0], [-i*Y0, 0]]
        # V0^{-1} = [[0, i*Y0^{-1}], [-i*Y0^{-1}, 0]]
        def _mul_v0_right(A: torch.Tensor, _y0: torch.Tensor = y0_c) -> torch.Tensor:
            # A @ V0: first NG cols become (-i * y0 * A[:, NG:]), last NG cols become (i * y0 * A[:, :NG])
            a_l = A[..., :ng]
            a_r = A[..., ng:]
            top_l = (-1j) * a_r * _y0[:, None, :]
            top_r = (1j) * a_l * _y0[:, None, :]
            return torch.cat([top_l, top_r], dim=-1)

        def _mul_invv0_left(A: torch.Tensor, _y0: torch.Tensor = y0_c) -> torch.Tensor:
            # V0^{-1} @ A: top NG rows become (+i/y0 * A[NG:]), bottom NG rows become (-i/y0 * A[:NG])
            inv_y = (1.0 / _y0)[:, :, None]
            t_rows = (1j) * inv_y * A[..., ng:, :]
            b_rows = (-1j) * inv_y * A[..., :ng, :]
            return torch.cat([t_rows, b_rows], dim=-2)

        assert M11 is not None and M12 is not None and M21 is not None and M22 is not None
        M12V0 = _mul_v0_right(M12)
        V0iM21 = _mul_invv0_left(M21)
        V0iM22V0 = _mul_invv0_left(_mul_v0_right(M22))

        T11 = M11 + M12V0
        T12 = M11 - M12V0
        # e(tau) = c+ + c- = (M11 + M12 V0) c+_0 + (M11 - M12 V0) c-_0
        # c+(tau)-c-(tau) = V0^{-1}(M21 + M22 V0) c+_0 + V0^{-1}(M21 - M22 V0) c-_0
        Tm_1 = V0iM21 + V0iM22V0
        Tm_2 = V0iM21 - V0iM22V0

        W11 = 0.5 * (T11 + Tm_1)
        W12 = 0.5 * (T12 + Tm_2)
        W21 = 0.5 * (T11 - Tm_1)
        W22 = 0.5 * (T12 - Tm_2)

        sol_w = solve_fn(W22, torch.cat([-W21, eye_b], dim=-1))
        s21 = sol_w[..., :n2]
        s22 = sol_w[..., n2:]
        w12_sol = mm_fn(W12, sol_w)
        s11 = W11 + w12_sol[..., :n2]
        s12 = w12_sol[..., n2:]

        s_c = (s11, s12, s21, s22)
        for _ in range(n_sub_doublings):
            s_c = _redheffer_star_batched(s_c, s_c, mm_fn, solve_fn)
        s11_l.append(s_c[0])
        s12_l.append(s_c[1])
        s21_l.append(s_c[2])
        s22_l.append(s_c[3])

    return torch.cat(s11_l, 0), torch.cat(s12_l, 0), torch.cat(s21_l, 0), torch.cat(s22_l, 0)


def _compute_layer_s_eig(
    P: torch.Tensor,
    Q: torch.Tensor,
    k0_dz: torch.Tensor,
    y0: torch.Tensor,
    chunk_elems: int = 900_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference eigensolver layer S-matrices in exact same Rumpf gap basis."""
    bsz, nl, n2, _ = P.shape
    ng = n2 // 2
    complex_dtype = P.dtype
    dev = P.device

    P_f = P.reshape(bsz * nl, n2, n2)
    Q_f = Q.reshape(bsz * nl, n2, n2)
    k0_f = k0_dz[:, None].expand(bsz, nl).reshape(bsz * nl)
    y0_f = y0[:, None, :].expand(bsz, nl, ng).reshape(bsz * nl, ng)

    eye_n2 = torch.eye(n2, dtype=complex_dtype, device=dev)
    s11_l, s12_l, s21_l, s22_l = [], [], [], []
    m_tot = bsz * nl
    chunk = max(1, chunk_elems // max(1, n2 * n2))

    for st in range(0, m_tot, chunk):
        en = min(st + chunk, m_tot)
        cm = en - st
        p_c = P_f[st:en]
        q_c = Q_f[st:en]
        k0_c = k0_f[st:en]
        y0_c = y0_f[st:en]

        omega2 = -torch.matmul(p_c, q_c)
        lam2, W = torch.linalg.eig(omega2)
        lam = torch.sqrt(lam2)
        flip = (lam.real + lam.imag) < 0.0
        lam = torch.where(flip, -lam, lam)

        # V = -i * Q @ W @ diag(1 / lam)  (note P*Q*W = -lam^2*W -> d/dz~ W = i*lam*W = P*V)
        lam_safe = torch.where(lam.abs() < 1e-12, torch.full_like(lam, 1e-12 + 0j), lam)
        V = (-1j) * torch.matmul(q_c, W) / lam_safe[:, None, :]

        # Interface to reference gap (W0 = I, V0 = [[0, i*y0], [-i*y0, 0]]) -> V0^{-1} @ V
        inv_y = (1.0 / y0_c)[:, :, None]
        V0iV = torch.cat([(1j) * inv_y * V[..., ng:, :], (-1j) * inv_y * V[..., :ng, :]], dim=-2)

        A = W + V0iV
        B = W - V0iV
        eye_b = eye_n2.unsqueeze(0).expand(cm, n2, n2)
        AinvB = torch.linalg.solve(A, torch.cat([B, eye_b], dim=-1))
        G_ab = AinvB[..., :n2]
        Ainv = AinvB[..., n2:]

        phi = torch.exp(1j * lam * k0_c[:, None].to(complex_dtype))
        # From c_0+ + c_0- = W a + W e^{i Phi} b, c_0+ - c_0- = V0^{-1}V(a - e^{i Phi} b):
        # 2 c_0+ = A a + B e^{i Phi} b,  2 c_0- = B a + A e^{i Phi} b;
        # c_1+ = W e^{i Phi} a + ... -> exact symmetric Rumpf formula:
        # b = -A^{-1} B a + 2 A^{-1} e^{-iPhi}... avoiding e^{+i Phi}, work with X = e^{i lam dz}:
        # Let F = (A^{-1} B) * X, then (I - F @ F) c+ = A^{-1} ... wait check against Rumpf Eq:
        # S21 = (A - B X A^{-1} B X)^{-1} (B X A^{-1} A ... wait use:
        # Wave equations inside homogeneous layer:
        # At z=0: 2 c0+ = A a + B (X b_tilde),  2 c0- = B a + A (X b_tilde)  [where X = diag(phi)]
        # At z=dz: 2 c1+ = A (X a) + B b_tilde, 2 c1- = B (X a) + A b_tilde
        # Solve for [X a, b_tilde]? Simpler directly from W_layer via inverse propagation? No, X = e^{i lam dz} is <=1!
        # Let a_bar = A a, wait: from 2 c0+ = A a + B X b_tilde and 2 c1- = B X a + A b_tilde:
        # a = A^{-1}(2 c0+ - B X b_tilde) -> A^{-1} B X is contraction (<=1)!
        # Set G = A^{-1} B; define F = diag_right(G, phi) = G * phi[:, None, :]
        # Wait b_tilde = A^{-1}(2 c1- - B X a), substitute a -> b_tilde:
        # (I - F^2) b_tilde = 2 A^{-1} c1- - 2 F A^{-1} c0+ !
        # Actually factor out Factor 2: set u_plus = a, u_minus = b_tilde:
        # c0+ = 0.5(A a + B X b), c1- = 0.5(B X a + A b) -> A a + B X b = 2 c0+, B X a + A b = 2 c1-
        # -> a = 2 A^{-1} c0+ - F b, and b = 2 A^{-1} c1- - F a
        # -> (I - F^2) a = 2 A^{-1} c0+ - 2 F A^{-1} c1-! Wait factor 2?! Let's check uniform identity when W=I, V0=V -> B=0, A=2I:
        # When B=0, A=2I, F=0: a = 2 (0.5 I) c0+ = c0+, b = c1-, then c1+ = 0.5(A X a + B b) = X a = X c0+! Exact!
        F = G_ab * phi[:, None, :]
        I_m_F2 = eye_b - torch.matmul(F, F)
        c_rhs = torch.cat([Ainv, torch.matmul(F, Ainv)], dim=-1)
        sol = torch.linalg.solve(I_m_F2, 2.0 * c_rhs)
        X_c0 = sol[..., :n2]  # map c0+ -> a (Wait subtract F Ainv c1- for c1-)
        X_c1 = -sol[..., n2:]
        # Wait: (I - F^2) a = 2 A^{-1} c0+ - 2 F A^{-1} c1- -> a = sol[:n2] c0+ - sol[n2:] c1-!
        # Symmetric in c0+, c1-: b = -sol[n2:] c0+ + sol[:n2] c1-!
        # Then c0- = 0.5 (B a + A X b) = 0.5 (B (X_c0 c0+ + X_c1 c1-) + A phi * (-F Ainv?... Wait use b)):
        a_from_0 = X_c0
        a_from_1 = X_c1
        b_from_0 = X_c1
        b_from_1 = X_c0
        s21 = 0.5 * (torch.matmul(B, a_from_0) + torch.matmul(A * phi[:, None, :], b_from_0))
        s22 = 0.5 * (torch.matmul(B, a_from_1) + torch.matmul(A * phi[:, None, :], b_from_1))
        s11 = 0.5 * (torch.matmul(A * phi[:, None, :], a_from_0) + torch.matmul(B, b_from_0))
        s12 = 0.5 * (torch.matmul(A * phi[:, None, :], a_from_1) + torch.matmul(B, b_from_1))

        s11_l.append(s11)
        s12_l.append(s12)
        s21_l.append(s21)
        s22_l.append(s22)

    return torch.cat(s11_l, 0), torch.cat(s12_l, 0), torch.cat(s21_l, 0), torch.cat(s22_l, 0)


def _uniform_v_matrix(
    eps_med: torch.Tensor,
    kx_g: torch.Tensor,
    ky_g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return homogeneous block-2x2 magnetic matrix ``V_m`` (in gap normalized ``[Ex, Ey]`` basis) and ``kz_g``."""
    bsz, ng = kx_g.shape
    complex_dtype = torch.complex128 if eps_med.dtype in (torch.float64, torch.complex128) else torch.complex64
    eps_c = eps_med.to(complex_dtype)
    if eps_c.ndim == 1:
        eps_c = eps_c[:, None]
    kx_c = kx_g.to(complex_dtype)
    ky_c = ky_g.to(complex_dtype)
    kz2 = eps_c - kx_c * kx_c - ky_c * ky_c
    kz = torch.sqrt(kz2)
    flip = (kz.real + kz.imag) < 0.0
    kz = torch.where(flip, -kz, kz)
    kz_safe = torch.where(kz.abs() < 1e-11, torch.full_like(kz, 1e-11 + 0j), kz)

    # V_m = -i Q_m / kz_g  applied directly on each g
    # Q_m^(g) = [[-kx ky, kx^2 - eps], [eps - ky^2, kx ky]]
    n2 = 2 * ng
    V = torch.zeros((bsz, n2, n2), dtype=complex_dtype, device=kx_g.device)
    inv_ikz = -1j / kz_safe
    idx = torch.arange(ng, device=kx_g.device)
    V[:, idx, idx] = inv_ikz * (-kx_c * ky_c)
    V[:, idx, ng + idx] = inv_ikz * (kx_c * kx_c - eps_c)
    V[:, ng + idx, idx] = inv_ikz * (eps_c - ky_c * ky_c)
    V[:, ng + idx, ng + idx] = inv_ikz * (kx_c * ky_c)
    return V, kz


def _interface_gap_to_medium_s(
    eps_med: torch.Tensor,
    kx_g: torch.Tensor,
    ky_g: torch.Tensor,
    y0: torch.Tensor,
    side: Literal["top", "bottom"],
    mm_fn: Callable,
    solve_fn: Callable,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Compute interface S-matrix linking external uniform medium and internal reference gap."""
    bsz, ng = kx_g.shape
    n2 = 2 * ng
    V_m, kz_m = _uniform_v_matrix(eps_med, kx_g, ky_g)
    complex_dtype = V_m.dtype
    dev = V_m.device

    # V0^{-1} V_m
    inv_y = (1.0 / y0)[:, :, None]
    V0iVm = torch.cat([(1j) * inv_y * V_m[..., ng:, :], (-1j) * inv_y * V_m[..., :ng, :]], dim=-2)
    eye_n2 = torch.eye(n2, dtype=complex_dtype, device=dev).unsqueeze(0).expand(bsz, n2, n2)

    # Boundary match between medium (left) and gap (right) when side=="top":
    #   c_m+ + c_m- = c_gap+ + c_gap-
    #   V0^{-1} V_m (c_m+ - c_m-) = c_gap+ - c_gap-
    # => 2 c_gap+ = (I + V0^{-1} V_m) c_m+ + (I - V0^{-1} V_m) c_m-
    # => c_m+ + c_m- = c_gap+ + c_gap- -> equivalently:
    # A = I + V0iVm, B = I - V0iVm:
    #   (I + V0iVm) c_m- - 2 c_gap- = -(I - V0iVm) c_m+  ? Wait:
    # Add/subtract directly at gap-side (zero thickness interface):
    # Top interface (medium -> gap):
    #   A c_m+ + B c_m- = 2 c_gap+ ? Look:
    #   eq1: c_m+ + c_m- = c_gap+ + c_gap-
    #   eq2: V0iVm c_m+ - V0iVm c_m- = c_gap+ - c_gap-
    # Add eq1+eq2: 2 c_gap+ = A c_m+ + B c_m-
    # Sub eq1-eq2: 2 c_gap- = B c_m+ + A c_m-  ->  c_m- = -A^{-1} B c_m+ + 2 A^{-1} c_gap-!
    # Check limit V_m == V0 (V0iVm = I -> A=2I, B=0): c_m- = c_gap-, c_gap+ = c_m+! Exact!
    A = eye_n2 + V0iVm
    B = eye_n2 - V0iVm
    sol_A = solve_fn(A, torch.cat([B, eye_n2], dim=-1))
    AinvB = sol_A[..., :n2]
    Ainv = sol_A[..., n2:]

    if side == "top":
        # Incoming: [c_m+ (top left), c_gap- (bottom right)] -> Outgoing: [c_gap+, c_m-]
        s21 = -AinvB
        s22 = 2.0 * Ainv
        s11 = 0.5 * (A + mm_fn(B, s21))
        s12 = 0.5 * mm_fn(B, s22)
    else:
        # Bottom interface (gap -> medium):
        # 2 c_gap+ = A c_m+ + B c_m-,  2 c_gap- = B c_m+ + A c_m-
        # Solve for [c_m+, c_gap-] in terms of [c_gap+, c_m-]:
        # c_m+ = 2 A^{-1} c_gap+ - A^{-1} B c_m-
        s11 = 2.0 * Ainv
        s12 = -AinvB
        s21 = 0.5 * mm_fn(B, s11)
        s22 = 0.5 * (A + mm_fn(B, s12))
    return (s11, s12, s21, s22), V_m, kz_m


def _sp_inplane_basis(
    kx_norm: torch.Tensor,
    ky_norm: torch.Tensor,
    kz_norm: torch.Tensor,
    eps_med: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return in-plane ``(Ex, Ey)`` components for unit-flux ``(s, p)`` waves in uniform medium.

    Both vectors are defined such that a single forward/backward mode amplitude ``a`` produces
    ``e = a * v`` carrying exact Poynting flux ``S_z / (1/(2 eta0)) = Re(kz_norm) * |a|^2``
    for real ``eps_med`` and real ``kz_norm > 0``.
    """
    complex_dtype = kz_norm.dtype
    eps_c = eps_med.to(complex_dtype)
    kpar2 = kx_norm * kx_norm + ky_norm * ky_norm
    kpar = torch.sqrt(kpar2)
    is_norm = kpar < 1e-11
    kpar_safe = torch.where(is_norm, torch.ones_like(kpar), kpar)

    # Normal incidence convention: s -> +y, p -> +x (right-handed (p, s, z) = (x, y, z))
    sx = torch.where(is_norm, torch.zeros_like(kx_norm), -ky_norm / kpar_safe).to(complex_dtype)
    sy = torch.where(is_norm, torch.ones_like(kx_norm), kx_norm / kpar_safe).to(complex_dtype)

    n_med = torch.sqrt(eps_c)
    px_dir = torch.where(is_norm, torch.ones_like(kx_norm), kx_norm / kpar_safe).to(complex_dtype)
    py_dir = torch.where(is_norm, torch.zeros_like(kx_norm), ky_norm / kpar_safe).to(complex_dtype)
    p_scale = kz_norm / n_med

    e_s = torch.stack([sx, sy], dim=-1)  # (B, 2)
    e_p = torch.stack([p_scale * px_dir, p_scale * py_dir], dim=-1)  # (B, 2)
    return e_s, e_p


def _compute_poynting_flux_total(
    e_xy: torch.Tensor,
    h_tilde: torch.Tensor,
) -> torch.Tensor:
    """Exact time-averaged z-Poynting flux (in ``1 / (2 eta0)`` units) summed over all orders.

    Args:
        e_xy: ``(B, 2*NG)`` tangential E = [Ex, Ey]
        h_tilde: ``(B, 2*NG)`` scaled H~ = -i*eta0*[Hx, Hy]
    Returns:
        Scalar total z-flux ``(B,)``.
    """
    ng = e_xy.shape[-1] // 2
    ex = e_xy[..., :ng]
    ey = e_xy[..., ng:]
    hx = h_tilde[..., :ng]
    hy = h_tilde[..., ng:]
    # Re(E x H*)_z with H* = (i/eta0 H~)* = -i/eta0 H~* -> +Im(Ex * H~y* - Ey * H~x*)
    sz_orders = torch.imag(ex * hy.conj() - ey * hx.conj())
    return sz_orders.sum(dim=-1)


def solve_3d_multilayer(
    eps_layers: torch.Tensor,
    wavelengths_um: float | torch.Tensor,
    kx0_norm: float | torch.Tensor = 0.0,
    ky0_norm: float | torch.Tensor = 0.0,
    spec: Metasurface3DSpec = Metasurface3DSpec(),
    formulation: VectorFormulation = "normal",
    backend: VectorBackend = "gpu_ozaki_int8",
    nx_layers: torch.Tensor | None = None,
    ny_layers: torch.Tensor | None = None,
    eps_sup: float | torch.Tensor | None = None,
    eps_sub: float | torch.Tensor | None = None,
    num_slices: int = 8,
    num_refine: int = 2,
    n_sub_doublings: int | None = None,
    use_eig: bool = False,
    chunk_elems: int = 900_000,
    propagator: VectorPropagator = "ps16",
) -> Vector3DResult:
    """Solve full 3D vector multi-slice metasurface scattering across batched (wavelength, k_par).

    Args:
        eps_layers: ``(L, Nx, Ny)`` or ``(B, L, Nx, Ny)`` slice permittivities.
        wavelengths_um: Scalar or ``(B,)`` wavelengths (um).
        kx0_norm, ky0_norm: Scalar or ``(B,)`` dimensionless in-plane wavevectors ``k_par / k0``.
        spec: Geometry and discretization specification.
        formulation: ``"normal"`` (Li normal-vector rule) or ``"fft"``.
        backend: Execution arithmetic backend (``"gpu_ozaki_int8"``, ``"gpu_f64"``, ``"cpu_f64"``, ``"gpu_f32"``).
        nx_layers, ny_layers: Smooth unit normals ``(L, Nx, Ny)`` required if ``formulation == "normal"``.
        eps_sup, eps_sub: Optional superstrate/substrate permittivities (defaults: air & Sellmeier SiO2).
        num_slices: Ozaki slices (7 or 8 for INT8/FP16).
        num_refine: Iterative refinement sweeps for linear solves (default 2; 1 degrades global parity to ~1e-11).
        n_sub_doublings: Override sub-slice doubling depth (auto-selected if ``None``).
        use_eig: If True, solve layer modes via ``torch.linalg.eig`` instead of mode-free Taylor propagator.
        propagator: Mode-free Taylor propagator (``"ps16"`` default Paterson-Stockmeyer deg=16/s=4, or ``"horner8"``).
    """
    dev, real_dtype, complex_dtype, mm_fn, solve_fn = _get_backend_ops(
        backend, num_slices=num_slices, num_refine=num_refine
    )

    eps_l = eps_layers.to(device=dev, dtype=complex_dtype)
    nxl = nx_layers.to(device=dev, dtype=real_dtype) if nx_layers is not None else None
    nyl = ny_layers.to(device=dev, dtype=real_dtype) if ny_layers is not None else None

    wls = torch.as_tensor(wavelengths_um, dtype=real_dtype, device=dev)
    kx0 = torch.as_tensor(kx0_norm, dtype=real_dtype, device=dev)
    ky0 = torch.as_tensor(ky0_norm, dtype=real_dtype, device=dev)

    # Broadcast wavelengths and wavevectors to shared batch B
    wls_b, kx0_b, ky0_b = torch.broadcast_tensors(wls, kx0, ky0)
    wls_b = wls_b.reshape(-1)
    kx0_b = kx0_b.reshape(-1)
    ky0_b = ky0_b.reshape(-1)
    bsz = wls_b.shape[0]

    nl = eps_l.shape[0] if eps_l.ndim == 3 else eps_l.shape[1]

    if eps_sup is None:
        eps_sup_t = torch.full((bsz,), spec.n_sup**2, dtype=complex_dtype, device=dev)
    else:
        eps_sup_t = torch.as_tensor(eps_sup, dtype=complex_dtype, device=dev).expand(bsz)

    if eps_sub is None:
        eps_sub_t = eps_sio2_sellmeier(wls_b).to(complex_dtype)
    else:
        eps_sub_t = torch.as_tensor(eps_sub, dtype=complex_dtype, device=dev).expand(bsz)

    P, Q, kx_g, ky_g, _, _ = build_layer_pq_matrices(
        eps_layers=eps_l,
        wavelengths_um=wls_b,
        kx0_norm=kx0_b,
        ky0_norm=ky0_b,
        period_x=spec.period_x,
        period_y=spec.period_y,
        max_order=spec.max_order,
        formulation=formulation,
        nx_layers=nxl,
        ny_layers=nyl,
        mm_fn=mm_fn,
        solve_fn=solve_fn,
    )

    ng = kx_g.shape[-1]
    n2 = 2 * ng
    y0 = torch.sqrt(1.0 + kx_g * kx_g + ky_g * ky_g).to(complex_dtype)  # (B, NG)

    d_layer = spec.thickness / float(nl)
    k0 = (2.0 * math.pi) / wls_b
    k0_dz = k0 * d_layer

    if not use_eig:
        if n_sub_doublings is None:
            # Estimate spectral bound of sqrt(PQ) cleanly using P_max, eps_max and k_par_max
            kpar_max = float(torch.sqrt(kx_g * kx_g + ky_g * ky_g).max().item())
            eps_max = float(eps_l.abs().max().item())
            norm_est = math.sqrt(eps_max + kpar_max * kpar_max)
            k0_dz_max = float(k0_dz.max().item()) * norm_est
            if propagator == "ps16":
                # Deg-16 PS has truncation ~1.4^34 / 34! < 1e-33, allowing d=0 at M=6, L=8, H=0.22 um
                n_sub_doublings = max(0, math.ceil(math.log2(max(1.0, k0_dz_max / 1.4))))
            else:
                # Tighten bound for vector P*Q operator so Horner P=8 truncation < 1e-16
                n_sub_doublings = max(1, math.ceil(math.log2(max(1.0, k0_dz_max / 0.35))))
        S_layers = _compute_layer_s_modefree(
            P,
            Q,
            k0_dz,
            y0,
            n_sub_doublings=n_sub_doublings,
            mm_fn=mm_fn,
            solve_fn=solve_fn,
            chunk_elems=chunk_elems,
            propagator=propagator,
        )
    else:
        S_layers = _compute_layer_s_eig(P, Q, k0_dz, y0, chunk_elems=chunk_elems)

    del P, Q
    S_slab = _redheffer_tree_reduce(S_layers, bsz=bsz, nl=nl, mm_fn=mm_fn, solve_fn=solve_fn, chunk_elems=chunk_elems)
    del S_layers

    # Outer stitching to uniform superstrate and substrate media
    S_top, V_sup, kz_sup = _interface_gap_to_medium_s(eps_sup_t, kx_g, ky_g, y0, "top", mm_fn, solve_fn)
    S_bot, V_sub, kz_sub = _interface_gap_to_medium_s(eps_sub_t, kx_g, ky_g, y0, "bottom", mm_fn, solve_fn)

    S_tmp = _redheffer_star_chunked(S_top, S_slab, mm_fn, solve_fn, chunk_elems=chunk_elems)
    S_tot = _redheffer_star_chunked(S_tmp, S_bot, mm_fn, solve_fn, chunk_elems=chunk_elems)
    s11, _, s21, _ = S_tot

    # Evaluate s and p illuminations at zeroth diffraction order (index 0) simultaneously via (B, 2N, 2)
    e_s_in, e_p_in = _sp_inplane_basis(kx_g[:, 0], ky_g[:, 0], kz_sup[:, 0], eps_sup_t)
    c_in = torch.zeros((bsz, n2, 2), dtype=complex_dtype, device=dev)
    c_in[:, 0, 0] = e_s_in[:, 0]
    c_in[:, ng, 0] = e_s_in[:, 1]
    c_in[:, 0, 1] = e_p_in[:, 0]
    c_in[:, ng, 1] = e_p_in[:, 1]

    c_t = mm_fn(s11, c_in)  # (B, 2NG, 2)
    c_r = mm_fn(s21, c_in)  # (B, 2NG, 2)

    # Exact total transmitted and reflected Poynting power
    h_in = torch.bmm(V_sup, c_in)
    h_t = torch.bmm(V_sub, c_t)
    h_r = -torch.bmm(V_sup, c_r)

    P_in_s = _compute_poynting_flux_total(c_in[..., 0], h_in[..., 0]).clamp(min=1e-18)
    P_in_p = _compute_poynting_flux_total(c_in[..., 1], h_in[..., 1]).clamp(min=1e-18)
    T_s = _compute_poynting_flux_total(c_t[..., 0], h_t[..., 0]) / P_in_s
    R_s = -_compute_poynting_flux_total(c_r[..., 0], h_r[..., 0]) / P_in_s
    T_p = _compute_poynting_flux_total(c_t[..., 1], h_t[..., 1]) / P_in_p
    R_p = -_compute_poynting_flux_total(c_r[..., 1], h_r[..., 1]) / P_in_p
    energy_err = torch.maximum((R_s + T_s - 1.0).abs(), (R_p + T_p - 1.0).abs())

    # Extract zeroth-order complex Jones matrices in (s, p) basis AND lab (x, y) E-basis
    e_s_out, _ = _sp_inplane_basis(kx_g[:, 0], ky_g[:, 0], kz_sub[:, 0], eps_sub_t)
    ex_t = c_t[:, 0, :]  # (B, 2) [for s_in, p_in]
    ey_t = c_t[:, ng, :]
    ex_r = c_r[:, 0, :]
    ey_r = c_r[:, ng, :]

    kpar = torch.sqrt(kx_g[:, 0] ** 2 + ky_g[:, 0] ** 2)
    is_norm = kpar < 1e-11
    kpar_s = torch.where(is_norm, torch.ones_like(kpar), kpar)
    ux = torch.where(is_norm, torch.ones_like(kpar), kx_g[:, 0] / kpar_s).to(complex_dtype)
    uy = torch.where(is_norm, torch.zeros_like(kpar), ky_g[:, 0] / kpar_s).to(complex_dtype)

    n_sub_c = torch.sqrt(eps_sub_t).to(complex_dtype)
    n_sup_c = torch.sqrt(eps_sup_t).to(complex_dtype)

    # Project outgoing order-0 [Ex, Ey] onto unit-amplitude s_hat and p_hat vectors
    t_s_col = e_s_out[:, 0:1] * ex_t + e_s_out[:, 1:2] * ey_t
    t_p_col = (n_sub_c[:, None] / kz_sub[:, 0:1]) * (ux[:, None] * ex_t + uy[:, None] * ey_t)
    r_s_col = e_s_in[:, 0:1] * ex_r + e_s_in[:, 1:2] * ey_r
    r_p_col = (n_sup_c[:, None] / kz_sup[:, 0:1]) * (ux[:, None] * ex_r + uy[:, None] * ey_r)

    flux_scale = torch.sqrt((kz_sub[:, 0].real / kz_sup[:, 0].real).clamp(min=0.0)).to(complex_dtype)
    J_t = flux_scale[:, None, None] * torch.stack([t_s_col, t_p_col], dim=1)  # rows: out s,p; cols: in s,p
    J_r = torch.stack([r_s_col, r_p_col], dim=1)

    # Transform to fixed laboratory (x, y) tangential basis via unitary (s, k_par) rotation
    # Note: e_x_hat = ux * k_par_hat - uy * s_hat; e_y_hat = uy * k_par_hat + ux * s_hat
    # Construct T_lab for 3D plane-wave vector field imaging (input [Ex_in, Ey_in]^T -> output [Ex_out, Ey_out]^T)
    R_sp_to_xy_out = torch.stack(
        [
            torch.stack([e_s_out[:, 0], ux], dim=-1),
            torch.stack([e_s_out[:, 1], uy], dim=-1),
        ],
        dim=1,
    )  # (B, 2, 2) maps [s, p_par] -> [x, y]
    R_xy_to_sp_in = R_sp_to_xy_out.transpose(-1, -2)  # orthonormal rows since sx=-uy, sy=ux, p_par=(ux,uy)
    T_lab = torch.bmm(R_sp_to_xy_out, torch.bmm(J_t, R_xy_to_sp_in))

    return Vector3DResult(
        J_t=J_t,
        J_r=J_r,
        T_lab=T_lab,
        R_s=R_s,
        T_s=T_s,
        R_p=R_p,
        T_p=T_p,
        energy_err=energy_err,
    )
