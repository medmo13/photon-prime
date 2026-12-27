"""Multi-layer sidewall-tapered differentiable RCWA solvers and 1D SSP parameterization.

Implements:
  * Degeneracy-safe differentiable Hermitian eigensolver (``safe_eigh``) preventing
    NaN gradients at exact symmetry-protected BIC degeneracies.
  * Uniform-reference (``y0``) Rumpf multi-layer slice S-matrices for ``eigh``,
    non-Hermitian ``eig`` (2D-scale baseline), and thin-slice ``modefree``
    (``cpu_f64``, ``gpu_f64``, ``gpu_f32``, ``gpu_ozaki_int8``, ``gpu_ozaki_fp16``).
  * Memory-bounded batched binary-tree Redheffer reduction across arbitrary layer
    counts ``L`` (depth ``ceil(log2(L))``).
  * Exact analytical multi-bar trapezoidal staircase geometry builder and
    differentiable 1D Subpixel-Smoothed Projection (SSP) with conic-filter
    threshold shifting for slanted-sidewall topology optimization.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import torch

from photon_prime.config import CANONICAL_GRATING, CanonicalGratingSpec
from photon_prime.gpu.rcwa_torch_gpu import (
    PrecisionMode,
    _cos_sinc_horner_batched,
    _diagonal_interface_s_batched,
    _get_backend_config,
    _redheffer_star_batched,
    _sqrt_radiation_branch_torch,
)

AnchorMode = Literal["top", "mid"]


class _SafeEighFn(torch.autograd.Function):
    """Hermitian eigendecomposition with Lorentzian-regularized degeneracy backward."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, eps: float = 1e-24) -> tuple[torch.Tensor, torch.Tensor]:
        evals, vecs = torch.linalg.eigh(a)
        ctx.save_for_backward(evals, vecs)
        ctx.eps = eps
        return evals, vecs

    @staticmethod
    def backward(ctx, grad_evals: torch.Tensor | None, grad_vecs: torch.Tensor | None):
        evals, vecs = ctx.saved_tensors
        eps = ctx.eps
        vecs_h = vecs.conj().transpose(-2, -1)

        inner = torch.zeros_like(vecs)
        if grad_evals is not None:
            inner = inner + torch.diag_embed(grad_evals.to(vecs.dtype))
        if grad_vecs is not None:
            # F[..., a, b] = (lambda_b - lambda_a) / ((lambda_b - lambda_a)^2 + eps)
            diff = evals.unsqueeze(-2) - evals.unsqueeze(-1)
            f_mat = diff / (diff * diff + eps)
            m_mat = torch.matmul(vecs_h, grad_vecs)
            k_mat = f_mat.to(vecs.dtype) * m_mat
            inner = inner + 0.5 * (k_mat + k_mat.conj().transpose(-2, -1))

        grad_a = torch.matmul(torch.matmul(vecs, inner), vecs_h)
        return grad_a, None


def safe_eigh(a: torch.Tensor, eps: float = 1e-24) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable ``torch.linalg.eigh`` safe at exact eigenvalue degeneracies."""
    if not torch.is_grad_enabled() or not a.requires_grad:
        return torch.linalg.eigh(a)
    return _SafeEighFn.apply(a, eps)


def _eps_toeplitz_layers(
    eps_layers_1d: torch.Tensor,
    max_order: int,
    complex_dtype: torch.dtype,
) -> torch.Tensor:
    """Convert ``(L, nx)`` real permittivity profiles into ``(L, N, N)`` Toeplitz matrices."""
    nx = eps_layers_1d.shape[-1]
    eps_hat = (torch.fft.fft(eps_layers_1d, dim=-1) / float(nx)).to(complex_dtype)
    orders = torch.arange(-max_order, max_order + 1, device=eps_layers_1d.device)
    idx = (orders[:, None] - orders[None, :]) % nx
    return eps_hat[:, idx]


def _edge_dilation_by_layer(
    theta_sw_deg: float,
    cd_bias_um: float,
    n_layers: int,
    thickness: float,
    anchor: AnchorMode,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Single-edge horizontal shift ``delta_l`` (um) at slice midpoints ``z_l``."""
    z_mid = (torch.arange(n_layers, device=device, dtype=dtype) + 0.5) * (thickness / n_layers)
    cot_theta = (
        0.0
        if abs(theta_sw_deg - 90.0) < 1e-12
        else 1.0 / math.tan(math.radians(theta_sw_deg))
    )
    if anchor == "top":
        return 0.5 * cd_bias_um + z_mid * cot_theta
    if anchor == "mid":
        return 0.5 * cd_bias_um + (z_mid - 0.5 * thickness) * cot_theta
    raise ValueError(f"Unsupported anchor={anchor!r}")


def build_multibar_trapezoid_eps_layers(
    bars: Sequence[tuple[float | torch.Tensor, float | torch.Tensor]],
    theta_sw_deg: float = 90.0,
    cd_bias_um: float = 0.0,
    n_layers: int = 16,
    anchor: AnchorMode = "top",
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    max_order: int = 24,
    nx: int | None = None,
    device: torch.device | str = "cuda",
    real_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact staircase ``(L, nx)`` and ``(L, N, N)`` Toeplitz permittivity for slanted bars."""
    dev = torch.device(device)
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    grid_nx = nx or spec.fmmax_nx
    x = (torch.arange(grid_nx, device=dev, dtype=real_dtype) + 0.5) * (spec.period_x / grid_nx)

    deltas = _edge_dilation_by_layer(
        theta_sw_deg=theta_sw_deg,
        cd_bias_um=cd_bias_um,
        n_layers=n_layers,
        thickness=spec.thickness,
        anchor=anchor,
        device=dev,
        dtype=real_dtype,
    )

    dx = spec.period_x / float(grid_nx)
    fill_layers = torch.zeros((n_layers, grid_nx), device=dev, dtype=real_dtype)
    for x_c, w_nom in bars:
        xc_t = (
            x_c.to(device=dev, dtype=real_dtype)  # type: ignore[union-attr]
            if isinstance(x_c, torch.Tensor)
            else torch.as_tensor(x_c, device=dev, dtype=real_dtype)
        )
        wn_t = (
            w_nom.to(device=dev, dtype=real_dtype)  # type: ignore[union-attr]
            if isinstance(w_nom, torch.Tensor)
            else torch.as_tensor(w_nom, device=dev, dtype=real_dtype)
        )
        w_l = wn_t + 2.0 * deltas  # (L,)
        dist = torch.remainder(x[None, :] - xc_t + 0.5 * spec.period_x, spec.period_x) - 0.5 * spec.period_x
        half_w = 0.5 * w_l.clamp(min=0.0, max=spec.period_x)[:, None]
        ov = (torch.minimum(dist + 0.5 * dx, half_w) - torch.maximum(dist - 0.5 * dx, -half_w)) / dx
        fill_layers = fill_layers + ov.clamp(0.0, 1.0)

    fill_layers = fill_layers.clamp(0.0, 1.0)
    eps_air = spec.n_air**2
    eps_si = spec.n_si**2
    eps_layers_1d = eps_air + (eps_si - eps_air) * fill_layers
    eps_toeplitz = _eps_toeplitz_layers(eps_layers_1d, max_order=max_order, complex_dtype=complex_dtype)
    return eps_layers_1d, eps_toeplitz


def build_trapezoid_dimer_eps_layers(
    w1: float | torch.Tensor,
    w2: float | torch.Tensor,
    theta_sw_deg: float = 90.0,
    cd_bias_um: float = 0.0,
    n_layers: int = 16,
    anchor: AnchorMode = "top",
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    max_order: int = 24,
    nx: int | None = None,
    device: torch.device | str = "cuda",
    real_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper building exact slanted trapezoidal canonical dimer layers."""
    bars = [
        (spec.x1_frac * spec.period_x, w1),
        (spec.x2_frac * spec.period_x, w2),
    ]
    return build_multibar_trapezoid_eps_layers(
        bars=bars,
        theta_sw_deg=theta_sw_deg,
        cd_bias_um=cd_bias_um,
        n_layers=n_layers,
        anchor=anchor,
        spec=spec,
        max_order=max_order,
        nx=nx,
        device=device,
        real_dtype=real_dtype,
    )


def conic_filter_1d_periodic(
    rho0: torch.Tensor,
    filter_radius_um: float,
    period_x: float,
) -> torch.Tensor:
    """Apply periodic 1D normalized triangular (conic) filter of radius ``R`` via FFT."""
    nx = rho0.shape[-1]
    dx = period_x / float(nx)
    idx = torch.arange(nx, device=rho0.device, dtype=rho0.dtype)
    r = torch.minimum(idx * dx, period_x - idx * dx)
    kernel = (1.0 - r / filter_radius_um).clamp(min=0.0)
    kernel = kernel / kernel.sum()
    return torch.fft.irfft(torch.fft.rfft(rho0) * torch.fft.rfft(kernel), n=nx)


def ssp_1d_slanted_layers(
    latent_u: torch.Tensor,
    theta_sw_deg: float = 90.0,
    cd_bias_um: float = 0.0,
    n_layers: int = 16,
    filter_radius_um: float = 0.065,
    anchor: AnchorMode = "top",
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    max_order: int = 24,
    ssp_pixel_width: float = 1.0,
    beta_pre: float = 1.0,
    beta_proj: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable 1D Subpixel-Smoothed Projection (SSP) with slanted sidewall extrusion.

    1. Projects ``rho0 = sigmoid(beta_pre * latent_u)`` through a periodic 1D conic
       filter of radius ``filter_radius_um`` to obtain ``rho_tilde``.
    2. Maps each slice midpoint's exact single-edge geometric dilation ``delta_l``
       to the analytic conic threshold ``eta_l = 0.5 - u + 0.5 * sign(u) * u^2``.
    3. When ``beta_proj is None``, applies C1-smooth subpixel-averaged projection
       (Hammond et al. SSP). During continuation stages, ``beta_proj`` provides
       smooth sigmoid projection gradients across all boundary pixels.

    Returns:
        ``(rho_tilde, eps_layers_1d, eps_toeplitz)``
    """
    real_dtype = latent_u.dtype
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    device = latent_u.device
    nx = latent_u.shape[-1]
    dx = spec.period_x / float(nx)

    rho0 = torch.sigmoid(beta_pre * latent_u)
    rho_tilde = conic_filter_1d_periodic(rho0, filter_radius_um=filter_radius_um, period_x=spec.period_x)

    deltas = _edge_dilation_by_layer(
        theta_sw_deg=theta_sw_deg,
        cd_bias_um=cd_bias_um,
        n_layers=n_layers,
        thickness=spec.thickness,
        anchor=anchor,
        device=device,
        dtype=real_dtype,
    )
    u_shift = (deltas / filter_radius_um).clamp(-0.94, 0.94)
    etas = (0.5 - u_shift + 0.5 * torch.sign(u_shift) * (u_shift**2)).clamp(0.02, 0.98)

    if beta_proj is not None:
        fill_layers = torch.sigmoid(beta_proj * (rho_tilde[None, :] - etas[:, None]))
    else:
        # Periodic central-difference slope |d rho_tilde / dx|
        grad_x = (torch.roll(rho_tilde, -1, dims=-1) - torch.roll(rho_tilde, 1, dims=-1)) / (2.0 * dx)
        g_floor = 0.02 / filter_radius_um
        g_eff = torch.sqrt(grad_x * grad_x + g_floor * g_floor)  # (nx,)

        # Signed distance to each layer's iso-contour in half-pixel units
        half_pix = 0.5 * ssp_pixel_width * dx
        dist = (rho_tilde[None, :] - etas[:, None]) / g_eff[None, :]
        u_ssp = (dist / half_pix).clamp(-1.0, 1.0)
        fill_layers = 0.5 + 0.75 * u_ssp - 0.25 * (u_ssp**3)

    eps_air = spec.n_air**2
    eps_si = spec.n_si**2
    eps_layers_1d = eps_air + (eps_si - eps_air) * fill_layers
    eps_toeplitz = _eps_toeplitz_layers(eps_layers_1d, max_order=max_order, complex_dtype=complex_dtype)
    return rho_tilde, eps_layers_1d, eps_toeplitz


def extract_bars_from_rho(
    rho_tilde: np.ndarray | torch.Tensor,
    eta: float = 0.5,
    period_x: float = 0.90,
) -> dict[str, object]:
    """Extract exact subpixel-interpolated periodic silicon bars ``[(x_center, width), ...]``."""
    rho = (
        rho_tilde.detach().cpu().numpy()
        if isinstance(rho_tilde, torch.Tensor)
        else np.asarray(rho_tilde, dtype=np.float64)
    )
    nx = len(rho)
    dx = period_x / float(nx)
    x = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    val = rho - eta

    if np.all(val >= 0.0):
        return {"bars": [(0.5 * period_x, period_x)], "min_bar_um": period_x, "min_gap_um": 0.0}
    if np.all(val < 0.0):
        return {"bars": [], "min_bar_um": 0.0, "min_gap_um": period_x}

    crossings: list[tuple[float, int]] = []  # (x_pos, +1 rising / -1 falling)
    for i in range(nx):
        j = (i + 1) % nx
        v0, v1 = val[i], val[j]
        if (v0 < 0.0 and v1 >= 0.0) or (v0 >= 0.0 and v1 < 0.0):
            frac = float(-v0 / (v1 - v0)) if abs(v1 - v0) > 1e-15 else 0.5
            x_cross = (x[i] + frac * dx) % period_x
            kind = 1 if v1 >= 0.0 else -1
            crossings.append((x_cross, kind))

    crossings.sort(key=lambda item: item[0])
    first_rise = next((k for k, (_, sgn) in enumerate(crossings) if sgn == 1), 0)
    crossings = crossings[first_rise:] + crossings[:first_rise]

    bars: list[tuple[float, float]] = []
    gaps: list[float] = []
    n_c = len(crossings)
    for k in range(0, n_c - 1, 2):
        x_lo, s_lo = crossings[k]
        x_hi, s_hi = crossings[k + 1]
        if s_lo != 1 or s_hi != -1:
            continue
        width = (x_hi - x_lo) % period_x
        x_center = (x_lo + 0.5 * width) % period_x
        bars.append((float(x_center), float(width)))

        x_next_lo = crossings[(k + 2) % n_c][0]
        gap = (x_next_lo - x_hi) % period_x
        gaps.append(float(gap))

    min_bar = min((w for _, w in bars), default=0.0)
    min_gap = min(gaps, default=period_x)
    return {
        "bars": bars,
        "min_bar_um": float(min_bar),
        "min_gap_um": float(min_gap),
    }


def _slice_s_from_eig_chunked(
    eps_layers: torch.Tensor | None,
    kx_norm: torch.Tensor,
    y0: torch.Tensor,
    k0_d: torch.Tensor,
    hermitian: bool = True,
    chunk_elems: int = 450_000,
    a_flat_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute uniform-reference ``y0`` Rumpf slice S-matrices in memory-safe chunks."""
    bsz, n_harm = kx_norm.shape
    if eps_layers is not None:
        n_layers = eps_layers.shape[0]
        complex_dtype = eps_layers.dtype
        device = eps_layers.device
    else:
        assert a_flat_override is not None
        complex_dtype = a_flat_override.dtype
        device = a_flat_override.device
        n_layers = a_flat_override.shape[0] // bsz

    m_tot = bsz * n_layers
    chunk = max(1, chunk_elems // max(1, n_harm * n_harm))
    diag_kx = (kx_norm**2).to(complex_dtype)

    s11_list: list[torch.Tensor] = []
    s21_list: list[torch.Tensor] = []
    eye_1 = torch.eye(n_harm, dtype=complex_dtype, device=device).unsqueeze(0)

    for start in range(0, m_tot, chunk):
        end = min(start + chunk, m_tot)
        idx = torch.arange(start, end, device=device)
        b_idx = torch.div(idx, n_layers, rounding_mode="floor")
        l_idx = idx - b_idx * n_layers

        if eps_layers is not None:
            a_c = eps_layers[l_idx] - torch.diag_embed(diag_kx[b_idx])
        else:
            assert a_flat_override is not None
            a_c = a_flat_override[start:end]

        y0_c = y0[b_idx]
        k0d_c = k0_d[b_idx]
        cm = end - start

        if hermitian:
            evals, W = safe_eigh(a_c)
        else:
            evals, W = torch.linalg.eig(a_c)
        del a_c

        q = _sqrt_radiation_branch_torch(evals, complex_dtype)
        phi = torch.exp(1.0j * q * k0d_c[:, None])  # |phi| <= 1

        V = W * q[:, None, :]
        y0_inv_V = (1.0 / y0_c)[:, :, None] * V
        P = 0.5 * (W + y0_inv_V)
        Q = 0.5 * (W - y0_inv_V)
        del V, y0_inv_V

        eye_c = eye_1.expand(cm, n_harm, n_harm)
        gp = torch.linalg.solve(P, torch.cat([Q, eye_c], dim=-1))
        G = gp[..., :n_harm]
        P_inv = gp[..., n_harm:]

        F = G * phi[:, None, :]
        c_plus = torch.linalg.solve(eye_c - torch.matmul(F, F), P_inv)
        P_phi = P * phi[:, None, :]

        s11 = torch.matmul(P_phi - torch.matmul(Q, F), c_plus)
        s21 = torch.matmul(Q - torch.matmul(P_phi, F), c_plus)
        s11_list.append(s11)
        s21_list.append(s21)
        del evals, W, q, phi, P, Q, gp, G, P_inv, F, c_plus, P_phi, idx, b_idx, l_idx

    S11 = torch.cat(s11_list, dim=0)
    S21 = torch.cat(s21_list, dim=0)
    return S11, S21, S21, S11


def _slice_s_from_modefree_chunked(
    eps_layers: torch.Tensor | None,
    kx_norm: torch.Tensor,
    y0: torch.Tensor,
    k0_d: torch.Tensor,
    n_sub_doublings: int,
    mm_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    solve_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    poly_degree: int = 8,
    chunk_elems: int = 1_000_000,
    a_flat_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute thin-slice Mode-Free S-matrices in memory-safe chunks without full ``A``."""
    bsz, n_harm = kx_norm.shape
    if eps_layers is not None:
        n_layers = eps_layers.shape[0]
        complex_dtype = eps_layers.dtype
        device = eps_layers.device
    else:
        assert a_flat_override is not None
        complex_dtype = a_flat_override.dtype
        device = a_flat_override.device
        n_layers = a_flat_override.shape[0] // bsz

    m_tot = bsz * n_layers
    chunk = max(1, chunk_elems // max(1, n_harm * n_harm))
    diag_kx = (kx_norm**2).to(complex_dtype)

    s11_l, s12_l, s21_l, s22_l = [], [], [], []
    scale_sub = 1.0 / float(2**n_sub_doublings)

    for start in range(0, m_tot, chunk):
        end = min(start + chunk, m_tot)
        idx = torch.arange(start, end, device=device)
        b_idx = torch.div(idx, n_layers, rounding_mode="floor")
        l_idx = idx - b_idx * n_layers

        if eps_layers is not None:
            a_c = eps_layers[l_idx] - torch.diag_embed(diag_kx[b_idx])
        else:
            assert a_flat_override is not None
            a_c = a_flat_override[start:end]

        y0_c = y0[b_idx]
        k0_dz = k0_d[b_idx] * scale_sub
        cm = end - start

        X = ((k0_dz**2)[:, None, None].to(complex_dtype)) * a_c
        C, S = _cos_sinc_horner_batched(X, mm_fn=mm_fn, poly_degree=poly_degree)
        del X
        ik0_dz = 1.0j * k0_dz[:, None, None].to(complex_dtype)
        B = ik0_dz * S
        D = ik0_dz * mm_fn(a_c, S)
        del S, a_c

        y0_row = y0_c[:, None, :]
        inv_y0_col = (1.0 / y0_c)[:, :, None]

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

        eye_c = torch.eye(n_harm, dtype=complex_dtype, device=device).unsqueeze(0).expand(cm, n_harm, n_harm)
        sol_w = solve_fn(W22, torch.cat([-W21, eye_c], dim=-1))
        s21 = sol_w[..., :n_harm].clone()
        s22 = sol_w[..., n_harm:].clone()
        w12_s = mm_fn(W12, sol_w)
        s11 = W11 + w12_s[..., :n_harm]
        s12 = w12_s[..., n_harm:].clone()
        del W11, W12, W21, W22, sol_w, w12_s, eye_c

        s_chunk = (s11, s12, s21, s22)
        for _ in range(n_sub_doublings):
            s_chunk = _redheffer_star_batched(s_chunk, s_chunk, mm_fn=mm_fn, solve_fn=solve_fn)

        s11_l.append(s_chunk[0])
        s12_l.append(s_chunk[1])
        s21_l.append(s_chunk[2])
        s22_l.append(s_chunk[3])
        del idx, b_idx, l_idx

    return (
        torch.cat(s11_l, dim=0),
        torch.cat(s12_l, dim=0),
        torch.cat(s21_l, dim=0),
        torch.cat(s22_l, dim=0),
    )


def _redheffer_star_chunked(
    Sa: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Sb: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    mm_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    solve_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    chunk_elems: int = 1_200_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked batched Redheffer star product keeping GPU VRAM bounded."""
    m_tot, n, _ = Sa[0].shape
    chunk = max(1, chunk_elems // max(1, n * n))
    if m_tot <= chunk:
        return _redheffer_star_batched(Sa, Sb, mm_fn=mm_fn, solve_fn=solve_fn)

    o11, o12, o21, o22 = [], [], [], []
    for start in range(0, m_tot, chunk):
        end = min(start + chunk, m_tot)
        sa_c = (Sa[0][start:end], Sa[1][start:end], Sa[2][start:end], Sa[3][start:end])
        sb_c = (Sb[0][start:end], Sb[1][start:end], Sb[2][start:end], Sb[3][start:end])
        sp = _redheffer_star_batched(sa_c, sb_c, mm_fn=mm_fn, solve_fn=solve_fn)
        o11.append(sp[0])
        o12.append(sp[1])
        o21.append(sp[2])
        o22.append(sp[3])
    return (
        torch.cat(o11, dim=0),
        torch.cat(o12, dim=0),
        torch.cat(o21, dim=0),
        torch.cat(o22, dim=0),
    )


def _redheffer_tree_reduce(
    S_layers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    bsz: int,
    n_layers: int,
    mm_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    solve_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    chunk_elems: int = 1_200_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce ``(B*L, N, N)`` slice S-matrices to ``(B, N, N)`` via binary tree."""
    n = S_layers[0].shape[-1]
    cur: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] = (
        S_layers[0].reshape(bsz, n_layers, n, n),
        S_layers[1].reshape(bsz, n_layers, n, n),
        S_layers[2].reshape(bsz, n_layers, n, n),
        S_layers[3].reshape(bsz, n_layers, n, n),
    )
    cur_l = n_layers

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
        sp = _redheffer_star_chunked(sa, sb, mm_fn=mm_fn, solve_fn=solve_fn, chunk_elems=chunk_elems)
        sp_4d: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] = (
            sp[0].reshape(bsz, n_pairs, n, n),
            sp[1].reshape(bsz, n_pairs, n, n),
            sp[2].reshape(bsz, n_pairs, n, n),
            sp[3].reshape(bsz, n_pairs, n, n),
        )
        if cur_l % 2 == 1:
            cur = (
                torch.cat([sp_4d[0], cur[0][:, -1:]], dim=1),
                torch.cat([sp_4d[1], cur[1][:, -1:]], dim=1),
                torch.cat([sp_4d[2], cur[2][:, -1:]], dim=1),
                torch.cat([sp_4d[3], cur[3][:, -1:]], dim=1),
            )
        else:
            cur = sp_4d
        cur_l = cur[0].shape[1]

    return cur[0].squeeze(1), cur[1].squeeze(1), cur[2].squeeze(1), cur[3].squeeze(1)


def _stitch_and_extract_complex_rt0(
    S_slab: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    kx_norm: torch.Tensor,
    y0: torch.Tensor,
    n_air: float,
    n_sub: float,
    center_idx: int,
    mm_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    solve_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attach air/substrate half-spaces and extract ``(r0, t0, R_tot, T_tot)``."""
    real_dtype = kx_norm.dtype
    complex_dtype = S_slab[0].dtype
    device = kx_norm.device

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
    R_tot = torch.sum(q_air.real * (b1.abs() ** 2), dim=-1) / re_q0
    T_tot = torch.sum(q_sub.real * (a2.abs() ** 2), dim=-1) / re_q0
    r0 = b1[:, center_idx]
    t0 = a2[:, center_idx] * torch.sqrt((q_sub[:, center_idx].real / re_q0).clamp(min=0.0))
    return r0, t0, R_tot, T_tot


def _stitch_and_extract_rt(
    S_slab: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    kx_norm: torch.Tensor,
    y0: torch.Tensor,
    n_air: float,
    n_sub: float,
    center_idx: int,
    mm_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    solve_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attach air/substrate uniform half-spaces and extract total ``(R, T)``."""
    _r0, _t0, R_tot, T_tot = _stitch_and_extract_complex_rt0(
        S_slab, kx_norm, y0, n_air, n_sub, center_idx, mm_fn, solve_fn
    )
    return R_tot, T_tot


def _build_multilayer_wave_kinematics(
    wavelengths: np.ndarray | torch.Tensor,
    max_order: int,
    spec: CanonicalGratingSpec,
    polar_angle_rad: float,
    device: torch.device,
    real_dtype: torch.dtype,
    complex_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(k0 (B,), kx_norm (B, N), y0 (B, N))``."""
    wl_t = (
        wavelengths.to(device=device, dtype=real_dtype)
        if isinstance(wavelengths, torch.Tensor)
        else torch.as_tensor(wavelengths, dtype=real_dtype, device=device)
    )
    orders = torch.arange(-max_order, max_order + 1, dtype=real_dtype, device=device)
    two_pi = 2.0 * math.pi
    k0 = two_pi / wl_t
    kx0 = k0 * (spec.n_air * math.sin(polar_angle_rad))
    kx = kx0[:, None] + orders[None, :] * (two_pi / spec.period_x)
    kx_norm = kx / k0[:, None]
    y0 = torch.sqrt(1.0 + kx_norm**2).to(complex_dtype)
    return k0, kx_norm, y0


def solve_multilayer_eigh(
    eps_toeplitz_layers: torch.Tensor,
    wavelengths: np.ndarray | torch.Tensor,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    polar_angle_rad: float = 0.0,
    chunk_elems: int = 450_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve multi-layer 1D TE grating ``(R, T)`` via batched ``safe_eigh`` + Redheffer tree."""
    n_layers, n_harm, _ = eps_toeplitz_layers.shape
    max_order = (n_harm - 1) // 2
    complex_dtype = eps_toeplitz_layers.dtype
    real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32
    device = eps_toeplitz_layers.device

    k0, kx_norm, y0 = _build_multilayer_wave_kinematics(
        wavelengths, max_order, spec, polar_angle_rad, device, real_dtype, complex_dtype
    )
    bsz = k0.shape[0]
    d_layer = spec.thickness / float(n_layers)
    k0_d = k0 * d_layer

    S_layers = _slice_s_from_eig_chunked(
        eps_toeplitz_layers, kx_norm, y0, k0_d, hermitian=True, chunk_elems=chunk_elems
    )
    S_slab = _redheffer_tree_reduce(
        S_layers,
        bsz=bsz,
        n_layers=n_layers,
        mm_fn=torch.matmul,
        solve_fn=torch.linalg.solve,
        chunk_elems=1_000_000,
    )
    del S_layers
    return _stitch_and_extract_rt(
        S_slab, kx_norm, y0, spec.n_air, spec.n_sub, max_order, torch.matmul, torch.linalg.solve
    )


def solve_multilayer_eigh_batched_corners(
    eps_c_l_n_n: torch.Tensor,
    wavelengths: np.ndarray | torch.Tensor,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    polar_angle_rad: float = 0.0,
    chunk_elems: int = 500_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve ``C`` process corners ``(C, L, N, N)`` across ``B`` wavelengths in one batched pass."""
    n_corners, n_layers, n_harm, _ = eps_c_l_n_n.shape
    max_order = (n_harm - 1) // 2
    complex_dtype = eps_c_l_n_n.dtype
    real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32
    device = eps_c_l_n_n.device

    k0, kx_norm, y0 = _build_multilayer_wave_kinematics(
        wavelengths, max_order, spec, polar_angle_rad, device, real_dtype, complex_dtype
    )
    bsz = k0.shape[0]
    d_layer = spec.thickness / float(n_layers)
    diag_kx = (kx_norm**2).to(complex_dtype)

    # Flatten (C, B, L) -> C*B*L chunks lazily without pre-allocating A_flat
    m_tot = n_corners * bsz * n_layers
    chunk = max(1, chunk_elems // max(1, n_harm * n_harm))
    eye_1 = torch.eye(n_harm, dtype=complex_dtype, device=device).unsqueeze(0)
    k0_d = k0 * d_layer

    s11_list: list[torch.Tensor] = []
    s21_list: list[torch.Tensor] = []
    for start in range(0, m_tot, chunk):
        end = min(start + chunk, m_tot)
        idx = torch.arange(start, end, device=device)
        bl = bsz * n_layers
        c_idx = torch.div(idx, bl, rounding_mode="floor")
        rem = idx - c_idx * bl
        b_idx = torch.div(rem, n_layers, rounding_mode="floor")
        l_idx = rem - b_idx * n_layers

        a_c = eps_c_l_n_n[c_idx, l_idx] - torch.diag_embed(diag_kx[b_idx])
        y0_c = y0[b_idx]
        k0d_c = k0_d[b_idx]
        cm = end - start

        evals, W = safe_eigh(a_c)
        del a_c
        q = _sqrt_radiation_branch_torch(evals, complex_dtype)
        phi = torch.exp(1.0j * q * k0d_c[:, None])
        V = W * q[:, None, :]
        y0_inv_V = (1.0 / y0_c)[:, :, None] * V
        P = 0.5 * (W + y0_inv_V)
        Q = 0.5 * (W - y0_inv_V)
        del V, y0_inv_V

        eye_c = eye_1.expand(cm, n_harm, n_harm)
        gp = torch.linalg.solve(P, torch.cat([Q, eye_c], dim=-1))
        G = gp[..., :n_harm]
        P_inv = gp[..., n_harm:]
        F = G * phi[:, None, :]
        c_plus = torch.linalg.solve(eye_c - torch.matmul(F, F), P_inv)
        P_phi = P * phi[:, None, :]

        s11_list.append(torch.matmul(P_phi - torch.matmul(Q, F), c_plus))
        s21_list.append(torch.matmul(Q - torch.matmul(P_phi, F), c_plus))
        del idx, c_idx, rem, b_idx, l_idx, evals, W, q, phi, P, Q, gp, G, P_inv, F, c_plus, P_phi

    S11 = torch.cat(s11_list, dim=0)
    S21 = torch.cat(s21_list, dim=0)
    S_layers = (S11, S21, S21, S11)
    S_slab = _redheffer_tree_reduce(
        S_layers,
        bsz=n_corners * bsz,
        n_layers=n_layers,
        mm_fn=torch.matmul,
        solve_fn=torch.linalg.solve,
        chunk_elems=1_000_000,
    )
    del S_layers
    kx_cb = kx_norm[None, :, :].expand(n_corners, bsz, n_harm).reshape(n_corners * bsz, n_harm)
    y0_cb = y0[None, :, :].expand(n_corners, bsz, n_harm).reshape(n_corners * bsz, n_harm)
    R_flat, T_flat = _stitch_and_extract_rt(
        S_slab, kx_cb, y0_cb, spec.n_air, spec.n_sub, max_order, torch.matmul, torch.linalg.solve
    )
    return R_flat.reshape(n_corners, bsz), T_flat.reshape(n_corners, bsz)


def solve_multilayer_modefree(
    eps_toeplitz_layers: torch.Tensor,
    wavelengths: np.ndarray | torch.Tensor,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    polar_angle_rad: float = 0.0,
    mode: PrecisionMode = "gpu_ozaki_int8",
    num_slices: int = 8,
    num_refine: int = 3,
    n_sub_doublings: int | None = None,
    chunk_elems: int = 1_000_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve multi-layer 1D TE grating ``(R, T)`` via thin-slice Mode-Free + Redheffer tree."""
    device, real_dtype, complex_dtype, mm_fn, solve_fn = _get_backend_config(
        mode, num_slices=num_slices, num_refine=num_refine
    )
    eps_t = eps_toeplitz_layers.to(device=device, dtype=complex_dtype)
    n_layers, n_harm, _ = eps_t.shape
    max_order = (n_harm - 1) // 2

    k0, kx_norm, y0 = _build_multilayer_wave_kinematics(
        wavelengths, max_order, spec, polar_angle_rad, device, real_dtype, complex_dtype
    )
    bsz = k0.shape[0]
    d_layer = spec.thickness / float(n_layers)

    if n_sub_doublings is None:
        wl_min = float((2.0 * math.pi / k0.max()).item())
        norm_est = math.sqrt(spec.n_si**2 + (max_order * wl_min / spec.period_x) ** 2)
        k0_d_norm = (2.0 * math.pi / wl_min) * d_layer * norm_est
        n_sub_doublings = max(0, math.ceil(math.log2(max(1.0, k0_d_norm / math.sqrt(0.25)))))

    k0_d = k0 * d_layer
    S_layers = _slice_s_from_modefree_chunked(
        eps_t,
        kx_norm,
        y0,
        k0_d,
        n_sub_doublings=n_sub_doublings,
        mm_fn=mm_fn,
        solve_fn=solve_fn,
        chunk_elems=chunk_elems,
    )
    S_slab = _redheffer_tree_reduce(
        S_layers, bsz=bsz, n_layers=n_layers, mm_fn=mm_fn, solve_fn=solve_fn, chunk_elems=chunk_elems
    )
    del S_layers
    return _stitch_and_extract_rt(
        S_slab, kx_norm, y0, spec.n_air, spec.n_sub, max_order, mm_fn, solve_fn
    )


def _build_multilayer_angle_kinematics(
    wl_um: float,
    sin_thetas: np.ndarray | torch.Tensor,
    max_order: int,
    spec: CanonicalGratingSpec,
    device: torch.device,
    real_dtype: torch.dtype,
    complex_dtype: torch.dtype,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Return ``(k0_scalar, kx_norm (NA, N), y0 (NA, N))`` across incidence angles."""
    st = (
        sin_thetas.to(device=device, dtype=real_dtype)
        if isinstance(sin_thetas, torch.Tensor)
        else torch.as_tensor(sin_thetas, dtype=real_dtype, device=device)
    )
    orders = torch.arange(-max_order, max_order + 1, dtype=real_dtype, device=device)
    k0 = (2.0 * math.pi) / float(wl_um)
    kx_norm = float(spec.n_air) * st[:, None] + orders[None, :] * (float(wl_um) / float(spec.period_x))
    y0 = torch.sqrt(1.0 + kx_norm**2).to(complex_dtype)
    return k0, kx_norm, y0


def solve_multilayer_t0_angles(
    eps_toeplitz_layers: torch.Tensor,
    wl_um: float,
    sin_thetas: np.ndarray | torch.Tensor,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    chunk_elems: int = 450_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve complex zeroth-order angular transfer ``(r0, t0, R_tot, T_tot)`` via ``safe_eigh``."""
    n_layers, n_harm, _ = eps_toeplitz_layers.shape
    max_order = (n_harm - 1) // 2
    complex_dtype = eps_toeplitz_layers.dtype
    real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32
    device = eps_toeplitz_layers.device

    k0, kx_norm, y0 = _build_multilayer_angle_kinematics(
        wl_um, sin_thetas, max_order, spec, device, real_dtype, complex_dtype
    )
    bsz = kx_norm.shape[0]
    k0_d = torch.full((bsz,), k0 * (spec.thickness / float(n_layers)), dtype=real_dtype, device=device)

    S_layers = _slice_s_from_eig_chunked(
        eps_toeplitz_layers, kx_norm, y0, k0_d, hermitian=True, chunk_elems=chunk_elems
    )
    S_slab = _redheffer_tree_reduce(
        S_layers,
        bsz=bsz,
        n_layers=n_layers,
        mm_fn=torch.matmul,
        solve_fn=torch.linalg.solve,
        chunk_elems=max(chunk_elems, 1_000_000),
    )
    del S_layers
    return _stitch_and_extract_complex_rt0(
        S_slab, kx_norm, y0, spec.n_air, spec.n_sub, max_order, torch.matmul, torch.linalg.solve
    )


def solve_multilayer_t0_angles_batched_corners(
    eps_c_l_n_n: torch.Tensor,
    wl_um: float,
    sin_thetas: np.ndarray | torch.Tensor,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    chunk_elems: int = 500_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate ``(r0, t0, R_tot, T_tot)`` of shape ``(C, NA)`` over ``C`` process corners."""
    n_corners = eps_c_l_n_n.shape[0]
    r0_l, t0_l, R_l, T_l = [], [], [], []
    for c in range(n_corners):
        r0_c, t0_c, R_c, T_c = solve_multilayer_t0_angles(
            eps_c_l_n_n[c],
            wl_um=wl_um,
            sin_thetas=sin_thetas,
            spec=spec,
            chunk_elems=chunk_elems,
        )
        r0_l.append(r0_c)
        t0_l.append(t0_c)
        R_l.append(R_c)
        T_l.append(T_c)
    return (
        torch.stack(r0_l, dim=0),
        torch.stack(t0_l, dim=0),
        torch.stack(R_l, dim=0),
        torch.stack(T_l, dim=0),
    )


def solve_multilayer_t0_angles_modefree(
    eps_toeplitz_layers: torch.Tensor,
    wl_um: float,
    sin_thetas: np.ndarray | torch.Tensor,
    spec: CanonicalGratingSpec = CANONICAL_GRATING,
    mode: PrecisionMode = "gpu_ozaki_int8",
    num_slices: int = 8,
    num_refine: int = 3,
    n_sub_doublings: int | None = None,
    chunk_elems: int = 1_000_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve complex angular transfer ``(r0, t0, R_tot, T_tot)`` via Mode-Free / Ozaki RCWA."""
    device, real_dtype, complex_dtype, mm_fn, solve_fn = _get_backend_config(
        mode, num_slices=num_slices, num_refine=num_refine
    )
    eps_t = eps_toeplitz_layers.to(device=device, dtype=complex_dtype)
    n_layers, n_harm, _ = eps_t.shape
    max_order = (n_harm - 1) // 2

    k0, kx_norm, y0 = _build_multilayer_angle_kinematics(
        wl_um, sin_thetas, max_order, spec, device, real_dtype, complex_dtype
    )
    bsz = kx_norm.shape[0]
    d_layer = spec.thickness / float(n_layers)

    if n_sub_doublings is None:
        kx_max = float(kx_norm.abs().max().item())
        norm_est = math.sqrt(spec.n_si**2 + kx_max**2)
        k0_d_norm = k0 * d_layer * norm_est
        n_sub_doublings = max(0, math.ceil(math.log2(max(1.0, k0_d_norm / math.sqrt(0.25)))))

    k0_d = torch.full((bsz,), k0 * d_layer, dtype=real_dtype, device=device)
    S_layers = _slice_s_from_modefree_chunked(
        eps_t,
        kx_norm,
        y0,
        k0_d,
        n_sub_doublings=n_sub_doublings,
        mm_fn=mm_fn,
        solve_fn=solve_fn,
        chunk_elems=chunk_elems,
    )
    S_slab = _redheffer_tree_reduce(
        S_layers, bsz=bsz, n_layers=n_layers, mm_fn=mm_fn, solve_fn=solve_fn, chunk_elems=chunk_elems
    )
    del S_layers
    return _stitch_and_extract_complex_rt0(
        S_slab, kx_norm, y0, spec.n_air, spec.n_sub, max_order, mm_fn, solve_fn
    )


def make_synthetic_2d_multilayer_inputs(
    batch_size: int,
    n_layers: int,
    n_dim: int,
    device: torch.device,
    real_dtype: torch.dtype,
    complex_dtype: torch.dtype,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct ``L``-layer 2D-scale passive tapered stack ``(eps_layers, kx_norm, k0, y0)``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.arange(n_dim, dtype=torch.float64)
    diff = (idx[:, None] - idx[None, :]).abs()
    decay = torch.exp(-0.25 * diff)

    base_r = torch.randn((n_dim, n_dim), generator=gen, dtype=torch.float64) * 0.14
    base_i = torch.randn((n_dim, n_dim), generator=gen, dtype=torch.float64) * 0.09
    slope_r = torch.randn((n_dim, n_dim), generator=gen, dtype=torch.float64) * 0.08
    eye = torch.eye(n_dim, dtype=torch.float64)

    eps_list = []
    for l_idx in range(n_layers):
        frac = (l_idx + 0.5) / float(n_layers)
        delta_r = base_r + frac * slope_r
        re_m = (5.0 + 1.5 * frac) * eye + 0.5 * (delta_r + delta_r.T) * decay
        im_m = 0.5 * (base_i - base_i.T) * decay
        eps_list.append(torch.complex(re_m, im_m))
    eps_layers = torch.stack(eps_list, dim=0).to(device=device, dtype=complex_dtype)

    wl = torch.linspace(1.30, 1.35, batch_size, dtype=real_dtype, device=device)
    k0 = (2.0 * math.pi) / wl
    half = (n_dim - 1) / 2.0
    m_vals = (torch.arange(n_dim, dtype=real_dtype, device=device) - half) / max(1.0, math.sqrt(n_dim))
    kx_norm = m_vals[None, :] * (wl[:, None] / 0.90)
    y0 = torch.sqrt(1.0 + kx_norm**2).to(complex_dtype)

    return eps_layers, kx_norm, k0, y0


def solve_multilayer_synthetic_2d(
    eps_layers: torch.Tensor,
    kx_norm: torch.Tensor,
    k0: torch.Tensor,
    y0: torch.Tensor,
    thickness: float = 0.25,
    solver: Literal["eigh", "eig", "modefree"] = "modefree",
    mode: PrecisionMode = "gpu_ozaki_int8",
    num_slices: int = 8,
    num_refine: int = 3,
    n_sub_doublings: int | None = None,
    chunk_elems: int = 1_000_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Benchmark ``L``-layer 2D-scale stack across ``eigh``, non-Hermitian ``eig``, and ``modefree``."""
    bsz = k0.shape[0]
    n_layers, n_dim, _ = eps_layers.shape
    d_layer = thickness / float(n_layers)
    center_idx = n_dim // 2
    k0_d = k0 * d_layer

    if solver in ("eigh", "eig"):
        S_layers = _slice_s_from_eig_chunked(
            eps_layers,
            kx_norm,
            y0,
            k0_d,
            hermitian=(solver == "eigh"),
            chunk_elems=min(chunk_elems, 450_000),
        )
        S_slab = _redheffer_tree_reduce(
            S_layers,
            bsz=bsz,
            n_layers=n_layers,
            mm_fn=torch.matmul,
            solve_fn=torch.linalg.solve,
            chunk_elems=chunk_elems,
        )
        del S_layers
        return _stitch_and_extract_rt(
            S_slab, kx_norm, y0, 1.0, 1.45, center_idx, torch.matmul, torch.linalg.solve
        )

    if solver == "modefree":
        _, _, _, mm_fn, solve_fn = _get_backend_config(
            mode, num_slices=num_slices, num_refine=num_refine
        )
        if n_sub_doublings is None:
            row_sum = float(eps_layers.abs().sum(dim=-1).max().item()) + float((kx_norm**2).max().item())
            k0_d_norm = float(k0.max().item()) * d_layer * math.sqrt(max(1.0, row_sum))
            n_sub_doublings = max(0, math.ceil(math.log2(max(1.0, k0_d_norm / math.sqrt(0.25)))))
        S_layers = _slice_s_from_modefree_chunked(
            eps_layers,
            kx_norm,
            y0,
            k0_d,
            n_sub_doublings=n_sub_doublings,
            mm_fn=mm_fn,
            solve_fn=solve_fn,
            chunk_elems=chunk_elems,
        )
        S_slab = _redheffer_tree_reduce(
            S_layers, bsz=bsz, n_layers=n_layers, mm_fn=mm_fn, solve_fn=solve_fn, chunk_elems=chunk_elems
        )
        del S_layers
        return _stitch_and_extract_rt(
            S_slab, kx_norm, y0, 1.0, 1.45, center_idx, mm_fn, solve_fn
        )

    raise ValueError(f"Unsupported solver={solver!r}")
