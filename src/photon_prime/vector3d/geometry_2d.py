"""2D C4v slanted-sidewall subpixel-smoothed projection (SSP) & analytic 3D unit cells."""

from __future__ import annotations

import math
from typing import Literal

import torch

from photon_prime.vector3d.materials import eps_si_sellmeier
from photon_prime.vector3d.rcwa_3d import Metasurface3DSpec

AnchorMode = Literal["top", "mid"]


def edge_dilation_by_layer(
    theta_sw_deg: float,
    cd_bias_um: float,
    n_layers: int,
    thickness: float,
    anchor: AnchorMode = "top",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Single-edge lateral dilation (um) at each slice midpoint for slanted sidewalls."""
    z_mids = (torch.arange(n_layers, device=device, dtype=dtype) + 0.5) * (thickness / float(n_layers))
    z_ref = 0.0 if anchor == "top" else 0.5 * thickness
    cot_sw = 0.0 if abs(theta_sw_deg - 90.0) < 1e-8 else 1.0 / math.tan(math.radians(theta_sw_deg))
    return 0.5 * cd_bias_um + (z_mids - z_ref) * cot_sw


def exact_2d_conic_eta(u: torch.Tensor) -> torch.Tensor:
    """Closed-form threshold mapping ``eta_2D(u)`` for a radial 2D conic filter.

    Exact cumulative radial integral across a flat half-plane step shifted by ``u = delta / R``
    for ``u in [-1, 1]``:
      eta_2D(u) = 1/2 - (1/pi) * [ 2*u*sqrt(1-u^2) + arcsin(u) - u^3 * ln((1+sqrt(1-u^2))/|u|) ].
    """
    u_c = u.clamp(-0.999999, 0.999999)
    abs_u = u_c.abs().clamp(min=1e-12)
    root = torch.sqrt((1.0 - u_c * u_c).clamp(min=0.0))
    log_term = (u_c**3) * torch.log((1.0 + root) / abs_u)
    eta = 0.5 - (1.0 / math.pi) * (2.0 * u_c * root + torch.arcsin(u_c) - log_term)
    return eta.clamp(0.0, 1.0)


def symmetrize_c4v(u: torch.Tensor) -> torch.Tensor:
    """Enforce exact 8-fold dihedral ``C4v`` square-lattice symmetry on a 2D latent field."""
    u_r0 = u
    u_r1 = torch.rot90(u, k=1, dims=(-2, -1))
    u_r2 = torch.rot90(u, k=2, dims=(-2, -1))
    u_r3 = torch.rot90(u, k=3, dims=(-2, -1))
    s_rot = 0.25 * (u_r0 + u_r1 + u_r2 + u_r3)
    return 0.5 * (s_rot + s_rot.transpose(-2, -1))


def symmetrize_c2v(u: torch.Tensor) -> torch.Tensor:
    """Enforce ``C2v`` mirror symmetry across both x and y axes."""
    ux = 0.5 * (u + torch.flip(u, [-2]))
    return 0.5 * (ux + torch.flip(ux, [-1]))


def conic_filter_2d_periodic(
    rho0: torch.Tensor,
    filter_radius_um: float,
    period_x: float,
    period_y: float,
) -> torch.Tensor:
    """Apply periodic normalized 2D radial conic filter of radius ``R`` via FFT."""
    nx, ny = rho0.shape[-2], rho0.shape[-1]
    dx = period_x / float(nx)
    dy = period_y / float(ny)
    ix = torch.arange(nx, device=rho0.device, dtype=rho0.dtype)
    iy = torch.arange(ny, device=rho0.device, dtype=rho0.dtype)
    rx = torch.minimum(ix * dx, period_x - ix * dx)
    ry = torch.minimum(iy * dy, period_y - iy * dy)
    r = torch.sqrt(rx[:, None] ** 2 + ry[None, :] ** 2)
    kernel = (1.0 - r / float(filter_radius_um)).clamp(min=0.0)
    kernel = kernel / kernel.sum().clamp(min=1e-18)
    kf = torch.fft.rfft2(kernel)
    return torch.fft.irfft2(torch.fft.rfft2(rho0) * kf, s=(nx, ny))


def compute_smooth_unit_normals(
    rho_tilde: torch.Tensor,
    period_x: float,
    period_y: float,
    eps_grad: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute central-difference periodic spatial gradient norm and smooth unit normal ``(nx, ny)``."""
    nx, ny = rho_tilde.shape[-2], rho_tilde.shape[-1]
    dx = period_x / float(nx)
    dy = period_y / float(ny)
    gx = (torch.roll(rho_tilde, -1, dims=-2) - torch.roll(rho_tilde, 1, dims=-2)) / (2.0 * dx)
    gy = (torch.roll(rho_tilde, -1, dims=-1) - torch.roll(rho_tilde, 1, dims=-1)) / (2.0 * dy)
    gnorm = torch.sqrt(gx * gx + gy * gy + eps_grad * eps_grad)
    # Taper normal magnitude smoothly inside bulk constant regions where |grad| -> 0
    weight = (gx * gx + gy * gy) / (gx * gx + gy * gy + (0.05 / max(dx, dy)) ** 2 * 1e-2 + 1e-6)
    nx_u = weight * (gx / gnorm)
    ny_u = weight * (gy / gnorm)
    return gnorm, nx_u, ny_u


def ssp_2d_slanted_layers(
    latent_u: torch.Tensor,
    theta_sw_deg: float = 90.0,
    cd_bias_um: float = 0.0,
    n_layers: int = 8,
    filter_radius_um: float = 0.065,
    anchor: AnchorMode = "top",
    spec: Metasurface3DSpec | None = None,
    eps_si: float | torch.Tensor = 3.4757**2,
    eps_hole: float | torch.Tensor = 1.0,
    beta_pre: float = 2.0,
    beta_proj: float | None = None,
    c4v: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable 2D SSP generating exact multi-slice slanted permittivity and unit normals.

    Returns:
        ``(rho_tilde (Nx, Ny), eps_layers (L, Nx, Ny), nx_layers (L, Nx, Ny), ny_layers (L, Nx, Ny))``
    """
    dev = latent_u.device
    if spec is None:
        spec = Metasurface3DSpec()
    real_dtype = latent_u.dtype
    nx, ny = latent_u.shape[-2], latent_u.shape[-1]
    dx = spec.period_x / float(nx)
    dy = spec.period_y / float(ny)
    d_pix = math.sqrt(dx * dy)

    u_sym = symmetrize_c4v(latent_u) if c4v else symmetrize_c2v(latent_u)
    rho0 = torch.sigmoid(beta_pre * u_sym)
    rho_tilde = conic_filter_2d_periodic(rho0, filter_radius_um=filter_radius_um, period_x=spec.period_x, period_y=spec.period_y)

    deltas = edge_dilation_by_layer(
        theta_sw_deg=theta_sw_deg,
        cd_bias_um=cd_bias_um,
        n_layers=n_layers,
        thickness=spec.thickness,
        anchor=anchor,
        device=dev,
        dtype=real_dtype,
    )
    u_shift = deltas / float(filter_radius_um)
    etas = exact_2d_conic_eta(u_shift).clamp(0.02, 0.98)  # (L,)

    gnorm, nx_u, ny_u = compute_smooth_unit_normals(rho_tilde, spec.period_x, spec.period_y)

    if beta_proj is None:
        # C1 cubic subpixel-smoothed projection across slanted threshold contour eta_l
        s_half = 0.5 * d_pix * gnorm.unsqueeze(0)  # (1, Nx, Ny)
        s_norm = ((rho_tilde.unsqueeze(0) - etas[:, None, None]) / s_half.clamp(min=1e-7)).clamp(-1.0, 1.0)
        fill_l = 0.5 + 0.75 * s_norm - 0.25 * (s_norm**3)
    else:
        fill_l = torch.sigmoid(float(beta_proj) * (rho_tilde.unsqueeze(0) - etas[:, None, None]))

    eps_layers = eps_hole + (eps_si - eps_hole) * fill_l
    nx_layers = nx_u.unsqueeze(0).expand(n_layers, nx, ny)
    ny_layers = ny_u.unsqueeze(0).expand(n_layers, nx, ny)
    return rho_tilde, eps_layers, nx_layers, ny_layers


def build_conical_hole_layers(
    radius_top_um: float,
    theta_sw_deg: float = 90.0,
    cd_bias_um: float = 0.0,
    n_layers: int = 8,
    anchor: AnchorMode = "top",
    spec: Metasurface3DSpec | None = None,
    wl_um: float = 1.55,
    kappa_si: float | None = None,
    eps_hole: float = 1.0,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    device: torch.device | str = "cpu",
    real_dtype: torch.dtype = torch.float64,
    smooth_pix: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct analytical slanted conical air hole (or tapered Si frustum) inside c-Si slab.

    Wait convention: hole radius **shrinks** toward bottom when Si sidewalls flare outward at
    ``theta_sw_deg < 90``! That is, Si dilation ``+delta_l`` decreases hole radius by ``delta_l``.
    Returns ``(eps_layers, nx_layers, ny_layers, eps_si, r_layers_um)``.
    """
    if spec is None:
        spec = Metasurface3DSpec()
    nx, ny = spec.grid_nx, spec.grid_ny
    dx = spec.period_x / float(nx)
    dy = spec.period_y / float(ny)
    x = ((torch.arange(nx, device=device, dtype=real_dtype) + 0.5) * dx) - 0.5 * spec.period_x - offset_xy[0]
    y = ((torch.arange(ny, device=device, dtype=real_dtype) + 0.5) * dy) - 0.5 * spec.period_y - offset_xy[1]
    X, Y = torch.meshgrid(x, y, indexing="ij")
    R = torch.sqrt(X * X + Y * Y).clamp(min=1e-12)

    deltas = edge_dilation_by_layer(
        theta_sw_deg=theta_sw_deg,
        cd_bias_um=cd_bias_um,
        n_layers=n_layers,
        thickness=spec.thickness,
        anchor=anchor,
        device=device,
        dtype=real_dtype,
    )
    # Hole shrinks as Si expands with +delta
    r_layers = (radius_top_um - deltas).clamp(min=0.01, max=0.49 * min(spec.period_x, spec.period_y))
    w_pix = max(1e-6, smooth_pix * math.sqrt(dx * dy))

    s_dist = ((R.unsqueeze(0) - r_layers[:, None, None]) / w_pix).clamp(-1.0, 1.0)
    fill_si = 0.5 + 0.75 * s_dist - 0.25 * (s_dist**3)

    kap = spec.kappa_si if kappa_si is None else kappa_si
    eps_si = eps_si_sellmeier(torch.as_tensor(wl_um, dtype=real_dtype, device=device), kappa_eff=kap)
    eps_layers = eps_hole + (eps_si - eps_hole) * fill_si

    # Exact radial unit normals pointing across cylinder wall
    nx_u = X / R
    ny_u = Y / R
    nx_layers = nx_u.unsqueeze(0).expand(n_layers, nx, ny)
    ny_layers = ny_u.unsqueeze(0).expand(n_layers, nx, ny)
    return eps_layers, nx_layers, ny_layers, eps_si, r_layers


def build_frustum_pillar_layers(
    radius_top_um: float,
    theta_sw_deg: float = 90.0,
    cd_bias_um: float = 0.0,
    n_layers: int = 8,
    anchor: AnchorMode = "top",
    spec: Metasurface3DSpec | None = None,
    wl_um: float = 1.55,
    kappa_si: float | None = None,
    eps_clad: float = 1.0,
    ellipticity: float = 1.0,
    device: torch.device | str = "cpu",
    real_dtype: torch.dtype = torch.float64,
    smooth_pix: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct analytical tapered Si frustum pillar (width expands toward substrate)."""
    if spec is None:
        spec = Metasurface3DSpec()
    nx, ny = spec.grid_nx, spec.grid_ny
    dx = spec.period_x / float(nx)
    dy = spec.period_y / float(ny)
    x = ((torch.arange(nx, device=device, dtype=real_dtype) + 0.5) * dx) - 0.5 * spec.period_x
    y = ((torch.arange(ny, device=device, dtype=real_dtype) + 0.5) * dy) - 0.5 * spec.period_y
    X, Y = torch.meshgrid(x, y, indexing="ij")
    ye = Y / float(ellipticity)
    R = torch.sqrt(X * X + ye * ye).clamp(min=1e-12)

    deltas = edge_dilation_by_layer(
        theta_sw_deg=theta_sw_deg,
        cd_bias_um=cd_bias_um,
        n_layers=n_layers,
        thickness=spec.thickness,
        anchor=anchor,
        device=device,
        dtype=real_dtype,
    )
    r_layers = (radius_top_um + deltas).clamp(min=0.01, max=0.49 * min(spec.period_x, spec.period_y))
    w_pix = max(1e-6, smooth_pix * math.sqrt(dx * dy))

    s_dist = ((r_layers[:, None, None] - R.unsqueeze(0)) / w_pix).clamp(-1.0, 1.0)
    fill_si = 0.5 + 0.75 * s_dist - 0.25 * (s_dist**3)

    kap = spec.kappa_si if kappa_si is None else kappa_si
    eps_si = eps_si_sellmeier(torch.as_tensor(wl_um, dtype=real_dtype, device=device), kappa_eff=kap)
    eps_layers = eps_clad + (eps_si - eps_clad) * fill_si

    gx = X
    gy = ye / float(ellipticity)
    gn = torch.sqrt(gx * gx + gy * gy).clamp(min=1e-12)
    nx_layers = (gx / gn).unsqueeze(0).expand(n_layers, nx, ny)
    ny_layers = (gy / gn).unsqueeze(0).expand(n_layers, nx, ny)
    return eps_layers, nx_layers, ny_layers, eps_si, r_layers
