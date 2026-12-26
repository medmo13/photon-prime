"""Automated verification suite for 3D vector multi-slice RCWA, SSP, and multipoles."""

from __future__ import annotations

import cmath
import math

import numpy as np
import pytest
import torch

from photon_prime.vector3d.fields_multipoles import compute_3d_fields_and_multipoles
from photon_prime.vector3d.geometry_2d import (
    build_conical_hole_layers,
    conic_filter_2d_periodic,
    exact_2d_conic_eta,
    ssp_2d_slanted_layers,
    symmetrize_c4v,
)
from photon_prime.vector3d.materials import (
    eps_si_sellmeier,
    eps_sio2_sellmeier,
    n_si_sellmeier,
    n_sio2_sellmeier,
)
from photon_prime.vector3d.rcwa_3d import Metasurface3DSpec, solve_3d_multilayer


def test_sellmeier_materials() -> None:
    """Verify NIR Sellmeier dispersion and optical loss sign for c-Si and fused silica."""
    n_si_1550 = float(n_si_sellmeier(1.55).item())
    n_sio2_1550 = float(n_sio2_sellmeier(1.55).item())
    assert abs(n_si_1550 - 3.4777) < 0.002
    assert abs(n_sio2_1550 - 1.4440) < 0.001

    # Normal dispersion across telecom NIR (n decreases with increasing wavelength)
    assert float(n_si_sellmeier(1.40).item()) > float(n_si_sellmeier(1.60).item())
    assert float(n_sio2_sellmeier(1.40).item()) > float(n_sio2_sellmeier(1.60).item())

    # Positive imaginary permittivity under exp(-i omega t) for kappa_eff > 0
    eps_loss = eps_si_sellmeier(1.55, kappa_eff=1e-3)
    assert float(eps_loss.imag.item()) > 0.0


def test_exact_2d_conic_eta() -> None:
    """Closed-form eta_2D(u) matches numerical 2D periodic FFT conic filtering (< 1e-3)."""
    nx, ny = 256, 256
    period = 1.0
    dx = period / nx
    x = (torch.arange(nx, dtype=torch.float64) + 0.5) * dx
    rho0 = ((x >= 0.25) & (x <= 0.75)).to(torch.float64)[:, None].expand(nx, ny)
    r_filt = 0.12
    rho_tilde = conic_filter_2d_periodic(rho0, filter_radius_um=r_filt, period_x=period, period_y=period)

    max_err = 0.0
    for u_val in (-0.85, -0.5, -0.2, 0.0, 0.2, 0.5, 0.85):
        idx = int(round((0.75 + u_val * r_filt) / dx - 0.5))
        x_act = (idx + 0.5) * dx
        u_act = torch.tensor([(x_act - 0.75) / r_filt], dtype=torch.float64)
        err = abs(float(rho_tilde[idx, ny // 2].item()) - float(exact_2d_conic_eta(u_act).item()))
        max_err = max(max_err, err)
    assert max_err < 1e-3


def test_uniform_slab_fresnel_3d() -> None:
    """Exact analytical 3D Fresnel Airy s/p parity and zero cross-polarization on a uniform slab."""
    wl = 1.55
    theta = math.radians(15.0)
    phi = math.radians(30.0)
    kx0 = math.sin(theta) * math.cos(phi)
    ky0 = math.sin(theta) * math.sin(phi)
    kpar2 = kx0 * kx0 + ky0 * ky0

    eps0 = 1.0
    eps1 = float(eps_si_sellmeier(wl).real.item())
    eps2 = float(eps_sio2_sellmeier(wl).real.item())
    h = 0.22

    kz0 = math.sqrt(eps0 - kpar2)
    kz1 = math.sqrt(eps1 - kpar2)
    kz2 = math.sqrt(eps2 - kpar2)
    phase = cmath.exp(2j * (2.0 * math.pi / wl) * kz1 * h)

    r01_s = (kz0 - kz1) / (kz0 + kz1)
    r12_s = (kz1 - kz2) / (kz1 + kz2)
    r_slab_s = (r01_s + r12_s * phase) / (1.0 + r01_s * r12_s * phase)
    R_s_ana = abs(r_slab_s) ** 2
    T_s_ana = 1.0 - R_s_ana

    r01_p = (eps1 * kz0 - eps0 * kz1) / (eps1 * kz0 + eps0 * kz1)
    r12_p = (eps2 * kz1 - eps1 * kz2) / (eps2 * kz1 + eps1 * kz2)
    r_slab_p = (r01_p + r12_p * phase) / (1.0 + r01_p * r12_p * phase)
    R_p_ana = abs(r_slab_p) ** 2
    T_p_ana = 1.0 - R_p_ana

    spec = Metasurface3DSpec(period_x=0.96, period_y=0.96, thickness=h, max_order=3, grid_nx=32, grid_ny=32)
    eps_slab = torch.full((4, 32, 32), eps1, dtype=torch.float64)
    with torch.no_grad():
        res = solve_3d_multilayer(
            eps_slab, wl, kx0, ky0, spec=spec, formulation="fft", backend="cpu_f64", eps_sup=eps0, eps_sub=eps2
        )

    assert abs(float(res.R_s[0].item()) - R_s_ana) < 1e-12
    assert abs(float(res.T_s[0].item()) - T_s_ana) < 1e-12
    assert abs(float(res.R_p[0].item()) - R_p_ana) < 1e-12
    assert abs(float(res.T_p[0].item()) - T_p_ana) < 1e-12
    assert float(res.J_t[0, 0, 1].abs().item()) < 1e-13
    assert float(res.J_t[0, 1, 0].abs().item()) < 1e-13


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU 3D checks")
def test_sigma_z_vertical_symmetry_breaking() -> None:
    """Vertical sigma_z symmetry holds at 90 deg and breaks for slanted 85 deg sidewalls."""
    wl = 1.55
    spec = Metasurface3DSpec(period_x=0.96, period_y=0.96, thickness=0.22, max_order=5, grid_nx=96, grid_ny=96)
    eps_sio2 = float(eps_sio2_sellmeier(wl).item())
    kx0 = math.sin(math.radians(10.0)) * math.cos(math.radians(22.5))
    ky0 = math.sin(math.radians(10.0)) * math.sin(math.radians(22.5))

    eps_90, nx_90, ny_90, _, _ = build_conical_hole_layers(0.26, 90.0, n_layers=8, spec=spec, wl_um=wl, device="cuda")
    eps_85, nx_85, ny_85, _, _ = build_conical_hole_layers(0.26, 85.0, n_layers=8, spec=spec, wl_um=wl, device="cuda")

    with torch.no_grad():
        r90_u = solve_3d_multilayer(
            eps_90, wl, kx0, ky0, spec=spec, formulation="normal", backend="gpu_f64",
            nx_layers=nx_90, ny_layers=ny_90, eps_sup=eps_sio2, eps_sub=eps_sio2,
        )
        r90_d = solve_3d_multilayer(
            torch.flip(eps_90, [0]), wl, kx0, ky0, spec=spec, formulation="normal", backend="gpu_f64",
            nx_layers=torch.flip(nx_90, [0]), ny_layers=torch.flip(ny_90, [0]), eps_sup=eps_sio2, eps_sub=eps_sio2,
        )
        r85_u = solve_3d_multilayer(
            eps_85, wl, kx0, ky0, spec=spec, formulation="normal", backend="gpu_ozaki_int8",
            nx_layers=nx_85, ny_layers=ny_85, eps_sup=eps_sio2, eps_sub=eps_sio2, num_slices=8,
        )
        r85_d = solve_3d_multilayer(
            torch.flip(eps_85, [0]), wl, kx0, ky0, spec=spec, formulation="normal", backend="gpu_ozaki_int8",
            nx_layers=torch.flip(nx_85, [0]), ny_layers=torch.flip(ny_85, [0]), eps_sup=eps_sio2, eps_sub=eps_sio2, num_slices=8,
        )

    assert float((r90_u.J_r - r90_d.J_r).abs().max().item()) < 1e-11
    assert float((r85_u.J_r - r85_d.J_r).abs().max().item()) > 1e-2
    assert float(r85_u.energy_err[0].item()) < 1e-12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU INT8 Ozaki")
@pytest.mark.parametrize("formulation", ["fft", "normal"])
def test_ozaki_int8_parity_and_unitarity(formulation: str) -> None:
    """Zero-FP64 gpu_ozaki_int8 (S=8) matches gpu_f64 and eig (< 1e-12) and conserves flux."""
    wl = 1.55
    spec = Metasurface3DSpec(period_x=0.96, period_y=0.96, thickness=0.22, max_order=5, grid_nx=96, grid_ny=96)
    eps_l, nxl, nyl, _, _ = build_conical_hole_layers(0.26, 85.0, n_layers=8, spec=spec, wl_um=wl, device="cuda")

    with torch.no_grad():
        r_eig = solve_3d_multilayer(
            eps_l, wl, 0.129, 0.053, spec=spec, formulation=formulation, backend="gpu_f64",
            nx_layers=nxl, ny_layers=nyl, use_eig=True,
        )
        r_f64 = solve_3d_multilayer(
            eps_l, wl, 0.129, 0.053, spec=spec, formulation=formulation, backend="gpu_f64",
            nx_layers=nxl, ny_layers=nyl,
        )
        r_oz8 = solve_3d_multilayer(
            eps_l, wl, 0.129, 0.053, spec=spec, formulation=formulation, backend="gpu_ozaki_int8",
            nx_layers=nxl, ny_layers=nyl, num_slices=8, num_refine=2,
        )

    assert float((r_f64.J_t - r_eig.J_t).abs().max().item()) < 1e-12
    assert float((r_oz8.J_t - r_eig.J_t).abs().max().item()) < 1e-12
    assert float((r_oz8.J_r - r_eig.J_r).abs().max().item()) < 1e-12
    assert float(r_oz8.energy_err[0].item()) < 1e-11


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU INT8 Ozaki")
@pytest.mark.parametrize("kx,ky", [(0.129, 0.053), (0.0, 0.0)])
def test_autodiff_ssp_3d_ozaki(kx: float, ky: float) -> None:
    """Reverse-mode autodiff matches central finite differences at oblique & Gamma points."""
    spec = Metasurface3DSpec(period_x=0.96, period_y=0.96, thickness=0.22, max_order=4, grid_nx=64, grid_ny=64)
    dx = spec.period_x / spec.grid_nx
    x = (torch.arange(spec.grid_nx, dtype=torch.float64, device="cuda") + 0.5) * dx - 0.5 * spec.period_x
    X, Y = torch.meshgrid(x, x, indexing="ij")
    R = torch.sqrt(X * X + Y * Y)
    u = (2.0 * torch.tanh((R - 0.25) / 0.035)).clone().detach().requires_grad_(True)
    eps_si = float(eps_si_sellmeier(1.55).item())

    def _obj(u_in: torch.Tensor, backend: str) -> torch.Tensor:
        _, eps_l, nxl, nyl = ssp_2d_slanted_layers(
            u_in, theta_sw_deg=85.0, cd_bias_um=0.002, n_layers=8, filter_radius_um=0.065,
            spec=spec, eps_si=eps_si, beta_pre=2.0, beta_proj=None, c4v=True,
        )
        res = solve_3d_multilayer(
            eps_l, 1.55, kx, ky, spec=spec, formulation="normal", backend=backend,
            nx_layers=nxl, ny_layers=nyl, num_slices=8, num_refine=2,
        )
        return res.T_s.squeeze() + 0.3 * res.J_t[0, 0, 1].abs() ** 2

    loss = _obj(u, "gpu_ozaki_int8")
    loss.backward()
    g_auto = u.grad.detach()
    assert torch.all(torch.isfinite(g_auto))

    torch.manual_seed(7)
    d = symmetrize_c4v(torch.randn_like(u))
    d = d / torch.linalg.norm(d)
    dir_auto = float(torch.sum(g_auto * d).item())
    h_fd = 1e-6
    with torch.no_grad():
        dir_fd = (float(_obj(u + h_fd * d, "gpu_f64").item()) - float(_obj(u - h_fd * d, "gpu_f64").item())) / (2.0 * h_fd)
    rel = abs(dir_auto - dir_fd) / max(abs(dir_fd), 1e-12)
    assert rel < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU multipole check")
def test_3d_fields_and_multipoles() -> None:
    """Interior 3D fields and Cartesian multipoles produce finite positive scattering."""
    spec = Metasurface3DSpec(period_x=0.96, period_y=0.96, thickness=0.22, max_order=4, grid_nx=64, grid_ny=64)
    eps_l, nxl, nyl, _, _ = build_conical_hole_layers(0.26, 85.0, n_layers=8, spec=spec, wl_um=1.55, device="cuda")
    m = compute_3d_fields_and_multipoles(eps_l, 1.55, 0.08, 0.03, pol="s", spec=spec, nx_layers=nxl, ny_layers=nyl)
    assert m.Ex.shape == (8, 64, 64)
    assert math.isfinite(m.sigma_total) and m.sigma_total > 0.0
    assert min(m.sigma_ed, m.sigma_md, m.sigma_eq, m.sigma_mq) > 0.0
