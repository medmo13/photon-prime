"""3D internal electromagnetic fields and Cartesian multipolar decomposition."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from photon_prime.vector3d.materials import eps_sio2_sellmeier
from photon_prime.vector3d.rcwa_3d import (
    Metasurface3DSpec,
    VectorFormulation,
    _compute_layer_s_modefree,
    _interface_gap_to_medium_s,
    _redheffer_star_batched,
    _sp_inplane_basis,
    build_layer_pq_matrices,
)


@dataclass
class MultipoleBreakdown3D:
    """Exact Cartesian multipole scattering powers & asymmetry per unit cell."""

    Ex: torch.Tensor  # (L, Nx, Ny) complex
    Ey: torch.Tensor
    Ez: torch.Tensor
    p_ed: torch.Tensor  # (3,) complex electric dipole
    m_md: torch.Tensor  # (3,) complex magnetic dipole (divided by c -> units match p)
    T_tor: torch.Tensor  # (3,) complex toroidal dipole * ik0
    sigma_ed: float
    sigma_md: float
    sigma_td: float
    sigma_eq: float
    sigma_mq: float
    sigma_total: float
    up_down_flux_ratio: float


def compute_3d_fields_and_multipoles(
    eps_layers: torch.Tensor,
    wavelength_um: float,
    kx0_norm: float = 0.0,
    ky0_norm: float = 0.0,
    pol: str = "s",
    spec: Metasurface3DSpec | None = None,
    formulation: VectorFormulation = "normal",
    nx_layers: torch.Tensor | None = None,
    ny_layers: torch.Tensor | None = None,
    eps_sup: float | None = None,
    eps_sub: float | None = None,
    eps_bg: float = 1.0,
) -> MultipoleBreakdown3D:
    """Compute interior 3D (x, y, z_l) E-fields and Cartesian multipoles for single (wl, k_par)."""
    if spec is None:
        spec = Metasurface3DSpec()
    dev = eps_layers.device
    real_dtype = torch.float64
    complex_dtype = torch.complex128
    eps_l = eps_layers.to(device=dev, dtype=complex_dtype)
    nl, nx_grid, ny_grid = eps_l.shape

    wls_t = torch.tensor([wavelength_um], dtype=real_dtype, device=dev)
    kx0_t = torch.tensor([kx0_norm], dtype=real_dtype, device=dev)
    ky0_t = torch.tensor([ky0_norm], dtype=real_dtype, device=dev)

    eps_sup_v = spec.n_sup**2 if eps_sup is None else eps_sup
    eps_sup_t = torch.tensor([eps_sup_v], dtype=complex_dtype, device=dev)
    eps_sub_t = (
        eps_sio2_sellmeier(wls_t).to(complex_dtype)
        if eps_sub is None
        else torch.tensor([eps_sub], dtype=complex_dtype, device=dev)
    )

    P, Q, kx_g, ky_g, m_ord, n_ord = build_layer_pq_matrices(
        eps_layers=eps_l,
        wavelengths_um=wls_t,
        kx0_norm=kx0_t,
        ky0_norm=ky0_t,
        period_x=spec.period_x,
        period_y=spec.period_y,
        max_order=spec.max_order,
        formulation=formulation,
        nx_layers=nx_layers.to(dev, real_dtype) if nx_layers is not None else None,
        ny_layers=ny_layers.to(dev, real_dtype) if ny_layers is not None else None,
    )

    ng = kx_g.shape[-1]
    n2 = 2 * ng
    y0 = torch.sqrt(1.0 + kx_g * kx_g + ky_g * ky_g).to(complex_dtype)

    d_layer = spec.thickness / float(nl)
    k0_val = (2.0 * math.pi) / wavelength_um
    k0_dz = torch.full((1,), k0_val * d_layer, dtype=real_dtype, device=dev)
    kpar_max = float(torch.sqrt(kx_g * kx_g + ky_g * ky_g).max().item())
    eps_max = float(eps_l.abs().max().item())
    n_sub = max(1, math.ceil(math.log2(max(1.0, float(k0_dz.item()) * math.sqrt(eps_max + kpar_max**2) / 0.35))))

    mm_fn, solve_fn = torch.matmul, torch.linalg.solve
    # Evaluate each layer split into two half-thickness slices so we retrieve fields EXACTLY at layer midpoints z_l!
    S_half = _compute_layer_s_modefree(P, Q, 0.5 * k0_dz, y0, n_sub_doublings=n_sub, mm_fn=mm_fn, solve_fn=solve_fn)
    S_top, V_sup, kz_sup = _interface_gap_to_medium_s(eps_sup_t, kx_g, ky_g, y0, "top", mm_fn, solve_fn)
    S_bot, V_sub, kz_sub = _interface_gap_to_medium_s(eps_sub_t, kx_g, ky_g, y0, "bottom", mm_fn, solve_fn)

    # Chain 2*L half-slices: top -> [L0a, L0b, L1a, L1b, ...] -> bot
    half_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = [
        (S_half[0][l : l + 1], S_half[1][l : l + 1], S_half[2][l : l + 1], S_half[3][l : l + 1])
        for l in range(nl)
        for _ in range(2)
    ]
    all_S: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = [S_top] + half_list + [S_bot]
    n_seg = len(all_S)

    pref: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = [all_S[0]]
    for idx in range(1, n_seg):
        pref.append(_redheffer_star_batched(pref[-1], all_S[idx], mm_fn, solve_fn))

    suff: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * n_seg
    suff[-1] = all_S[-1]
    for idx in range(n_seg - 2, -1, -1):
        nxt = suff[idx + 1]
        assert nxt is not None
        suff[idx] = _redheffer_star_batched(all_S[idx], nxt, mm_fn, solve_fn)

    e_s_in, e_p_in = _sp_inplane_basis(kx_g[:, 0], ky_g[:, 0], kz_sup[:, 0], eps_sup_t)
    c_in = torch.zeros((1, n2, 1), dtype=complex_dtype, device=dev)
    vec_in = e_s_in[0] if pol == "s" else e_p_in[0]
    c_in[0, 0, 0] = vec_in[0]
    c_in[0, ng, 0] = vec_in[1]

    # Midpoint of physical layer l sits between all_S[1 + 2*l] and all_S[2 + 2*l] -> prefix index k = 1 + 2*l, suffix k+1!
    eye_n2 = torch.eye(n2, dtype=complex_dtype, device=dev).unsqueeze(0)
    Ez_grid = torch.zeros((nl, nx_grid, ny_grid), dtype=complex_dtype, device=dev)
    Ex_grid = torch.zeros((nl, nx_grid, ny_grid), dtype=complex_dtype, device=dev)
    Ey_grid = torch.zeros((nl, nx_grid, ny_grid), dtype=complex_dtype, device=dev)

    # Precompute E_z inverse via FFT Toeplitz solve inside loop using exact grid reconstruction
    x_pts = ((torch.arange(nx_grid, device=dev, dtype=real_dtype) + 0.5) * (spec.period_x / nx_grid)) - 0.5 * spec.period_x
    y_pts = ((torch.arange(ny_grid, device=dev, dtype=real_dtype) + 0.5) * (spec.period_y / ny_grid)) - 0.5 * spec.period_y
    X, Y = torch.meshgrid(x_pts, y_pts, indexing="ij")

    # Plane-wave synthesis kernel e^{i (kx_g X + ky_g Y)} of shape (NG, Nx, Ny) -> fast Fourier sum via scatter into FFT grid!
    m_mod = torch.remainder(m_ord, nx_grid)
    n_mod = torch.remainder(n_ord, ny_grid)
    phase_0 = torch.exp(1j * k0_val * (kx0_t * X + ky0_t * Y))  # (Nx, Ny)

    def _to_real(f_vec: torch.Tensor) -> torch.Tensor:
        # f_vec: (NG,) -> place on FFT grid matching torch.fft.ifft2(grid) * Nx * Ny
        grid = torch.zeros((nx_grid, ny_grid), dtype=complex_dtype, device=dev)
        grid[m_mod, n_mod] = f_vec
        return torch.fft.ifft2(grid) * float(nx_grid * ny_grid) * phase_0

    kx_v = kx_g[0].to(complex_dtype)
    ky_v = ky_g[0].to(complex_dtype)
    y0_v = y0[0].to(complex_dtype)

    for l_idx in range(nl):
        kp = 1 + 2 * l_idx
        sp = pref[kp]
        sf = suff[kp + 1]
        assert sf is not None
        # c+ = (I - sp12 * sf21)^{-1} sp11 c_in, c- = sf21 c+
        c_p = solve_fn(eye_n2 - torch.bmm(sp[1], sf[2]), torch.bmm(sp[0], c_in))
        c_m = torch.bmm(sf[2], c_p)

        e_f = (c_p + c_m)[0, :, 0]
        diff_c = (c_p - c_m)[0, :, 0]
        # H~ = V0 (c+ - c-) where V0 = [[0, i*y0], [-i*y0, 0]]
        hx_f = (1j) * y0_v * diff_c[ng:]
        hy_f = (-1j) * y0_v * diff_c[:ng]

        ex_r = _to_real(e_f[:ng])
        ey_r = _to_real(e_f[ng:])
        # From (1/k0) curl H~ = -eps * E -> Ez(r) = (-i / eps(r)) * F^{-1}(Kx Hy~ - Ky Hx~)
        dz_r = (-1j) * _to_real(kx_v * hy_f - ky_v * hx_f)
        ez_r = dz_r / eps_l[l_idx]

        Ex_grid[l_idx] = ex_r
        Ey_grid[l_idx] = ey_r
        Ez_grid[l_idx] = ez_r

    # Also compute exact upward vs downward reflected/transmitted amplitude asymmetry
    s_tot = pref[-1]
    c_t = torch.bmm(s_tot[0], c_in)[0, :, 0]
    c_r = torch.bmm(s_tot[2], c_in)[0, :, 0]
    # Upward reflected flux vs downward transmitted flux of scattered/radiating 0th order (for mirror-broken slabs)
    gamma_ratio = float(((c_r[0].abs() ** 2 + c_r[ng].abs() ** 2) / (c_t[0].abs() ** 2 + c_t[ng].abs() ** 2 + 1e-18)).item())

    # Exact 3D Cartesian multipoles around unit-cell centroid r = (X, Y, Z - 0.5*h)
    z_pts = ((torch.arange(nl, device=dev, dtype=real_dtype) + 0.5) * d_layer) - 0.5 * spec.thickness
    dV = (spec.period_x / nx_grid) * (spec.period_y / ny_grid) * d_layer
    Z3 = z_pts[:, None, None].expand(nl, nx_grid, ny_grid).to(complex_dtype)
    X3 = X[None, :, :].expand(nl, nx_grid, ny_grid).to(complex_dtype)
    Y3 = Y[None, :, :].expand(nl, nx_grid, ny_grid).to(complex_dtype)

    # Polarization source density J_tilde = -i * k0 * (eps - eps_bg) * E  (normalized by c*eps0)
    chi = eps_l - eps_bg
    Jx = (-1j * k0_val) * chi * Ex_grid
    Jy = (-1j * k0_val) * chi * Ey_grid
    Jz = (-1j * k0_val) * chi * Ez_grid

    # Exact long-wavelength Cartesian moments (Alaee et al., Opt. Commun. 2018):
    # p = (i / omega) int J dV -> in k0 normalized units: p = (i / k0) sum(J dV) = sum(chi * E dV)
    px = torch.sum(chi * Ex_grid) * dV
    py = torch.sum(chi * Ey_grid) * dV
    pz = torch.sum(chi * Ez_grid) * dV
    p_vec = torch.stack([px, py, pz])

    # m (c-normalized: m/c) = (1/2c) int (r x J) dV -> factor (-i*k0/2) sum(r x chi E)
    r_dot_j = X3 * Jx + Y3 * Jy + Z3 * Jz
    r2 = X3 * X3 + Y3 * Y3 + Z3 * Z3

    mx = 0.5 * torch.sum(Y3 * Jz - Z3 * Jy) * dV
    my = 0.5 * torch.sum(Z3 * Jx - X3 * Jz) * dV
    mz = 0.5 * torch.sum(X3 * Jy - Y3 * Jx) * dV
    m_vec = torch.stack([mx, my, mz])

    # Toroidal dipole T = (1/10) sum( (r . J) r - 2 r^2 J ) dV, and contribution ik0*T to total p_eff = p + ik0*T
    Tx = 0.1 * torch.sum(r_dot_j * X3 - 2.0 * r2 * Jx) * dV
    Ty = 0.1 * torch.sum(r_dot_j * Y3 - 2.0 * r2 * Jy) * dV
    Tz = 0.1 * torch.sum(r_dot_j * Z3 - 2.0 * r2 * Jz) * dV
    T_vec = torch.stack([Tx, Ty, Tz])

    # Electric quadrupole Q^e_{ab} (traceless) -> sigma_EQ \propto (k0^2 / 12) sum |Q^e_{ab}|^2
    # Magnetic quadrupole Q^m_{ab} -> sigma_MQ \propto (k0^2 / 12) sum |Q^m_{ab}|^2
    # Using exact J -> P normalization: P = i/k0 J
    rx = [X3, Y3, Z3]
    Js = [Jx, Jy, Jz]
    tr_rJ = torch.sum(r_dot_j) * dV
    Qe = torch.zeros((3, 3), dtype=complex_dtype, device=dev)
    for a in range(3):
        for b in range(3):
            delta_ab = 1.0 if a == b else 0.0
            Qe[a, b] = 3.0 * (1j / k0_val) * (torch.sum(rx[a] * Js[b] + rx[b] * Js[a]) * dV - (2.0 / 3.0) * delta_ab * tr_rJ)

    r_x_J = [Y3 * Jz - Z3 * Jy, Z3 * Jx - X3 * Jz, X3 * Jy - Y3 * Jx]
    Qm = torch.zeros((3, 3), dtype=complex_dtype, device=dev)
    for a in range(3):
        for b in range(3):
            Qm[a, b] = (1.0 / 3.0) * torch.sum(rx[a] * r_x_J[b] + rx[b] * r_x_J[a]) * dV

    # Normalized far-field Cartesian multipole scattering powers (k0^4 |p_eff|^2 normalization)
    sig_ed = float((k0_val**4 * torch.sum(p_vec.abs() ** 2)).item())
    sig_md = float((k0_val**4 * torch.sum(m_vec.abs() ** 2)).item())
    sig_td = float((k0_val**4 * torch.sum((1j * k0_val * T_vec).abs() ** 2)).item())
    sig_eq = float(((k0_val**6 / 120.0) * torch.sum(Qe.abs() ** 2)).item())
    # Exact far-field normalization: (3/40) k0^6 sum|Qm|^2 == (1/120) k0^6 sum|I_mq|^2 for Qm = (1/3) I_mq
    sig_mq = float(((3.0 * k0_val**6 / 40.0) * torch.sum(Qm.abs() ** 2)).item())
    sig_tot = sig_ed + sig_md + sig_eq + sig_mq

    return MultipoleBreakdown3D(
        Ex=Ex_grid,
        Ey=Ey_grid,
        Ez=Ez_grid,
        p_ed=p_vec,
        m_md=m_vec,
        T_tor=T_vec,
        sigma_ed=sig_ed,
        sigma_md=sig_md,
        sigma_td=sig_td,
        sigma_eq=sig_eq,
        sigma_mq=sig_mq,
        sigma_total=sig_tot,
        up_down_flux_ratio=gamma_ratio,
    )
