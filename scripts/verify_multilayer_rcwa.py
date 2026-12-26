"""Verification suite for multi-layer sidewall-tapered RCWA, SSP gradients, and Meep Prism parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from photon_prime.config import CANONICAL_GRATING, MEEP_PYTHON, RESULTS_DIR, ROOT_DIR
from photon_prime.gpu.multilayer_rcwa import (
    build_trapezoid_dimer_eps_layers,
    extract_bars_from_rho,
    safe_eigh,
    solve_multilayer_eigh,
    solve_multilayer_modefree,
    ssp_1d_slanted_layers,
)


def rel_err(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> float:
    an = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
    bn = b.detach().cpu().numpy() if isinstance(b, torch.Tensor) else np.asarray(b)
    return float(np.linalg.norm(an - bn) / max(np.linalg.norm(bn), 1e-30))


def verify_solver_parity() -> None:
    print("=== 1. Multi-Layer (L=16, 80 deg) eigh vs Mode-Free Parity ===")
    _, eps_gpu = build_trapezoid_dimer_eps_layers(
        w1=0.30, w2=0.24, theta_sw_deg=80.0, cd_bias_um=0.0, n_layers=16, anchor="top", device="cuda"
    )
    wls = np.linspace(1.30, 1.42, 41)
    with torch.no_grad():
        R_eig, T_eig = solve_multilayer_eigh(eps_gpu, wls)
        R_mf_c, T_mf_c = solve_multilayer_modefree(eps_gpu.cpu(), wls, mode="cpu_f64")
        R_mf_g, T_mf_g = solve_multilayer_modefree(eps_gpu, wls, mode="gpu_f64")
        R_mf_o8, T_mf_o8 = solve_multilayer_modefree(eps_gpu, wls, mode="gpu_ozaki_int8", num_slices=8)
        R_mf_o7, T_mf_o7 = solve_multilayer_modefree(eps_gpu, wls, mode="gpu_ozaki_int8", num_slices=7)

    T_ref = T_eig.cpu().numpy()
    R_ref = R_eig.cpu().numpy()
    e_eig = float(np.max(np.abs(R_ref + T_ref - 1.0)))
    print(f"  multilayer_eigh (gpu_f64)  : min(T)={T_ref.min():.6f} at wl={wls[np.argmin(T_ref)]:.4f} um, E_err={e_eig:.2e}")
    assert e_eig < 1e-11

    for name, Rm, Tm, tol in [
        ("modefree_cpu_f64", R_mf_c, T_mf_c, 1e-11),
        ("modefree_gpu_f64", R_mf_g, T_mf_g, 1e-11),
        ("modefree_ozaki_S8", R_mf_o8, T_mf_o8, 1e-11),
        ("modefree_ozaki_S7", R_mf_o7, T_mf_o7, 1e-9),
    ]:
        Tn = Tm.cpu().numpy()
        Rn = Rm.cpu().numpy()
        dt = float(np.max(np.abs(Tn - T_ref)))
        ee = float(np.max(np.abs(Rn + Tn - 1.0)))
        print(f"  {name:20s}: max|dT|={dt:.3e} (tol {tol:.0e}), E_err={ee:.2e}")
        assert dt < tol and ee < max(tol, 1e-11)
    torch.cuda.empty_cache()


def verify_gradients_and_degeneracy() -> None:
    print("\n=== 2. Safe-Eigh, 16-Layer Slanted & SSP Gradients + Symmetric Degeneracy ===")
    torch.manual_seed(11)
    N = 16
    M = torch.randn((4, N, N), device="cuda", dtype=torch.float64) + 1j * torch.randn(
        (4, N, N), device="cuda", dtype=torch.float64
    )
    H0 = 0.5 * (M + M.conj().transpose(-2, -1)) + 4.0 * torch.eye(N, device="cuda", dtype=torch.complex128)
    U_probe = torch.randn((4, N, N), device="cuda", dtype=torch.complex128)

    # 2a. safe_eigh vs torch.linalg.eigh backward on non-degenerate Hermitian matrix
    H_ref = H0.clone().detach().requires_grad_(True)
    l_r, w_r = torch.linalg.eigh(H_ref)
    loss_r = (l_r**2).sum() + torch.real(torch.sum((w_r @ U_probe).abs() ** 2))
    loss_r.backward()

    H_s = H0.clone().detach().requires_grad_(True)
    l_s, w_s = safe_eigh(H_s)
    loss_s = (l_s**2).sum() + torch.real(torch.sum((w_s @ U_probe).abs() ** 2))
    loss_s.backward()
    e_safe = rel_err(H_s.grad, H_ref.grad)
    print(f"  safe_eigh vs torch.linalg.eigh backward rel_err = {e_safe:.3e}")
    assert e_safe < 1e-12

    # 2b. Finite-difference gradient check on 16-layer 80-deg dimer wrt (w1, w2)
    wls = np.array([1.355, 1.365, 1.375])
    w1_v, w2_v = 0.3005, 0.2405
    w1_t = torch.tensor(w1_v, dtype=torch.float64, device="cuda", requires_grad=True)
    w2_t = torch.tensor(w2_v, dtype=torch.float64, device="cuda", requires_grad=True)
    _, eps_l = build_trapezoid_dimer_eps_layers(w1_t, w2_t, theta_sw_deg=80.0, n_layers=16, device="cuda")
    _, T_l = solve_multilayer_eigh(eps_l, wls)
    T_l.mean().backward()
    g_auto = np.array([w1_t.grad.item(), w2_t.grad.item()])

    eps_fd = 1e-6
    g_fd = np.zeros(2)
    for idx, (dw1, dw2) in enumerate([(eps_fd, 0.0), (0.0, eps_fd)]):
        with torch.no_grad():
            _, ep = build_trapezoid_dimer_eps_layers(w1_v + dw1, w2_v + dw2, theta_sw_deg=80.0, n_layers=16, device="cuda")
            _, em = build_trapezoid_dimer_eps_layers(w1_v - dw1, w2_v - dw2, theta_sw_deg=80.0, n_layers=16, device="cuda")
            _, Tp = solve_multilayer_eigh(ep, wls)
            _, Tm = solve_multilayer_eigh(em, wls)
            g_fd[idx] = float((Tp.mean() - Tm.mean()).item() / (2.0 * eps_fd))
    e_dimer = rel_err(g_auto, g_fd)
    print(f"  16-layer slanted dimer dT/d(w1,w2) auto vs FD rel_err = {e_dimer:.3e}")
    assert e_dimer < 1e-7

    # 2c. Exact symmetry degeneracy test (delta = 0, w1 = w2 = 0.27 um)
    for tag, solver_kind in [("safe_eigh", "eigh"), ("modefree_ozaki_S8", "mf")]:
        w1_d = torch.tensor(0.27, dtype=torch.float64, device="cuda", requires_grad=True)
        w2_d = torch.tensor(0.27, dtype=torch.float64, device="cuda", requires_grad=True)
        _, eps_d = build_trapezoid_dimer_eps_layers(w1_d, w2_d, theta_sw_deg=80.0, n_layers=8, device="cuda")
        if solver_kind == "eigh":
            _, Td = solve_multilayer_eigh(eps_d, wls)
        else:
            _, Td = solve_multilayer_modefree(eps_d, wls, mode="gpu_ozaki_int8", num_slices=8)
        Td.mean().backward()
        gd = np.array([w1_d.grad.item(), w2_d.grad.item()])
        assert np.all(np.isfinite(gd)), f"Non-finite gradient at delta=0 for {tag}: {gd}"
        # Symmetric grating must have identical partials wrt w1 and w2
        assert abs(gd[0] - gd[1]) / max(abs(gd[0]), 1e-12) < 1e-8
        print(f"  delta=0 degeneracy ({tag:17s}): grad={gd}, finite=True, sym_diff={abs(gd[0]-gd[1]):.2e}")

    # 2d. 1D SSP directional derivative verification vs finite differences
    x_grid = np.linspace(0.0, CANONICAL_GRATING.period_x, CANONICAL_GRATING.fmmax_nx, endpoint=False)
    seed_profile = (
        np.cos(2.0 * np.pi * (x_grid - 0.225) / 0.14)
        + 0.8 * np.cos(2.0 * np.pi * (x_grid - 0.675) / 0.14)
    )
    u0 = torch.tensor(2.0 * seed_profile, dtype=torch.float64, device="cuda", requires_grad=True)
    rho_t, _, eps_ssp = ssp_1d_slanted_layers(u0, theta_sw_deg=82.0, cd_bias_um=-0.005, n_layers=12)
    _, T_ssp = solve_multilayer_eigh(eps_ssp, wls)
    T_ssp.mean().backward()
    grad_u = u0.grad.detach().clone()

    direction = torch.randn_like(u0)
    direction = direction / torch.linalg.norm(direction)
    dir_auto = float(torch.sum(grad_u * direction).item())
    h_fd = 1e-6
    with torch.no_grad():
        _, _, ep_ssp = ssp_1d_slanted_layers(u0.detach() + h_fd * direction, theta_sw_deg=82.0, cd_bias_um=-0.005, n_layers=12)
        _, _, em_ssp = ssp_1d_slanted_layers(u0.detach() - h_fd * direction, theta_sw_deg=82.0, cd_bias_um=-0.005, n_layers=12)
        _, Tp_ssp = solve_multilayer_eigh(ep_ssp, wls)
        _, Tm_ssp = solve_multilayer_eigh(em_ssp, wls)
        dir_fd = float((Tp_ssp.mean() - Tm_ssp.mean()).item() / (2.0 * h_fd))
    e_ssp = abs(dir_auto - dir_fd) / max(abs(dir_fd), 1e-30)
    bars_info = extract_bars_from_rho(rho_t)
    print(
        f"  SSP 1D directional FD rel_err = {e_ssp:.3e} | auto={dir_auto:.6f}, fd={dir_fd:.6f} | "
        f"bars={len(bars_info['bars'])}"
    )
    assert e_ssp < 1e-5
    torch.cuda.empty_cache()


def verify_staircase_and_meep_prism() -> None:
    print("\n=== 3. Staircase Convergence vs Exact Continuous-Trapezoid Meep Prism (80 deg) ===")
    wls = np.linspace(1.310, 1.370, 241)
    spectra = {}
    for L in (1, 4, 8, 16, 32):
        _, eps_l = build_trapezoid_dimer_eps_layers(
            w1=0.30, w2=0.24, theta_sw_deg=80.0, cd_bias_um=0.0, n_layers=L, anchor="top", device="cuda"
        )
        with torch.no_grad():
            _, T_l = solve_multilayer_eigh(eps_l, wls)
        spectra[L] = T_l.cpu().numpy()

    T32 = spectra[32]
    lam32 = float(wls[int(np.argmin(T32))])
    for L in (1, 4, 8, 16):
        rms_vs_32 = float(np.sqrt(np.mean((spectra[L] - T32) ** 2)))
        lam_l = float(wls[int(np.argmin(spectra[L]))])
        print(f"  L={L:2d} vs L=32: RMS(T)={rms_vs_32:.3e}, lam0={lam_l:.5f} um (d_lam={abs(lam_l-lam32)*1e3:.3f} nm)")
        if L == 16:
            assert rms_vs_32 < 1e-3, f"L=16 staircase RMS vs L=32 too large: {rms_vs_32}"

    meep_cache = RESULTS_DIR / "meep_trapezoid_canonical_80deg.json"
    if meep_cache.exists():
        cached = json.loads(meep_cache.read_text())
        if min(cached["wavelengths_um"]) > 1.325 or max(cached["wavelengths_um"]) < 1.365:
            meep_cache.unlink()
    if not meep_cache.exists():
        print("  Running Meep continuous-trapezoid Prism FDTD (resolution=80)...")
        cmd = [
            str(MEEP_PYTHON),
            str(ROOT_DIR / "src" / "photon_prime" / "benchmarks" / "meep_trapezoid.py"),
            "--out-json",
            str(meep_cache),
            "--w1",
            "0.30",
            "--w2",
            "0.24",
            "--theta-sw",
            "80.0",
            "--anchor",
            "top",
            "--wl-min",
            "1.310",
            "--wl-max",
            "1.370",
            "--nfreq",
            "151",
            "--resolution",
            "80",
            "--decay-threshold",
            "1e-7",
        ]
        subprocess.run(cmd, check=True)
    meep_data = json.loads(meep_cache.read_text())
    wl_mp = np.asarray(meep_data["wavelengths_um"], dtype=np.float64)
    T_mp = np.asarray(meep_data["T"], dtype=np.float64)
    lam_mp = float(wl_mp[int(np.argmin(T_mp))])

    T16_interp = np.interp(wl_mp, wls, spectra[16])
    lam16 = float(wls[int(np.argmin(spectra[16]))])
    # Fine grid search for exact sub-grid Yee dispersion shift around lam_mp - lam16
    shifts = np.linspace(-0.004, 0.004, 801)
    rms_list = [float(np.sqrt(np.mean((np.interp(wl_mp - s, wls, spectra[16]) - T_mp) ** 2))) for s in shifts]
    best_idx = int(np.argmin(rms_list))
    shift_um = float(shifts[best_idx])
    shift_pct = 100.0 * abs(shift_um) / lam16
    raw_rms = float(np.sqrt(np.mean((T16_interp - T_mp) ** 2)))
    aligned_rms = rms_list[best_idx]
    print(
        f"  Meep Prism (res={meep_data['resolution']}): E_err={meep_data['energy_error']:.2e}, "
        f"lam0_meep={lam_mp:.5f} um vs L16={lam16:.5f} um (Yee shift={shift_um*1e3:+.3f} nm, {shift_pct:.3f}%), "
        f"raw_RMS={raw_rms:.4f}, aligned_RMS={aligned_rms:.4f}"
    )
    assert shift_pct < 0.25, f"Meep wavelength shift {shift_pct:.3f}% >= 0.25%"
    assert aligned_rms < 0.015, f"Aligned RMS {aligned_rms:.4f} >= 0.015"
    torch.cuda.empty_cache()


if __name__ == "__main__":
    verify_solver_parity()
    verify_gradients_and_degeneracy()
    verify_staircase_and_meep_prism()
    print("\nALL MULTILAYER & SSP VERIFICATION CHECKS PASSED.")
