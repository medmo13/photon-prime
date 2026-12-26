"""Verification suite for complex angular t0(kx), zero-FP64 Ozaki parity, autodiff, and Meep FDTD imaging."""

from __future__ import annotations

import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from photon_prime.benchmarks.meep_edge_imaging import reconstruct_fdtd_image
from photon_prime.config import CanonicalGratingSpec, MEEP_PYTHON, RESULTS_DIR, ROOT_DIR
from photon_prime.gpu.multilayer_rcwa import (
    build_multibar_trapezoid_eps_layers,
    solve_multilayer_t0_angles,
    solve_multilayer_t0_angles_modefree,
    ssp_1d_slanted_layers,
)


def _run_edge_meep_subproc(
    mode: str,
    object_type: str,
    out_json: Path,
    out_npz: Path,
    n_cells: int = 40,
    resolution: int = 24,
    half_w: float = 10.0,
    beam_w: float = 16.0,
    air_ref_npz: Path | None = None,
) -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(ROOT_DIR / "src")
    cmd = [
        str(MEEP_PYTHON),
        "-m",
        "photon_prime.benchmarks.meep_edge_imaging",
        "--mode",
        mode,
        "--object-type",
        object_type,
        "--out-json",
        str(out_json),
        "--out-npz",
        str(out_npz),
        "--n-cells",
        str(n_cells),
        "--resolution",
        str(resolution),
        "--half-w",
        str(half_w),
        "--edge-w",
        "0.8",
        "--beam-w",
        str(beam_w),
    ]
    if air_ref_npz is not None:
        cmd.extend(["--air-ref-npz", str(air_ref_npz)])
    subprocess.run(cmd, check=True, env=env, cwd=str(ROOT_DIR))
    return json.loads(out_json.read_text())


def verify_complex_t0_and_ozaki() -> None:
    print("=== [Check 1] Complex t0(kx) Unitarity, Reciprocity & Zero-FP64 Ozaki Parity ===")
    spec = CanonicalGratingSpec(
        period_x=0.965, thickness=0.220, n_si=3.476, n_sub=1.444, n_air=1.000, fmmax_nx=256
    )
    wl0 = 1.550
    bars = [(0.5 * spec.period_x, 0.272)]
    sin_th = np.linspace(-0.14, 0.14, 29)

    _, eps_cpu = build_multibar_trapezoid_eps_layers(
        bars, theta_sw_deg=85.0, cd_bias_um=0.0, n_layers=16, anchor="top",
        spec=spec, max_order=16, nx=512, device="cpu",
    )
    with torch.no_grad():
        r0_c, t0_c, R_c, T_c = solve_multilayer_t0_angles(eps_cpu, wl0, sin_th, spec=spec)

    t0_ref = t0_c.numpy()
    r0_ref = r0_c.numpy()
    unit_err = float(np.max(np.abs(np.abs(t0_ref) ** 2 + np.abs(r0_ref) ** 2 - 1.0)))
    t0_tot_err = float(np.max(np.abs(np.abs(t0_ref) ** 2 - T_c.numpy())))
    recip_err = float(np.max(np.abs(t0_ref - t0_ref[::-1])))
    print(f"  eigh_f64 unitarity_err={unit_err:.3e}, |t0|^2-T_err={t0_tot_err:.3e}, reciprocity_err={recip_err:.3e}")
    assert unit_err < 1e-12, f"Unitarity violated: {unit_err}"
    assert t0_tot_err < 1e-12, f"Zeroth-order T mismatch: {t0_tot_err}"
    assert recip_err < 1e-12, f"Reciprocity violated: {recip_err}"

    # Zero-FP64 Triton INT8 Ozaki S8 vs FP32 baseline on RTX A500 CUDA
    with torch.no_grad():
        r0_oz, t0_oz, R_oz, T_oz = solve_multilayer_t0_angles_modefree(
            eps_cpu.cuda(), wl0, sin_th, spec=spec, mode="gpu_ozaki_int8", num_slices=8
        )
        r0_f32, t0_f32, R_f32, T_f32 = solve_multilayer_t0_angles_modefree(
            eps_cpu.cuda(), wl0, sin_th, spec=spec, mode="gpu_f32"
        )

    t0_oz_np = t0_oz.cpu().numpy()
    t0_f32_np = t0_f32.cpu().numpy()
    oz_complex_err = float(np.max(np.abs(t0_oz_np - t0_ref)))
    oz_real_err = float(np.max(np.abs(t0_oz_np.real - t0_ref.real)))
    oz_imag_err = float(np.max(np.abs(t0_oz_np.imag - t0_ref.imag)))
    oz_unit_err = float(np.max(np.abs(R_oz.cpu().numpy() + T_oz.cpu().numpy() - 1.0)))
    f32_complex_err = float(np.max(np.abs(t0_f32_np - t0_ref)))
    print(
        f"  gpu_ozaki_int8 (S=8): max|dt0|={oz_complex_err:.3e} (re={oz_real_err:.3e}, im={oz_imag_err:.3e}), "
        f"E_err={oz_unit_err:.3e}"
    )
    print(f"  gpu_f32 (fp32 only) : max|dt0|={f32_complex_err:.3e}")
    assert oz_complex_err < 1e-10, f"Ozaki S=8 complex parity failed: {oz_complex_err}"
    assert oz_real_err < 1e-10 and oz_imag_err < 1e-10
    assert oz_unit_err < 1e-10
    torch.cuda.empty_cache()


def verify_complex_autodiff() -> None:
    print("\n=== [Check 2] Complex Autodiff Gradient Parity (8-layer 85deg SSP -> t0) ===")
    spec = CanonicalGratingSpec(
        period_x=0.965, thickness=0.220, n_si=3.476, n_sub=1.444, n_air=1.000, fmmax_nx=256
    )
    wl0 = 1.550
    nx = spec.fmmax_nx
    x = (torch.arange(nx, dtype=torch.float64) + 0.5) * (spec.period_x / nx)
    d = torch.remainder(x - 0.5 * spec.period_x + 0.5 * spec.period_x, spec.period_x) - 0.5 * spec.period_x
    u0 = (2.0 * torch.tanh((0.5 * 0.275 - d.abs()) / 0.030)).clone().detach().requires_grad_(True)
    sin_th = torch.linspace(0.0, 0.14, 11, dtype=torch.float64)

    def _scalar_obj(u_in: torch.Tensor) -> torch.Tensor:
        u_sym = 0.5 * (u_in + torch.flip(u_in, [0]))
        _, _, eps_t = ssp_1d_slanted_layers(
            u_sym, theta_sw_deg=85.0, cd_bias_um=0.003, n_layers=8,
            filter_radius_um=0.065, anchor="top", spec=spec, max_order=10,
            beta_pre=16.0, beta_proj=32.0,
        )
        _, t0, _, _ = solve_multilayer_t0_angles(eps_t, wl0, sin_th, spec=spec)
        return torch.mean(t0.abs() ** 2) + torch.mean(t0.real * t0.imag)

    val = _scalar_obj(u0)
    val.backward()
    grad_u = u0.grad.detach().clone()

    torch.manual_seed(7)
    direction = torch.randn_like(u0)
    direction = direction / torch.linalg.norm(direction)
    dir_auto = float(torch.sum(grad_u * direction).item())

    h_fd = 1e-6
    with torch.no_grad():
        vp = float(_scalar_obj(u0.detach() + h_fd * direction).item())
        vm = float(_scalar_obj(u0.detach() - h_fd * direction).item())
        dir_fd = (vp - vm) / (2.0 * h_fd)

    rel_err = abs(dir_auto - dir_fd) / max(abs(dir_fd), 1e-12)
    print(f"  auto={dir_auto:.8f}, fd={dir_fd:.8f}, rel_err={rel_err:.3e}")
    assert np.isfinite(rel_err) and rel_err < 1e-5, f"Autodiff FD check failed: {rel_err}"


def verify_meep_refocusing_and_fresnel() -> None:
    print("\n=== [Check 3] Meep FDTD Refocusing, Phase-Cell Step, & Bare-Substrate Fresnel ===")
    vdir = RESULTS_DIR / "verify_exp05"
    vdir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_air_amp = ex.submit(
            _run_edge_meep_subproc, "air_ref", "amplitude_bar",
            vdir / "air_amp.json", vdir / "air_amp.npz", 40, 24, 10.0, 16.0,
        )
        f_air_ph = ex.submit(
            _run_edge_meep_subproc, "air_ref", "phase_cell",
            vdir / "air_ph.json", vdir / "air_ph.npz", 40, 24, 10.0, 18.0,
        )
        r_air_amp = f_air_amp.result()
        r_air_ph = f_air_ph.result()

    # Reuse saved FluxData & inc_flux from air_amp.npz on sub_ref
    r_sub_amp = _run_edge_meep_subproc(
        "sub_ref", "amplitude_bar",
        vdir / "sub_amp.json", vdir / "sub_amp.npz",
        40, 24, 10.0, 16.0, air_ref_npz=vdir / "air_amp.npz",
    )
    assert r_sub_amp.get("prism_z_straddle") is True

    # 3a. Bare-air amplitude bar refocusing check
    rec_amp = reconstruct_fdtd_image(
        vdir / "air_amp.npz", vdir / "air_amp.npz", na_max=0.140, norm_half_width_um=4.0
    )
    x_u = rec_amp["x_um"]
    dx = float(x_u[1] - x_u[0])
    na_x = 1.550 * np.fft.fftfreq(len(x_u), d=dx)
    ideal_obj = 0.5 * (np.tanh((10.0 - np.abs(x_u)) / 0.8) + 1.0)
    ideal_lp = np.fft.ifft(np.fft.fft(ideal_obj) * (np.abs(na_x) <= 0.140))
    i_ideal = np.abs(ideal_lp) ** 2
    i_rec = np.abs(rec_amp["e_in_rec"]) ** 2
    corr_amp = float(np.corrcoef(i_rec, i_ideal)[0, 1])
    print(f"  [3a Air amplitude_bar] refocus Pearson r vs NA-filtered ideal = {corr_amp:.5f}")
    assert corr_amp > 0.995, f"Amplitude bar refocusing correlation too low: {corr_amp}"

    # 3b. Bare-air phase-cell flatness + phase jump pi/2 check
    # Check full-propagating object plane (NA=0.75, before imaging lens pupil) for raw flatness & pi/2 step,
    # AND verify NA=0.140 pupil-filtered field agrees with analytical low-pass phase object.
    rec_ph_wide = reconstruct_fdtd_image(
        vdir / "air_ph.npz", vdir / "air_ph.npz", na_max=0.75, norm_half_width_um=4.0
    )
    x_p = rec_ph_wide["x_um"]
    e_ph_w = rec_ph_wide["e_in_rec"]
    i_ph_w = np.abs(e_ph_w) ** 2
    flat_std_pct = 100.0 * float(np.std(i_ph_w[np.abs(x_p) <= 10.0]) / np.mean(i_ph_w[np.abs(x_p) <= 10.0]))
    ang_in = float(np.angle(np.mean(e_ph_w[np.abs(x_p) <= 4.0])))
    ang_out = float(np.angle(np.mean(e_ph_w[(np.abs(x_p) >= 13.0) & (np.abs(x_p) <= 15.0)])))
    dphi = float((ang_in - ang_out + math.pi) % (2.0 * math.pi) - math.pi)
    dphi_err = abs(dphi - 0.5 * math.pi)

    rec_ph_na = reconstruct_fdtd_image(
        vdir / "air_ph.npz", vdir / "air_ph.npz", na_max=0.140, norm_half_width_um=4.0
    )
    dx_p = float(x_p[1] - x_p[0])
    na_p = 1.550 * np.fft.fftfreq(len(x_p), d=dx_p)
    ideal_ph = np.exp(-((x_p / 18.0) ** 6)) * np.exp(1j * 0.5 * math.pi * 0.5 * (np.tanh((10.0 - np.abs(x_p)) / 0.8) + 1.0))
    ideal_ph_lp = np.fft.ifft(np.fft.fft(ideal_ph) * (np.abs(na_p) <= 0.140))
    corr_ph_lp = float(np.corrcoef(np.abs(rec_ph_na["e_in_rec"]) ** 2, np.abs(ideal_ph_lp) ** 2)[0, 1])
    print(
        f"  [3b Air phase_cell] object-plane (NA=0.75) |x|<=10 CV={flat_std_pct:.2f}%, "
        f"dphi={dphi:.4f} rad (err={dphi_err:.4f} rad), pupil(0.14) Pearson r={corr_ph_lp:.5f}"
    )
    assert flat_std_pct < 3.5, f"Phase cell object-plane intensity not flat: {flat_std_pct}%"
    assert dphi_err < 0.05, f"Phase step mismatch: {dphi} vs {0.5*math.pi}"
    assert corr_ph_lp > 0.995, f"Pupil-filtered phase cell mismatch: {corr_ph_lp}"

    # 3c. Bare-substrate Fresnel check
    rec_sub = reconstruct_fdtd_image(
        vdir / "sub_amp.npz", vdir / "air_amp.npz", na_max=0.140, norm_half_width_um=4.0
    )
    i_sub_center = float(np.mean(rec_sub["i_fdtd"][np.abs(x_u) <= 4.0]))
    t_fresnel = 4.0 * 1.444 / ((1.0 + 1.444) ** 2)
    fresnel_err = abs(i_sub_center - t_fresnel)
    print(
        f"  [3c Bare SiO2 sub_ref] refocused I(0)={i_sub_center:.4f} vs Fresnel={t_fresnel:.4f} "
        f"(err={fresnel_err:.4f}, FDTD E_err={r_sub_amp['energy_error']:.2e})"
    )
    assert fresnel_err < 0.008, f"Substrate Fresnel mismatch: {fresnel_err}"
    assert r_sub_amp["energy_error"] < 0.01


def main() -> None:
    verify_complex_t0_and_ozaki()
    verify_complex_autodiff()
    verify_meep_refocusing_and_fresnel()
    print("\nALL EDGE-DETECTOR VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
