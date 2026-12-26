"""Verification suite for finite-aperture Meep FDTD, DFT fields, beam convolution, and GDSII DRC."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from photon_prime.config import MEEP_PYTHON, RESULTS_DIR, ROOT_DIR
from photon_prime.design import convolve_gaussian_beam_rcwa
from photon_prime.gpu.multilayer_rcwa import (
    build_multibar_trapezoid_eps_layers,
    solve_multilayer_eigh,
)

VENV_PYTHON = ROOT_DIR / ".venv" / "bin" / "python"


def _run_meep_finite_subproc(
    out_json: Path,
    bars_json: Path,
    n_cells: int,
    theta_sw: float,
    resolution: int,
    dft_wl: float | None = None,
    dft_npz: Path | None = None,
) -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(ROOT_DIR / "src")
    cmd = [
        str(MEEP_PYTHON),
        "-m",
        "photon_prime.benchmarks.meep_finite_array",
        "--out-json",
        str(out_json),
        "--n-cells",
        str(n_cells),
        "--bars-json",
        str(bars_json),
        "--theta-sw",
        str(theta_sw),
        "--anchor",
        "top",
        "--wl-min",
        "1.29",
        "--wl-max",
        "1.40",
        "--nfreq",
        "121",
        "--resolution",
        str(resolution),
        "--w0-frac",
        "0.30",
    ]
    if dft_wl is not None and dft_npz is not None:
        cmd.extend(["--dft-wl", str(dft_wl), "--dft-npz", str(dft_npz)])
    subprocess.run(cmd, check=True, env=env, cwd=str(ROOT_DIR))
    return json.loads(out_json.read_text())


def main() -> None:
    print("=== Verifying Finite-Aperture Meep FDTD, Parseval Beam Conv, and GDSII DRC ===")
    exp03 = json.loads((RESULTS_DIR / "exp03_sidewall_robust_metrics.json").read_text())
    fm_bars = exp03["panel_c"]["showcase"]["Full-Minimax"]["bars"]

    verify_dir = RESULTS_DIR / "verify_exp04"
    verify_dir.mkdir(parents=True, exist_ok=True)
    bars_path = verify_dir / "full_minimax_bars.json"
    bars_path.write_text(json.dumps({"bars": fm_bars}, indent=2))

    # 1. Meep finite-array closed-box energy conservation & resolution parity (N=10, sw=85 deg)
    r32 = _run_meep_finite_subproc(
        verify_dir / "finite_N10_sw85_res32.json",
        bars_path,
        n_cells=10,
        theta_sw=85.0,
        resolution=32,
    )
    dft_npz = verify_dir / "finite_N10_sw85_res40_dft.npz"
    r40 = _run_meep_finite_subproc(
        verify_dir / "finite_N10_sw85_res40.json",
        bars_path,
        n_cells=10,
        theta_sw=85.0,
        resolution=40,
        dft_wl=1.345,
        dft_npz=dft_npz,
    )

    for label, res in (("res=32", r32), ("res=40", r40)):
        R = np.asarray(res["R"])
        T = np.asarray(res["T"])
        S_side = np.asarray(res["S_side"])
        err = res["energy_error"]
        print(
            f"[Check 1 {label}] energy_err={err:.4e} | T_min={T.min():.4f} "
            f"@ {res['wavelengths_um'][int(np.argmin(T))]:.4f} um | S_side_max={S_side.max():.4f} | "
            f"t={res['runtime_sec']:.1f}s"
        )
        assert err < 0.01, f"{label} energy conservation failed: {err}"
        assert float(S_side.max()) > 0.02, f"Expected S_side > 0.02, got {S_side.max()}"
        assert float(R.min()) >= -1e-4 and float(T.min()) >= -1e-4

    wl32 = float(r32["wavelengths_um"][int(np.argmin(r32["T"]))])
    wl40 = float(r40["wavelengths_um"][int(np.argmin(r40["T"]))])
    tm32 = float(min(r32["T"]))
    tm40 = float(min(r40["T"]))
    d_wl = abs(wl40 - wl32)
    d_tm = abs(tm40 - tm32)
    print(f"[Check 1 Parity] |d_lam_min|={d_wl*1e3:.2f} nm | |d_T_min|={d_tm:.4f}")
    assert d_wl < 0.003, f"Resolution shift too large: {d_wl}"
    assert d_tm < 0.02, f"Resolution T_min shift too large: {d_tm}"

    # 2. DFT near-field snapshot check
    dft = np.load(dft_npz)
    ez_abs = dft["ez_abs"]
    eps = dft["eps"]
    print(f"[Check 2 DFT] ez_abs shape={ez_abs.shape}, max={ez_abs.max():.4f}, eps range=[{eps.min():.2f}, {eps.max():.2f}]")
    assert ez_abs.ndim == 2 and ez_abs.shape == eps.shape
    assert np.all(np.isfinite(ez_abs)) and np.all(np.isfinite(eps))
    assert float(ez_abs.max()) > 0.0

    # 3. Parseval angular-spectrum RCWA convolution check
    wls = np.linspace(1.29, 1.40, 111)
    ang_deg = np.linspace(0.0, 12.0, 25)
    ang_rad = np.radians(ang_deg)
    _, eps_t = build_multibar_trapezoid_eps_layers(
        fm_bars, theta_sw_deg=85.0, cd_bias_um=0.0, n_layers=16, anchor="top", max_order=16, device="cpu"
    )
    t_rows = []
    with torch.no_grad():
        for th in ang_rad:
            _, t_w = solve_multilayer_eigh(eps_t, wls, polar_angle_rad=float(th))
            t_rows.append(t_w.numpy())
    t_aw = np.stack(t_rows, axis=0)
    t_wide = convolve_gaussian_beam_rcwa(wls, ang_rad, t_aw, w0_um=500.0)
    t_narrow = convolve_gaussian_beam_rcwa(wls, ang_rad, t_aw, w0_um=2.7)
    diff_wide = float(np.max(np.abs(t_wide - t_aw[0])))
    print(f"[Check 3 Parseval Conv] wide-beam diff vs 0deg={diff_wide:.2e} | narrow T_min={t_narrow.min():.4f} (0deg={t_aw[0].min():.4f})")
    assert np.all((t_narrow >= -1e-6) & (t_narrow <= 1.0 + 1e-6))
    assert diff_wide < 1e-3

    # 4. GDSII export, read-back DRC, and 1 nm grid-snap RCWA round-trip check
    designs_in = {"Full-Minimax": {"bars": fm_bars}}
    designs_json = verify_dir / "gds_designs.json"
    designs_json.write_text(json.dumps(designs_in, indent=2))
    out_gds = verify_dir / "verify_chip.gds"
    out_drc = verify_dir / "verify_drc_report.json"

    env_v = os.environ.copy()
    env_v["OMP_NUM_THREADS"] = "1"
    env_v["OPENBLAS_NUM_THREADS"] = "1"
    env_v["PYTHONPATH"] = str(ROOT_DIR / "src")
    subprocess.run(
        [
            str(VENV_PYTHON),
            "-m",
            "photon_prime.design.gds_export",
            "--designs-json",
            str(designs_json),
            "--out-gds",
            str(out_gds),
            "--out-report",
            str(out_drc),
            "--n-cells",
            "50",
        ],
        check=True,
        env=env_v,
        cwd=str(ROOT_DIR),
    )

    drc = json.loads(out_drc.read_text())
    fm_drc = drc["designs"]["Full-Minimax"]
    print(
        f"[Check 4 GDS DRC] pass={drc['drc_pass']} | polys={fm_drc['polygon_count']} | "
        f"overlap={fm_drc['overlap_area_um2']:.2e} | min_bar={fm_drc['min_bar_nm']:.1f}nm | "
        f"min_gap={fm_drc['min_gap_nm']:.1f}nm | snap_err={fm_drc['max_snap_err_nm']:.3f}nm"
    )
    assert drc["drc_pass"] is True
    assert fm_drc["overlap_area_um2"] < 1e-9
    assert fm_drc["min_bar_nm"] >= 60.0 and fm_drc["min_gap_nm"] >= 60.0
    assert fm_drc["max_snap_err_nm"] <= 0.5001

    snapped_bars = fm_drc["snapped_bars"]
    _, eps_snap = build_multibar_trapezoid_eps_layers(
        snapped_bars, theta_sw_deg=85.0, cd_bias_um=0.0, n_layers=16, anchor="top", max_order=16, device="cpu"
    )
    with torch.no_grad():
        _, t_snap = solve_multilayer_eigh(eps_snap, wls, polar_angle_rad=0.0)
    diff_snap = t_snap.numpy() - t_aw[0]
    rt_rms = float(np.sqrt(np.mean(diff_snap**2)))
    rt_max = float(np.max(np.abs(diff_snap)))
    print(f"[Check 4 GDS Round-Trip RCWA] rms={rt_rms:.3e} | max={rt_max:.3e}")
    assert rt_rms < 5e-3
    assert rt_max < 2e-2

    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
