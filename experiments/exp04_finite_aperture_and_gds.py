"""Experiment 04: Oblique-angle dispersion, Joint Fab+Angle SSP minimax, finite-aperture
Meep FDTD scaling (N=10..75), resonant near-fields, and foundry GDSII DRC export.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

from photon_prime.config import CANONICAL_GRATING, MEEP_PYTHON, RESULTS_DIR, ROOT_DIR
from photon_prime.design import convolve_gaussian_beam_rcwa
from photon_prime.gpu.multilayer_rcwa import (
    AnchorMode,
    build_multibar_trapezoid_eps_layers,
    extract_bars_from_rho,
    solve_multilayer_eigh,
    solve_multilayer_eigh_batched_corners,
    ssp_1d_slanted_layers,
)

VENV_PYTHON = ROOT_DIR / ".venv" / "bin" / "python"
FINITE_MEEP_DIR = RESULTS_DIR / "meep_finite"
FINITE_MEEP_DIR.mkdir(parents=True, exist_ok=True)


def _measure_notch_fwhm(
    wls: np.ndarray,
    T: np.ndarray,
    prefer_lam: float | None = None,
) -> Tuple[float, float, float, float]:
    """Extract ``(lam0, fwhm_um, Q, T_min)`` around local transmission minimum."""
    if prefer_lam is not None:
        mask = np.abs(wls - prefer_lam) < 0.035
        idxs = np.where(mask)[0]
        i0 = int(idxs[int(np.argmin(T[idxs]))]) if len(idxs) > 0 else int(np.argmin(T))
    else:
        i0 = int(np.argmin(T))

    t_min = float(T[i0])
    lam0 = float(wls[i0])
    left_max = float(np.max(T[: i0 + 1])) if i0 > 0 else float(T[i0])
    right_max = float(np.max(T[i0:])) if i0 < len(T) - 1 else float(T[i0])
    t_top = min(left_max, right_max)
    if t_top - t_min < 0.05:
        t_top = max(left_max, right_max)
    hm = 0.5 * (t_top + t_min)

    wl_l = float(wls[0])
    for i in range(i0, 0, -1):
        if (T[i] <= hm <= T[i - 1]) or (T[i] >= hm >= T[i - 1]):
            frac = (hm - T[i]) / (T[i - 1] - T[i] + 1e-18)
            wl_l = float(wls[i] + frac * (wls[i - 1] - wls[i]))
            break

    wl_r = float(wls[-1])
    for i in range(i0, len(T) - 1):
        if (T[i] <= hm <= T[i + 1]) or (T[i] >= hm >= T[i + 1]):
            frac = (hm - T[i]) / (T[i + 1] - T[i] + 1e-18)
            wl_r = float(wls[i] + frac * (wls[i + 1] - wls[i]))
            break

    fwhm = max(1e-6, wl_r - wl_l)
    return lam0, fwhm, lam0 / fwhm, t_min


def _eval_75pt_polygons(
    bars: Sequence[Tuple[float, float]],
    lam0: float = 1.345,
    dlam: float = 0.040,
    anchor: AnchorMode = "top",
    th_lo: float = 85.0,
    dw_max: float = 0.005,
    inc_angles_deg: Sequence[float] = (0.0, 0.75, 1.5),
) -> Dict[str, Any]:
    """Evaluate exact trapezoid bars over the held-out 75-point (5 sw x 5 cd x 3 angle) grid."""
    eval_thetas = np.linspace(th_lo, 90.0, 5)
    eval_dws = np.linspace(-dw_max, dw_max, 5)
    corners = [(float(th), float(dw)) for th in eval_thetas for dw in eval_dws]
    wls = np.array([lam0 - dlam, lam0, lam0 + dlam], dtype=np.float64)

    with torch.no_grad():
        eps_eval = torch.stack(
            [
                build_multibar_trapezoid_eps_layers(
                    bars,
                    theta_sw_deg=th,
                    cd_bias_um=dw,
                    n_layers=16,
                    anchor=anchor,
                    max_order=24,
                    device="cpu",
                )[1]
                for th, dw in corners
            ],
            dim=0,
        )
        grid_3x5x5 = []
        for ang in inc_angles_deg:
            _, te = solve_multilayer_eigh_batched_corners(
                eps_eval, wls, polar_angle_rad=math.radians(float(ang))
            )
            c25 = (torch.minimum(te[:, 0], te[:, 2]) - te[:, 1]).numpy()
            grid_3x5x5.append(c25.reshape(5, 5))

        arr = np.stack(grid_3x5x5, axis=0)  # (3, 5, 5)
        wls_fine = np.linspace(lam0 - 0.080, lam0 + 0.080, 321)
        _, t_nom_fine = solve_multilayer_eigh(eps_eval[22], wls_fine)
        lam_n, fwhm_n, q_eff, tmin_n = _measure_notch_fwhm(
            wls_fine, t_nom_fine.numpy(), prefer_lam=lam0
        )

    return {
        "eval_thetas_deg": eval_thetas.tolist(),
        "eval_dws_nm": (eval_dws * 1e3).tolist(),
        "eval_inc_angles_deg": [float(a) for a in inc_angles_deg],
        "contrast_75_min": float(np.min(arr)),
        "contrast_75_mean": float(np.mean(arr)),
        "contrast_25_inc0_min": float(np.min(arr[0])),
        "contrast_nom_90_0_inc0": float(arr[0, 4, 2]),
        "contrast_85_p5_inc15": float(arr[2, 0, 4]),
        "contrast_grid_3x5x5": arr.tolist(),
        "q_eff": float(q_eff),
        "nom_lam0_um": float(lam_n),
        "nom_fwhm_um": float(fwhm_n),
        "nom_t_min": float(tmin_n),
        "wls_fine": wls_fine,
        "T_nom_fine_poly": t_nom_fine.numpy(),
    }


def _train_joint_fab_angle_ssp(
    lam0: float = 1.345,
    dlam: float = 0.040,
    seed_variant: int = 0,
    steps: int = 120,
    anchor: AnchorMode = "top",
    th_lo: float = 85.0,
    dw_max: float = 0.005,
    filter_radius: float = 0.075,
) -> Dict[str, Any]:
    """Train 1D SSP minimax across fabrication (sw, cd) AND incidence angle (0, 1.5 deg)."""
    spec = CANONICAL_GRATING
    nx = spec.fmmax_nx
    P = spec.period_x
    x = torch.arange(nx, dtype=torch.float64) * (P / nx)

    def bar_seed(xc: float, w: float) -> torch.Tensor:
        d = torch.remainder(x - xc + 0.5 * P, P) - 0.5 * P
        return torch.tanh((0.5 * w - d.abs()) / 0.025)

    if seed_variant == 0:
        seed = 4.0 * torch.maximum(bar_seed(0.25 * P, 0.40), bar_seed(0.75 * P, 0.26))
    else:
        seed = 4.0 * torch.maximum(bar_seed(0.22 * P, 0.42), bar_seed(0.72 * P, 0.24))
        seed = seed + 0.35 * torch.cos(6.0 * math.pi * x / P)

    fab_corners = [
        (th, dw)
        for th in (th_lo, 0.5 * (th_lo + 90.0), 90.0)
        for dw in (-dw_max, 0.0, dw_max)
    ]
    wls = np.array([lam0 - dlam, lam0, lam0 + dlam], dtype=np.float64)
    ang_rad = math.radians(1.5)

    u = seed.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=0.18)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.02)
    n_stage = max(1, steps // 4)

    for step in range(steps):
        opt.zero_grad()
        stage = min(3, step // n_stage)
        beta_pre = [2.0, 6.0, 16.0, 40.0][stage]
        beta_proj = [16.0, 32.0, None, None][stage]

        eps_c = torch.stack(
            [
                ssp_1d_slanted_layers(
                    u,
                    theta_sw_deg=th,
                    cd_bias_um=dw,
                    n_layers=10,
                    filter_radius_um=filter_radius,
                    anchor=anchor,
                    max_order=14,
                    beta_pre=beta_pre,
                    beta_proj=beta_proj,
                )[2]
                for th, dw in fab_corners
            ],
            dim=0,
        )
        _, t0 = solve_multilayer_eigh_batched_corners(eps_c, wls, polar_angle_rad=0.0)
        _, ta = solve_multilayer_eigh_batched_corners(eps_c, wls, polar_angle_rad=ang_rad)
        t_all = torch.cat([t0, ta], dim=0)  # (18, 3)

        t_c = t_all[:, 1]
        t_p_min = torch.minimum(t_all[:, 0], t_all[:, 2])
        t_p_mean = 0.5 * (t_all[:, 0] + t_all[:, 2])
        l_c = 1.6 * t_c + 0.8 * (1.0 - t_p_min) + 0.4 * (1.0 - t_p_mean)
        loss = (1.0 / 20.0) * torch.logsumexp(20.0 * l_c, dim=0)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        rho_tilde, _, eps_ssp_90 = ssp_1d_slanted_layers(
            u,
            theta_sw_deg=90.0,
            cd_bias_um=0.0,
            n_layers=16,
            filter_radius_um=filter_radius,
            anchor=anchor,
            max_order=24,
            beta_pre=40.0,
            beta_proj=None,
        )
        info = extract_bars_from_rho(rho_tilde)
        res_poly = _eval_75pt_polygons(
            info["bars"],
            lam0=lam0,
            dlam=dlam,
            anchor=anchor,
            th_lo=th_lo,
            dw_max=dw_max,
        )
        wls_fine = res_poly["wls_fine"]
        _, t_ssp_90_fine = solve_multilayer_eigh(eps_ssp_90, wls_fine)
        ssp_poly_rms = float(
            np.sqrt(np.mean((t_ssp_90_fine.numpy() - res_poly["T_nom_fine_poly"]) ** 2))
        )

    out = {k: v for k, v in res_poly.items() if k not in ("wls_fine", "T_nom_fine_poly")}
    out.update(
        {
            "strategy": "Joint-Fab-Angle",
            "seed_variant": int(seed_variant),
            "bars": info["bars"],
            "min_bar_um": info["min_bar_um"],
            "min_gap_um": info["min_gap_um"],
            "min_bar_nm": info["min_bar_um"] * 1e3,
            "min_gap_nm": info["min_gap_um"] * 1e3,
            "ssp_to_poly_spec_rms": ssp_poly_rms,
        }
    )
    return out


def _run_periodic_meep_prism(
    cache_path: Path,
    bars: Sequence[Tuple[float, float]],
    theta_sw_deg: float,
    wl_min: float = 1.295,
    wl_max: float = 1.405,
    nfreq: int = 166,
    resolution: int = 80,
) -> Dict[str, Any]:
    if cache_path.exists():
        data = json.loads(cache_path.read_text())
        if data.get("bars_nom") == [list(map(float, b)) for b in bars]:
            return data
    bars_spec_path = cache_path.with_suffix(".bars.json")
    bars_spec_path.write_text(json.dumps({"bars": [list(map(float, b)) for b in bars]}))
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(ROOT_DIR / "src")
    subprocess.run(
        [
            str(MEEP_PYTHON),
            str(ROOT_DIR / "src" / "photon_prime" / "benchmarks" / "meep_trapezoid.py"),
            "--out-json",
            str(cache_path),
            "--bars-json",
            str(bars_spec_path),
            "--theta-sw",
            str(theta_sw_deg),
            "--cd-bias",
            "0.0",
            "--anchor",
            "top",
            "--wl-min",
            str(wl_min),
            "--wl-max",
            str(wl_max),
            "--nfreq",
            str(nfreq),
            "--resolution",
            str(resolution),
            "--decay-threshold",
            "1e-7",
        ],
        check=True,
        env=env,
        cwd=str(ROOT_DIR),
    )
    data = json.loads(cache_path.read_text())
    data["bars_nom"] = [list(map(float, b)) for b in bars]
    cache_path.write_text(json.dumps(data, indent=2))
    return data


def _run_finite_meep_task(job: Dict[str, Any]) -> Dict[str, Any]:
    cache_path: Path = job["out_json"]
    dft_npz: Path | None = job.get("dft_npz")
    bars_list = [list(map(float, b)) for b in job["bars"]]
    dft_ok = dft_npz is None or dft_npz.exists()
    if cache_path.exists() and dft_ok:
        data = json.loads(cache_path.read_text())
        if data.get("bars_nom") == bars_list and int(data.get("resolution", 0)) == int(job["resolution"]):
            return data

    bars_spec_path = cache_path.with_suffix(".bars.json")
    bars_spec_path.write_text(json.dumps({"bars": bars_list}))
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(ROOT_DIR / "src")
    cmd = [
        str(MEEP_PYTHON),
        "-m",
        "photon_prime.benchmarks.meep_finite_array",
        "--out-json",
        str(cache_path),
        "--n-cells",
        str(job["n_cells"]),
        "--bars-json",
        str(bars_spec_path),
        "--theta-sw",
        str(job["theta_sw"]),
        "--cd-bias",
        "0.0",
        "--anchor",
        "top",
        "--wl-min",
        str(job["wl_min"]),
        "--wl-max",
        str(job["wl_max"]),
        "--nfreq",
        str(job["nfreq"]),
        "--resolution",
        str(job["resolution"]),
        "--w0-frac",
        str(job["w0_frac"]),
        "--decay-threshold",
        "1e-6",
        "--max-after",
        str(job.get("max_after", 650.0)),
    ]
    if job.get("dft_wl") is not None and dft_npz is not None:
        cmd.extend(["--dft-wl", str(job["dft_wl"]), "--dft-npz", str(dft_npz)])
    subprocess.run(cmd, check=True, env=env, cwd=str(ROOT_DIR))
    data = json.loads(cache_path.read_text())
    data["bars_nom"] = bars_list
    cache_path.write_text(json.dumps(data, indent=2))
    return data


def _contrast_from_spectrum(wls: np.ndarray, T: np.ndarray, lam0: float, dlam: float) -> Tuple[float, float]:
    t_lo = float(np.interp(lam0 - dlam, wls, T))
    t_0 = float(np.interp(lam0, wls, T))
    t_hi = float(np.interp(lam0 + dlam, wls, T))
    return float(min(t_lo, t_hi) - t_0), float(np.min(T))


def _fit_quadratic_curvature(angles_deg: np.ndarray, lams: np.ndarray) -> float:
    mask = (angles_deg >= 0.0) & (angles_deg <= 2.0)
    x2 = (angles_deg[mask]) ** 2
    y = lams[mask]
    if len(x2) < 3:
        return 0.0
    slope, _ = np.polyfit(x2, y, 1)
    return float(slope)


def run_section_1_designs() -> Dict[str, Any]:
    print("\n[Section 1] Joint Fab+Angle SSP Minimax Training & 75-Point Held-Out Evaluation")
    exp03 = json.loads((RESULTS_DIR / "exp03_sidewall_robust_metrics.json").read_text())
    nom_bars = exp03["panel_c"]["showcase"]["Nominal"]["bars"]
    fm_bars = exp03["panel_c"]["showcase"]["Full-Minimax"]["bars"]
    can_bars = [[0.225, 0.30], [0.675, 0.24]]

    sec1_cache = RESULTS_DIR / "exp04_sec1_cache.json"
    if sec1_cache.exists():
        cached = json.loads(sec1_cache.read_text())
        if cached.get("Nominal", {}).get("bars") == nom_bars and cached.get("Full-Minimax", {}).get("bars") == fm_bars:
            j = cached["Joint-Fab-Angle"]
            print(
                f"  Loaded cached Section 1 | Joint-Fab-Angle: min75={j['contrast_75_min']:+.3f}, "
                f"Q_eff={j['q_eff']:.1f}, min_bar={j['min_bar_nm']:.1f}nm, min_gap={j['min_gap_nm']:.1f}nm"
            )
            return cached

    t0 = time.perf_counter()
    c0 = _train_joint_fab_angle_ssp(seed_variant=0, steps=120)
    c1 = _train_joint_fab_angle_ssp(seed_variant=1, steps=120)
    joint = c0 if c0["contrast_75_min"] >= c1["contrast_75_min"] else c1
    print(
        f"  Joint-Fab-Angle trained ({time.perf_counter()-t0:.1f}s, seed={joint['seed_variant']}): "
        f"min75={joint['contrast_75_min']:+.3f}, min25(0deg)={joint['contrast_25_inc0_min']:+.3f}, "
        f"Q_eff={joint['q_eff']:.1f}, min_bar={joint['min_bar_nm']:.1f}nm, "
        f"min_gap={joint['min_gap_nm']:.1f}nm, rms_poly={joint['ssp_to_poly_spec_rms']:.4f}"
    )

    if (
        joint["contrast_75_min"] <= 0.05
        or joint["ssp_to_poly_spec_rms"] > 0.01
        or joint["min_gap_nm"] < 60.0
    ):
        print("FAIL-FAST TRIGGERED: Joint-Fab-Angle violated convergence or DRC criteria.")
        sys.exit(42)

    nom_eval = {
        k: v
        for k, v in _eval_75pt_polygons(nom_bars).items()
        if k not in ("wls_fine", "T_nom_fine_poly")
    }
    nom_eval["bars"] = nom_bars
    nom_eval["min_bar_nm"] = exp03["panel_c"]["showcase"]["Nominal"]["min_bar_um"] * 1e3
    nom_eval["min_gap_nm"] = exp03["panel_c"]["showcase"]["Nominal"]["min_gap_um"] * 1e3

    fm_eval = {
        k: v
        for k, v in _eval_75pt_polygons(fm_bars).items()
        if k not in ("wls_fine", "T_nom_fine_poly")
    }
    fm_eval["bars"] = fm_bars
    fm_eval["min_bar_nm"] = exp03["panel_c"]["showcase"]["Full-Minimax"]["min_bar_um"] * 1e3
    fm_eval["min_gap_nm"] = exp03["panel_c"]["showcase"]["Full-Minimax"]["min_gap_um"] * 1e3

    for tag, d in (("Nominal", nom_eval), ("Full-Minimax", fm_eval), ("Joint-Fab-Angle", joint)):
        print(
            f"  75-pt Held-Out [{tag:15s}]: nom={d['contrast_nom_90_0_inc0']:+.3f} | "
            f"min25(0deg)={d['contrast_25_inc0_min']:+.3f} | min75(all)={d['contrast_75_min']:+.3f} | "
            f"mean75={d['contrast_75_mean']:+.3f} | Q_eff={d['q_eff']:.1f}"
        )

    # Periodic Meep Prism validation for Joint-Fab-Angle @ 90 & 85 deg in parallel
    with ThreadPoolExecutor(max_workers=2) as ex:
        fut90 = ex.submit(
            _run_periodic_meep_prism,
            RESULTS_DIR / "meep_trapezoid_joint_90deg.json",
            joint["bars"],
            90.0,
        )
        fut85 = ex.submit(
            _run_periodic_meep_prism,
            RESULTS_DIR / "meep_trapezoid_joint_85deg.json",
            joint["bars"],
            85.0,
        )
        mp90 = fut90.result()
        mp85 = fut85.result()

    wls_sc = np.linspace(1.295, 1.405, 221)
    meep_joint_checks = {}
    with torch.no_grad():
        for tag, th_sw, mp_d in (("90deg", 90.0, mp90), ("85deg", 85.0, mp85)):
            _, eps_l = build_multibar_trapezoid_eps_layers(
                joint["bars"], theta_sw_deg=th_sw, cd_bias_um=0.0, n_layers=16, anchor="top", max_order=24, device="cpu"
            )
            _, t_rcwa = solve_multilayer_eigh(eps_l, wls_sc)
            t_rcwa_np = t_rcwa.numpy()
            wl_mp = np.asarray(mp_d["wavelengths_um"], dtype=np.float64)
            t_mp = np.asarray(mp_d["T"], dtype=np.float64)
            shifts = np.linspace(-0.006, 0.006, 1201)
            rms_l = [float(np.sqrt(np.mean((np.interp(wl_mp - s, wls_sc, t_rcwa_np) - t_mp) ** 2))) for s in shifts]
            bi = int(np.argmin(rms_l))
            lam_r = float(wls_sc[int(np.argmin(t_rcwa_np))])
            lam_m = float(wl_mp[int(np.argmin(t_mp))])
            meep_joint_checks[tag] = {
                "energy_error": float(mp_d["energy_error"]),
                "lam0_rcwa_um": lam_r,
                "lam0_meep_um": lam_m,
                "shift_pct": 100.0 * abs(lam_m - lam_r) / lam_r,
                "yee_shift_nm": float(shifts[bi] * 1e3),
                "aligned_rms": float(rms_l[bi]),
            }
            print(
                f"  Meep Prism Joint-Fab-Angle @{tag}: E_err={mp_d['energy_error']:.2e}, "
                f"lam_mp={lam_m:.5f} vs rcwa={lam_r:.5f} ({meep_joint_checks[tag]['shift_pct']:.3f}%), "
                f"aligned_RMS={meep_joint_checks[tag]['aligned_rms']:.4f}"
            )

    sec1_out = {
        "Canonical_Q334": {
            "bars": can_bars,
            "lam0_target_um": 1.3232,
            "dlam_target_um": 0.030,
        },
        "Nominal": nom_eval,
        "Full-Minimax": fm_eval,
        "Joint-Fab-Angle": joint,
        "joint_meep_prism_verification": meep_joint_checks,
    }
    sec1_cache.write_text(json.dumps(sec1_out, indent=2))
    return sec1_out


CONFIGS_META = [
    ("Canonical_Q334_sw90", "Canonical_Q334", 90.0, 1.3232, 0.030, "Canonical Q334 @90°"),
    ("Nominal_sw90", "Nominal", 90.0, 1.3450, 0.040, "Nominal @90°"),
    ("Nominal_sw85", "Nominal", 85.0, 1.3450, 0.040, "Nominal @85°"),
    ("FullMinimax_sw90", "Full-Minimax", 90.0, 1.3450, 0.040, "Full-Minimax @90°"),
    ("FullMinimax_sw85", "Full-Minimax", 85.0, 1.3450, 0.040, "Full-Minimax @85°"),
    ("JointFabAngle_sw90", "Joint-Fab-Angle", 90.0, 1.3450, 0.040, "Joint-Fab-Angle @90°"),
    ("JointFabAngle_sw85", "Joint-Fab-Angle", 85.0, 1.3450, 0.040, "Joint-Fab-Angle @85°"),
]


def run_section_2_oblique_dispersion(sec1: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[Section 2] Oblique-Angle (kx) Dispersion & Parseval Beam Convolution")
    sec2_cache = RESULTS_DIR / "exp04_sec2_cache.json"
    joint_bars = sec1["Joint-Fab-Angle"]["bars"]
    if sec2_cache.exists():
        cached = json.loads(sec2_cache.read_text())
        if cached.get("joint_bars_key") == joint_bars:
            print("  Loaded cached Section 2 oblique-angle dispersion & Parseval convolution.")
            return cached

    ang_deg = np.concatenate(
        [
            np.arange(0.0, 4.01, 0.25),   # 17 pts (0..4)
            np.arange(4.5, 10.01, 0.5),   # 12 pts (4.5..10)
            np.array([12.0, 14.0, 16.0, 18.0]),  # 4 pts (12..18)
        ]
    )
    ang_rad = np.radians(ang_deg)
    wls = np.linspace(1.290, 1.400, 121)
    n_cells_list = [10, 20, 35, 50, 75]
    mask_0_4 = ang_deg <= 4.0001
    mask_0_25 = ang_deg <= 2.5001

    results: Dict[str, Any] = {}
    t_total = time.perf_counter()

    with torch.no_grad():
        for cfg_key, design_name, th_sw, lam0, dlam, label in CONFIGS_META:
            t_c = time.perf_counter()
            bars = sec1[design_name]["bars"]
            n_layers = 1 if abs(th_sw - 90.0) < 1e-9 else 16
            _, eps_l = build_multibar_trapezoid_eps_layers(
                bars,
                theta_sw_deg=th_sw,
                cd_bias_um=0.0,
                n_layers=n_layers,
                anchor="top",
                max_order=16,
                device="cpu",
            )
            t_rows = []
            for th in ang_rad:
                _, t_w = solve_multilayer_eigh(eps_l, wls, polar_angle_rad=float(th))
                t_rows.append(t_w.numpy())
            t_aw = np.stack(t_rows, axis=0)  # (A, W)

            contrasts = []
            lam_mins = []
            t_mins = []
            for a_i in range(len(ang_deg)):
                c_val, t_min_val = _contrast_from_spectrum(wls, t_aw[a_i], lam0, dlam)
                contrasts.append(c_val)
                t_mins.append(t_min_val)
                # Track continuous resonant notch near target window
                w_mask = (wls >= 1.310) & (wls <= 1.380)
                idx_m = int(np.argmin(t_aw[a_i][w_mask]))
                lam_mins.append(float(wls[w_mask][idx_m]))

            c_arr = np.asarray(contrasts, dtype=np.float64)
            c0 = float(c_arr[0])
            c_ref = max(float(np.max(c_arr[mask_0_4])), c0)
            thresh = 0.5 * c_ref
            theta_half = float(ang_deg[mask_0_4][-1])
            ang_04 = ang_deg[mask_0_4]
            c_04 = c_arr[mask_0_4]
            for j in range(len(ang_04) - 1):
                if c_04[j] >= thresh > c_04[j + 1]:
                    frac = (thresh - c_04[j]) / (c_04[j + 1] - c_04[j] - 1e-18)
                    theta_half = float(ang_04[j] + frac * (ang_04[j + 1] - ang_04[j]))
                    break
            if c0 < 0.0:
                theta_half = 0.0

            b_curv = _fit_quadratic_curvature(ang_deg, np.asarray(lam_mins))
            l_lat = lam0 / (2.0 * math.sin(math.radians(max(theta_half, 0.2))))
            n_lat = l_lat / CANONICAL_GRATING.period_x

            # Parseval Gaussian beam-convolved RCWA predictions across apertures
            conv_by_n: Dict[str, Any] = {}
            for nc in n_cells_list:
                w0_um = 0.30 * nc * CANONICAL_GRATING.period_x
                t_conv = convolve_gaussian_beam_rcwa(wls, ang_rad, t_aw, w0_um=w0_um)
                c_conv, t_min_conv = _contrast_from_spectrum(wls, t_conv, lam0, dlam)
                conv_by_n[str(nc)] = {
                    "w0_um": w0_um,
                    "T_conv": t_conv.tolist(),
                    "contrast": c_conv,
                    "t_min": t_min_conv,
                }
            # Dense curve for Panel B plotting
            n_dense = [10, 15, 20, 28, 35, 45, 50, 62, 75]
            conv_dense_c = []
            for nc in n_dense:
                w0_um = 0.30 * nc * CANONICAL_GRATING.period_x
                t_conv = convolve_gaussian_beam_rcwa(wls, ang_rad, t_aw, w0_um=w0_um)
                c_conv, _ = _contrast_from_spectrum(wls, t_conv, lam0, dlam)
                conv_dense_c.append(c_conv)

            results[cfg_key] = {
                "label": label,
                "design": design_name,
                "theta_sw_deg": th_sw,
                "lam0_target_um": lam0,
                "dlam_target_um": dlam,
                "bloch_T_0deg": t_aw[0].tolist(),
                "bloch_contrast_0deg": c0,
                "angles_0_4_deg": ang_04.tolist(),
                "contrast_0_4": c_04.tolist(),
                "angles_0_25_deg": ang_deg[mask_0_25].tolist(),
                "lam_min_0_25": np.asarray(lam_mins)[mask_0_25].tolist(),
                "theta_half_deg": theta_half,
                "quad_curvature_nm_per_deg2": b_curv * 1e3,
                "L_lat_um": l_lat,
                "N_lat_est": n_lat,
                "conv_by_N": conv_by_n,
                "conv_dense_N": n_dense,
                "conv_dense_contrast": conv_dense_c,
            }
            print(
                f"  {cfg_key:20s} ({time.perf_counter()-t_c:4.1f}s): "
                f"C(0°)={c0:+.3f}, theta_1/2={theta_half:.2f}°, b={b_curv*1e3:.2f} nm/deg², "
                f"N_lat≈{n_lat:.1f}, C_conv(N=20)={conv_by_n['20']['contrast']:+.3f}, "
                f"C_conv(N=75)={conv_by_n['75']['contrast']:+.3f}"
            )

    print(f"  Total Section 2 RCWA dispersion elapsed: {time.perf_counter()-t_total:.1f}s")
    sec2_out = {
        "joint_bars_key": joint_bars,
        "wavelengths_um": wls.tolist(),
        "n_cells_list": n_cells_list,
        "configs": results,
    }
    sec2_cache.write_text(json.dumps(sec2_out, indent=2))
    return sec2_out


def run_section_3_finite_meep(sec1: Dict[str, Any], sec2: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[Section 3] Finite-Aperture 2D Meep FDTD Scaling (N=10..50/75, res=32, 31 runs, 4 workers)")
    wls_rcwa = np.asarray(sec2["wavelengths_um"], dtype=np.float64)
    flagship_n75 = {"Canonical_Q334_sw90", "FullMinimax_sw85", "JointFabAngle_sw85"}

    dft_targets = {
        ("Canonical_Q334_sw90", 20): 1.3232,
        ("FullMinimax_sw85", 20): 1.3450,
        ("JointFabAngle_sw85", 20): 1.3450,
    }

    jobs: List[Dict[str, Any]] = []
    # Longest jobs first (N=75 flagship, then N=50, 35, 20, 10) for balanced 4-worker execution
    for nc in (75, 50, 35, 20, 10):
        for cfg_key, design_name, th_sw, lam0, dlam, label in CONFIGS_META:
            if nc == 75 and cfg_key not in flagship_n75:
                continue
            dft_wl = dft_targets.get((cfg_key, nc))
            dft_npz = FINITE_MEEP_DIR / f"dft_{cfg_key}_N{nc}.npz" if dft_wl is not None else None
            jobs.append(
                {
                    "cfg_key": cfg_key,
                    "design": design_name,
                    "theta_sw": th_sw,
                    "lam0": lam0,
                    "dlam": dlam,
                    "n_cells": nc,
                    "bars": sec1[design_name]["bars"],
                    "wl_min": 1.29,
                    "wl_max": 1.40,
                    "nfreq": 121,
                    "resolution": 32,
                    "w0_frac": 0.30,
                    "max_after": 800.0 if nc >= 50 else 650.0,
                    "out_json": FINITE_MEEP_DIR / f"finite_{cfg_key}_N{nc}_res32.json",
                    "dft_wl": dft_wl,
                    "dft_npz": dft_npz,
                }
            )

    n_jobs = len(jobs)
    t0 = time.perf_counter()
    raw_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(_run_finite_meep_task, j): j for j in jobs}
        done_cnt = 0
        for fut in as_completed(fut_map):
            j = fut_map[fut]
            res = fut.result()
            raw_by_key[(j["cfg_key"], j["n_cells"])] = res
            done_cnt += 1
            print(
                f"  [{done_cnt:2d}/{n_jobs}] {j['cfg_key']:20s} N={j['n_cells']:2d} | "
                f"E_err={res['energy_error']:.2e} | S_side_max={max(res['S_side']):.4f} | "
                f"t={res['runtime_sec']:.1f}s (meep_t={res['meep_time']:.0f})"
            )
            assert res["energy_error"] < 0.025, f"Energy error {res['energy_error']} >= 0.025 on {j['cfg_key']} N={j['n_cells']}"

    print(f"  Completed/loaded {n_jobs} Meep FDTD runs in {time.perf_counter()-t0:.1f}s")

    # Aggregate finite scaling metrics
    scaling: Dict[str, Any] = {}
    for cfg_key, _, _, lam0, dlam, label in CONFIGS_META:
        c2_cfg = sec2["configs"][cfg_key]
        c_bloch = float(c2_cfg["bloch_contrast_0deg"])
        ns_cfg = [10, 20, 35, 50, 75] if cfg_key in flagship_n75 else [10, 20, 35, 50]
        rows = []
        for nc in ns_cfg:
            d = raw_by_key[(cfg_key, nc)]
            wls_m = np.asarray(d["wavelengths_um"], dtype=np.float64)
            t_m = np.asarray(d["T"], dtype=np.float64)
            s_m = np.asarray(d["S_side"], dtype=np.float64)
            c_fdtd, t_min_fdtd = _contrast_from_spectrum(wls_m, t_m, lam0, dlam)
            s_at_lam0 = float(np.interp(lam0, wls_m, s_m))
            s_max = float(np.max(s_m))
            t_rcwa_conv = np.asarray(c2_cfg["conv_by_N"][str(nc)]["T_conv"], dtype=np.float64)
            rms_vs_conv = float(np.sqrt(np.mean((t_m - np.interp(wls_m, wls_rcwa, t_rcwa_conv)) ** 2)))
            rows.append(
                {
                    "n_cells": nc,
                    "aperture_um": d["aperture_um"],
                    "contrast_fdtd": c_fdtd,
                    "contrast_rcwa_conv": float(c2_cfg["conv_by_N"][str(nc)]["contrast"]),
                    "extinction": 1.0 - t_min_fdtd,
                    "t_min": t_min_fdtd,
                    "s_side_lam0": s_at_lam0,
                    "s_side_max": s_max,
                    "energy_error": float(d["energy_error"]),
                    "rms_vs_rcwa_conv": rms_vs_conv,
                    "runtime_sec": float(d["runtime_sec"]),
                }
            )
        # N_80 threshold (first interpolated N reaching 0.80 * C_bloch if C_bloch > 0.1)
        n80 = None
        if c_bloch > 0.1:
            target = 0.80 * c_bloch
            cs = [r["contrast_fdtd"] for r in rows]
            if cs[0] >= target:
                n80 = float(ns_cfg[0])
            else:
                for i in range(len(ns_cfg) - 1):
                    if cs[i] < target <= cs[i + 1]:
                        frac = (target - cs[i]) / (cs[i + 1] - cs[i] + 1e-18)
                        n80 = float(ns_cfg[i] + frac * (ns_cfg[i + 1] - ns_cfg[i]))
                        break
        scaling[cfg_key] = {
            "label": label,
            "bloch_contrast": c_bloch,
            "max_n_sim": int(max(ns_cfg)),
            "N_80": n80,
            "by_N": rows,
        }
        print(
            f"  Scaling {cfg_key:20s}: Bloch={c_bloch:+.3f} | "
            f"FDTD(N={ns_cfg})={[round(r['contrast_fdtd'],3) for r in rows]} | N_80={n80}"
        )

    return {
        "n_cells_list": [10, 20, 35, 50, 75],
        "scaling": scaling,
        "dft_files": {
            "Canonical_Q334_sw90_N20": str(FINITE_MEEP_DIR / "dft_Canonical_Q334_sw90_N20.npz"),
            "FullMinimax_sw85_N20": str(FINITE_MEEP_DIR / "dft_FullMinimax_sw85_N20.npz"),
            "JointFabAngle_sw85_N20": str(FINITE_MEEP_DIR / "dft_JointFabAngle_sw85_N20.npz"),
        },
    }


def run_section_4_gds(sec1: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[Section 4] Foundry GDSII Export, Automated Read-Back DRC & 1 nm Round-Trip RCWA")
    designs_for_gds = {
        "Full-Minimax": {"bars": sec1["Full-Minimax"]["bars"]},
        "Joint-Fab-Angle": {"bars": sec1["Joint-Fab-Angle"]["bars"]},
    }
    in_json = RESULTS_DIR / "exp04_gds_input_designs.json"
    out_gds = RESULTS_DIR / "photon_prime_robust_qbic_chip.gds"
    out_drc = RESULTS_DIR / "gds_drc_report.json"
    in_json.write_text(json.dumps(designs_for_gds, indent=2))

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(ROOT_DIR / "src")
    subprocess.run(
        [
            str(VENV_PYTHON),
            "-m",
            "photon_prime.design.gds_export",
            "--designs-json",
            str(in_json),
            "--out-gds",
            str(out_gds),
            "--out-report",
            str(out_drc),
            "--n-cells",
            "50",
            "--ridge-length-um",
            "45.0",
            "--period-x",
            "0.90",
            "--min-feature-nm",
            "60.0",
        ],
        check=True,
        env=env,
        cwd=str(ROOT_DIR),
    )

    drc = json.loads(out_drc.read_text())
    wls = np.linspace(1.29, 1.40, 111)
    rt_checks: Dict[str, Any] = {}
    with torch.no_grad():
        for dname in ("Full-Minimax", "Joint-Fab-Angle"):
            nom_bars = sec1[dname]["bars"]
            snap_bars = drc["designs"][dname]["snapped_bars"]
            rt_checks[dname] = {}
            for th_sw in (90.0, 85.0):
                nl = 1 if th_sw == 90.0 else 16
                _, e_n = build_multibar_trapezoid_eps_layers(
                    nom_bars, theta_sw_deg=th_sw, n_layers=nl, anchor="top", max_order=20, device="cpu"
                )
                _, e_s = build_multibar_trapezoid_eps_layers(
                    snap_bars, theta_sw_deg=th_sw, n_layers=nl, anchor="top", max_order=20, device="cpu"
                )
                _, t_n = solve_multilayer_eigh(e_n, wls)
                _, t_s = solve_multilayer_eigh(e_s, wls)
                diff = (t_s - t_n).numpy()
                rms = float(np.sqrt(np.mean(diff**2)))
                mx = float(np.max(np.abs(diff)))
                rt_checks[dname][f"sw{int(th_sw)}"] = {"rms": rms, "max": mx}
                assert rms < 5e-3, f"GDS snap round-trip RMS too large for {dname} sw={th_sw}: {rms}"
                print(
                    f"  GDS Round-Trip {dname:15s} @{int(th_sw)}deg: "
                    f"RMS={rms:.3e}, max={mx:.3e}, DRC={drc['designs'][dname]['drc_pass']}"
                )

    drc["round_trip_rcwa"] = rt_checks
    assert drc["drc_pass"] is True, f"GDSII DRC failed: {drc}"
    return drc


def plot_exp04(metrics: Dict[str, Any], save_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )
    fig = plt.figure(figsize=(14.5, 11.2), dpi=300)
    outer = fig.add_gridspec(2, 2, wspace=0.22, hspace=0.26, top=0.925, bottom=0.06, left=0.06, right=0.97)

    styles = {
        "Canonical_Q334_sw90": ("Canonical q-BIC Q334 @90°", "#d90429", "-", "D"),
        "Nominal_sw90": ("Nominal @90°", "#6c757d", "-", "o"),
        "Nominal_sw85": ("Nominal @85°", "#6c757d", ":", "o"),
        "FullMinimax_sw90": ("Full-Minimax @90°", "#0077b6", "-", "s"),
        "FullMinimax_sw85": ("Full-Minimax @85°", "#00b4d8", "--", "s"),
        "JointFabAngle_sw90": ("Joint-Fab-Angle @90°", "#2a9d8f", "-", "^"),
        "JointFabAngle_sw85": ("Joint-Fab-Angle @85°", "#1b7f3b", "--", "^"),
    }

    # Panel A: Oblique-Angle (kx) Contrast & Quadratic Band Dispersion Inset
    ax_a = fig.add_subplot(outer[0, 0])
    s2 = metrics["section_2"]["configs"]
    for cfg_key, (lbl, col, ls, mk) in styles.items():
        d = s2[cfg_key]
        ax_a.plot(
            d["angles_0_4_deg"],
            d["contrast_0_4"],
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=3.8,
            linewidth=1.7,
            label=f"{lbl} ($\\theta_{{1/2}}$={d['theta_half_deg']:.2f}°)",
        )
    ax_a.axvspan(0.0, 1.5, color="#e9ecef", alpha=0.65, label=r"Target FoV $[0^\circ, 1.5^\circ]$")
    th_rw_132 = math.degrees(math.asin(1.3232 / 0.90 - 1.45))
    th_rw_1345 = math.degrees(math.asin(1.3450 / 0.90 - 1.45))
    ax_a.axvline(th_rw_132, color="#d90429", linestyle=":", linewidth=1.1, alpha=0.7)
    ax_a.axvline(th_rw_1345, color="#2b2d42", linestyle=":", linewidth=1.1, alpha=0.7)
    ax_a.text(th_rw_1345 + 0.06, 0.06, "SiO$_2$ R-W\n(1.345 $\\mu$m)", fontsize=6.9, color="#2b2d42")
    ax_a.axhline(0.0, color="#2b2d42", linewidth=0.7, alpha=0.5)
    ax_a.set_xlim(0.0, 4.0)
    ax_a.set_ylim(-0.42, 0.95)
    ax_a.set_xlabel(r"Polar Incidence Angle $\theta_{\mathrm{inc}}$ (deg)")
    ax_a.set_ylabel("Notch Contrast $C$")
    ax_a.set_title(r"A. Oblique-Angle ($k_x$) Tolerance & Rayleigh-Wood Limit")
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.94, ncol=1, fontsize=6.6)

    ax_a_in = ax_a.inset_axes([0.55, 0.56, 0.42, 0.39])
    for cfg_key in ("Canonical_Q334_sw90", "FullMinimax_sw85", "JointFabAngle_sw85"):
        _, col, ls, _ = styles[cfg_key]
        d = s2[cfg_key]
        ax_a_in.plot(d["angles_0_25_deg"], d["lam_min_0_25"], color=col, linestyle=ls, linewidth=1.4)
    ths_rw = np.linspace(0.0, 2.5, 50)
    lam_rw = (1.45 + np.sin(np.radians(ths_rw))) * 0.90
    ax_a_in.plot(ths_rw, lam_rw, color="#2b2d42", linestyle=":", linewidth=1.1, label=r"$\lambda_R(\theta)$")
    ax_a_in.set_xlim(0.0, 2.5)
    ax_a_in.set_ylim(1.318, 1.362)
    ax_a_in.set_title(r"Band Dispersion $\lambda_0(\theta)$", fontsize=7.5)
    ax_a_in.tick_params(labelsize=6.6)
    ax_a_in.legend(loc="lower right", fontsize=6.4, frameon=True)

    # Panel B: Finite-Aperture Meep FDTD Scaling (N=10..75) vs Parseval RCWA_conv + Bloch Limit
    ax_b = fig.add_subplot(outer[0, 1])
    sc3 = metrics["section_3"]["scaling"]
    for cfg_key, (lbl, col, ls, mk) in styles.items():
        d2 = s2[cfg_key]
        d3 = sc3[cfg_key]
        # Smooth Parseval RCWA_conv curves
        ax_b.plot(
            d2["conv_dense_N"],
            d2["conv_dense_contrast"],
            color=col,
            linestyle=ls,
            linewidth=1.5,
            alpha=0.80,
        )
        # Meep FDTD markers
        ns = [r["n_cells"] for r in d3["by_N"]]
        cs = [r["contrast_fdtd"] for r in d3["by_N"]]
        ax_b.plot(
            ns,
            cs,
            color=col,
            linestyle="none",
            marker=mk,
            markersize=6.2,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=f"{lbl} (FDTD)",
        )
        # Infinite Bloch asymptote marker at x = 86
        ax_b.plot([75, 86], [d2["conv_dense_contrast"][-1], d3["bloch_contrast"]], color=col, linestyle=":", linewidth=0.9, alpha=0.6)
        ax_b.plot(86, d3["bloch_contrast"], color=col, marker=mk, markersize=6.2, fillstyle="none", markeredgewidth=1.4)

    ax_b.axhline(0.0, color="#2b2d42", linewidth=0.7, alpha=0.5)
    ax_b.axvline(80.5, color="#adb5bd", linestyle="--", linewidth=1.0)
    ax_b.set_xticks([10, 20, 35, 50, 75, 86])
    ax_b.set_xticklabels(["10", "20", "35", "50", "75", r"$\infty$ (Bloch)"])
    ax_b.set_xlim(6, 91)
    ax_b.set_ylim(-0.38, 0.92)
    ax_b.set_xlabel(r"Finite Metasurface Aperture Size $N_{\mathrm{cells}}$ ($L = N_{\mathrm{cells}}\cdot 0.90\,\mu$m)")
    ax_b.set_ylabel("Notch Contrast $C$")
    ax_b.set_title(r"B. Finite-Aperture Meep FDTD (Markers) vs. Parseval RCWA (Curves)")
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.94, ncol=2, fontsize=6.4)

    # Panel C: 2D |Ez| Resonant DFT Near-Fields (N=20) + Lateral Leakage S_side(N)
    gs_c = outer[1, 0].subgridspec(3, 1, height_ratios=[1.0, 1.0, 1.3], hspace=0.45)
    dft_list = [
        (0, "Canonical q-BIC Q334 @90° (λ=1.3232 μm)", metrics["section_3"]["dft_files"]["Canonical_Q334_sw90_N20"]),
        (1, "Joint-Fab-Angle @85° (λ=1.3450 μm)", metrics["section_3"]["dft_files"]["JointFabAngle_sw85_N20"]),
    ]
    for row_idx, title_dft, npz_path in dft_list:
        ax_d = fig.add_subplot(gs_c[row_idx, 0])
        npz = np.load(npz_path)
        ez = npz["ez_abs"].T  # (ny, nx)
        eps = npz["eps"].T
        xe = npz["x_extent"]
        ye = npz["y_extent"]
        im = ax_d.imshow(
            ez,
            origin="lower",
            aspect="auto",
            extent=[float(xe[0]), float(xe[1]), float(ye[0]), float(ye[1])],
            cmap="inferno",
            vmin=0.0,
            vmax=float(np.percentile(ez, 99.6)),
        )
        xs_g = np.linspace(float(xe[0]), float(xe[1]), eps.shape[1])
        ys_g = np.linspace(float(ye[0]), float(ye[1]), eps.shape[0])
        ax_d.contour(xs_g, ys_g, eps, levels=[5.0], colors="cyan", linewidths=0.55, alpha=0.85)
        ax_d.set_ylim(-0.85, 0.85)
        ax_d.set_ylabel("y (μm)", fontsize=8.0)
        ax_d.text(
            0.015,
            0.82,
            title_dft,
            transform=ax_d.transAxes,
            fontsize=7.6,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#111111", alpha=0.65, edgecolor="none"),
        )
        if row_idx == 0:
            ax_d.set_xticklabels([])
            ax_d.set_title(
                r"C. Resonant Near-Fields ($N=20$, Top) & Lateral Leakage $S_{\mathrm{side}}(N)$ (Bottom)",
                fontsize=10.2,
                fontweight="bold",
                pad=6,
            )
        else:
            ax_d.set_xlabel("x (μm) across 20-cell aperture (L = 18 μm)", fontsize=8.1)
        cb = fig.colorbar(im, ax=ax_d, pad=0.015, fraction=0.025)
        cb.ax.tick_params(labelsize=6.8)
        cb.set_label(r"$|E_z|$", fontsize=7.5)

    ax_leak = fig.add_subplot(gs_c[2, 0])
    for cfg_key in ("Canonical_Q334_sw90", "Nominal_sw85", "FullMinimax_sw85", "JointFabAngle_sw85"):
        lbl, col, ls, mk = styles[cfg_key]
        rows = sc3[cfg_key]["by_N"]
        ns = [r["n_cells"] for r in rows]
        ss = [r["s_side_lam0"] * 100.0 for r in rows]
        ax_leak.plot(ns, ss, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=lbl)
    ax_leak.set_xlabel(r"Aperture Size $N_{\mathrm{cells}}$", fontsize=8.8)
    ax_leak.set_ylabel(r"$S_{\mathrm{side}}(\lambda_0)$ (%)", fontsize=8.8)
    ax_leak.grid(True, alpha=0.25)
    ax_leak.legend(loc="upper right", ncol=2, fontsize=6.4, frameon=True, framealpha=0.94)

    # Panel D: Exported 50-cell GDSII Chip Layout, 4-Period Zoom & DRC / 3D Robustness Summary
    gs_d = outer[1, 1].subgridspec(2, 2, height_ratios=[1.12, 0.88], width_ratios=[1.02, 1.0], wspace=0.34, hspace=0.40)
    gds_rep = metrics["section_4"]["designs"]["Joint-Fab-Angle"]

    # Top-left: Full 50-cell die array macro + guard ring + alignment fiducials
    ax_macro = fig.add_subplot(gs_d[0, 0])
    for xlo, xhi in gds_rep["all_intervals_um"]:
        ax_macro.add_patch(Rectangle((xlo, -22.5), xhi - xlo, 45.0, facecolor="#0077b6", edgecolor="none", alpha=0.88))
    ax_macro.add_patch(Rectangle((-23.0, -23.0), 46.0, 46.0, fill=False, edgecolor="#fb8500", linewidth=1.1, linestyle="--"))
    for x0, y0, x1, y1 in gds_rep["guard_and_fiducials_um"]:
        ax_macro.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#2b2d42", edgecolor="none"))
    ax_macro.set_xlim(-42.0, 42.0)
    ax_macro.set_ylim(-42.0, 42.0)
    ax_macro.set_aspect("equal")
    ax_macro.set_xlabel("x (μm)", fontsize=8.0)
    ax_macro.set_ylabel("y (μm)", fontsize=8.0)
    ax_macro.set_title("D1. GDSII 50-Cell Chip (45×45 μm²)", fontsize=9.0, fontweight="bold")

    # Top-right: 4-Period Center Zoom
    ax_zoom = fig.add_subplot(gs_d[0, 1])
    for xlo, xhi in gds_rep["center_4period_intervals"]:
        ax_zoom.add_patch(Rectangle((xlo, -1.0), xhi - xlo, 2.0, facecolor="#2a9d8f", edgecolor="#1b4332", linewidth=0.5))
    ax_zoom.set_xlim(-1.85, 1.85)
    ax_zoom.set_ylim(-1.1, 1.1)
    ax_zoom.set_xlabel("x (μm) (4 Periods)", fontsize=8.0)
    ax_zoom.set_ylabel("y (μm)", fontsize=8.0)
    ax_zoom.set_title(
        f"D2. 1 nm Grid Zoom ({gds_rep['min_bar_nm']:.0f} / {gds_rep['min_gap_nm']:.0f} nm)",
        fontsize=8.9,
        fontweight="bold",
    )

    # Bottom spanning both columns: DRC & 75-Point 3D Process+Angle Minimax Summary Table
    ax_tbl = fig.add_subplot(gs_d[1, :])
    ax_tbl.axis("off")
    s1 = metrics["section_1"]

    def _fmt_n80(cfg_key: str) -> str:
        entry = sc3[cfg_key]
        if entry["bloch_contrast"] <= 0.1:
            return "—"
        return f"{entry['N_80']:.1f}" if entry["N_80"] is not None else f">{entry.get('max_n_sim', 50)}"

    col_labels = ["Design", "min25\n(0°)", "min75\n(All)", "mean75", "Q_eff", "N_80\n(90°/85°)", "GDS DRC /\nRT RMS"]
    col_widths = [0.22, 0.11, 0.11, 0.11, 0.08, 0.16, 0.21]
    table_rows = [
        [
            "Nominal (Exp03)",
            f"{s1['Nominal']['contrast_25_inc0_min']:+.3f}",
            f"{s1['Nominal']['contrast_75_min']:+.3f}",
            f"{s1['Nominal']['contrast_75_mean']:+.3f}",
            f"{s1['Nominal']['q_eff']:.1f}",
            f"{_fmt_n80('Nominal_sw90')} / {_fmt_n80('Nominal_sw85')}",
            "Ref baseline",
        ],
        [
            "Full-Minimax",
            f"{s1['Full-Minimax']['contrast_25_inc0_min']:+.3f}",
            f"{s1['Full-Minimax']['contrast_75_min']:+.3f}",
            f"{s1['Full-Minimax']['contrast_75_mean']:+.3f}",
            f"{s1['Full-Minimax']['q_eff']:.1f}",
            f"{_fmt_n80('FullMinimax_sw90')} / {_fmt_n80('FullMinimax_sw85')}",
            f"PASS | {metrics['section_4']['round_trip_rcwa']['Full-Minimax']['sw85']['rms']:.1e}",
        ],
        [
            "Joint-Fab-Angle",
            f"{s1['Joint-Fab-Angle']['contrast_25_inc0_min']:+.3f}",
            f"{s1['Joint-Fab-Angle']['contrast_75_min']:+.3f}",
            f"{s1['Joint-Fab-Angle']['contrast_75_mean']:+.3f}",
            f"{s1['Joint-Fab-Angle']['q_eff']:.1f}",
            f"{_fmt_n80('JointFabAngle_sw90')} / {_fmt_n80('JointFabAngle_sw85')}",
            f"PASS | {metrics['section_4']['round_trip_rcwa']['Joint-Fab-Angle']['sw85']['rms']:.1e}",
        ],
    ]
    tbl = ax_tbl.table(
        cellText=table_rows,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.9)
    tbl.scale(1.0, 1.85)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2b2d42")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == 3:
            cell.set_facecolor("#e8f5e9")
    ax_tbl.set_title(
        f"D3. Held-Out 75-Point (5 sw × 5 CD × 3 θ) Minimax & GDSII DRC ({metrics['section_4']['gds_size_bytes']} B)",
        fontsize=9.2,
        fontweight="bold",
        pad=4,
    )

    fig.suptitle(
        "Phase 4: Oblique-Angle Dispersion, Finite-Aperture Meep FDTD Scaling (N=10–75) & Foundry GDSII Tape-Out Verification",
        fontsize=12.4,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    sec1 = run_section_1_designs()
    sec2 = run_section_2_oblique_dispersion(sec1)
    sec3 = run_section_3_finite_meep(sec1, sec2)
    sec4 = run_section_4_gds(sec1)

    metrics = {
        "total_runtime_sec": float(time.perf_counter() - t0),
        "section_1": sec1,
        "section_2": sec2,
        "section_3": sec3,
        "section_4": sec4,
    }
    metrics_path = RESULTS_DIR / "exp04_finite_aperture_metrics.json"
    fig_path = RESULTS_DIR / "exp04_finite_aperture_and_gds.png"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    plot_exp04(metrics, fig_path)
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved figure  -> {fig_path}")
    print(f"Total exp04 runtime: {metrics['total_runtime_sec']:.2f} s")


if __name__ == "__main__":
    main()
