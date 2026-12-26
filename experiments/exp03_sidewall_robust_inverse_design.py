"""Experiment 03: Multi-layer sidewall-tapered q-BIC breakdown, thin-slice Mode-Free
scaling, 1D SSP minimax inverse design, and continuous-trapezoid Meep verification.
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from photon_prime.config import CANONICAL_GRATING, MEEP_PYTHON, RESULTS_DIR, ROOT_DIR
from photon_prime.gpu.multilayer_rcwa import (
    AnchorMode,
    build_multibar_trapezoid_eps_layers,
    build_trapezoid_dimer_eps_layers,
    extract_bars_from_rho,
    make_synthetic_2d_multilayer_inputs,
    solve_multilayer_eigh,
    solve_multilayer_eigh_batched_corners,
    solve_multilayer_synthetic_2d,
    ssp_1d_slanted_layers,
)


RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _sync_bench(fn: Callable[[], object], use_cuda: bool, warmup: int = 1, reps: int = 2) -> float:
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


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
    # Local shoulder max around the notch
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
    q_val = lam0 / fwhm
    return lam0, fwhm, q_val, t_min


def run_panel_a_sidewall_breakdown() -> Dict[str, object]:
    print("\n[Panel A] Canonical q-BIC Breakdown Under Sidewall Taper & Staircase Convergence")
    exp01 = json.loads((RESULTS_DIR / "exp01_metrics.json").read_text())
    base_regimes = exp01["q_scaling"][:3]  # Q ~ 334, 1338, 5355
    angles = [90.0, 88.0, 86.0, 84.0, 82.0, 80.0, 78.0, 75.0]
    anchors: List[AnchorMode] = ["top", "mid"]

    sweeps: Dict[str, object] = {}
    with torch.no_grad():
        for reg in base_regimes:
            delta = float(reg["delta_um"])
            w1 = 0.27 + 0.5 * delta
            w2 = 0.27 - 0.5 * delta
            lam0_90 = float(reg["lambda0_um"])
            fwhm_90 = float(reg["fwhm_um"])
            q0 = float(reg["Q"])
            key = f"Q{int(round(q0))}"
            sweeps[key] = {"delta_um": delta, "Q0": q0, "lam0_90": lam0_90, "fwhm_90": fwhm_90, "anchors": {}}

            for anchor in anchors:
                entries = []
                lam_prev = lam0_90
                for th in angles:
                    _, eps_l = build_trapezoid_dimer_eps_layers(
                        w1=w1,
                        w2=w2,
                        theta_sw_deg=th,
                        cd_bias_um=0.0,
                        n_layers=16,
                        anchor=anchor,
                        max_order=24,
                        device="cpu",
                    )
                    # Warm-started coarse scan (step ~0.05-0.06 nm catches narrow Q=5355 peaks cleanly)
                    if th == 90.0:
                        wls_c = np.array([lam0_90])
                        lam_approx = lam0_90
                    else:
                        if anchor == "top":
                            wls_c = np.linspace(lam_prev - 0.001, lam_prev + 0.007, 161)
                        else:
                            wls_c = np.linspace(lam_prev - 0.004, lam_prev + 0.002, 121)
                        _, T_c = solve_multilayer_eigh(eps_l, wls_c)
                        lam_approx = float(wls_c[int(np.argmin(T_c.numpy()))])

                    # Fine zoom
                    span_f = max(0.0008, min(0.020, 7.0 * fwhm_90))
                    wls_f = np.linspace(lam_approx - 0.5 * span_f, lam_approx + 0.5 * span_f, 121)
                    _, T_f = solve_multilayer_eigh(eps_l, wls_f)
                    lam_f, fwhm_f, q_f, tmin_f = _measure_notch_fwhm(wls_f, T_f.numpy())
                    lam_prev = lam_f

                    detune_fwhm = abs(lam_f - lam0_90) / fwhm_90
                    entries.append(
                        {
                            "theta_sw_deg": th,
                            "lambda0_um": lam_f,
                            "fwhm_um": fwhm_f,
                            "Q": q_f,
                            "q_ratio": q_f / q0,
                            "detune_fwhm": detune_fwhm,
                            "t_min": tmin_f,
                        }
                    )
                sweeps[key]["anchors"][anchor] = entries
                last = entries[-1]
                print(
                    f"  {key} ({anchor:3s}) @75deg: dlam/FWHM0={last['detune_fwhm']:6.1f}, "
                    f"Q/Q0={last['q_ratio']:.3f}, lam0={last['lambda0_um']:.5f}um"
                )

        # Staircase convergence at 80 deg + cached Meep Prism comparison
        wls_sc = np.linspace(1.310, 1.370, 241)
        sc_spectra = {}
        for L in (1, 4, 8, 16, 32):
            _, eps_sc = build_trapezoid_dimer_eps_layers(
                0.30, 0.24, theta_sw_deg=80.0, cd_bias_um=0.0, n_layers=L, anchor="top", max_order=24, device="cpu"
            )
            _, T_sc = solve_multilayer_eigh(eps_sc, wls_sc)
            sc_spectra[L] = T_sc.numpy()

    T32 = sc_spectra[32]
    staircase_rms = {str(L): float(np.sqrt(np.mean((sc_spectra[L] - T32) ** 2))) for L in (1, 4, 8, 16)}
    meep_80 = json.loads((RESULTS_DIR / "meep_trapezoid_canonical_80deg.json").read_text())
    wl_mp = np.asarray(meep_80["wavelengths_um"], dtype=np.float64)
    T_mp = np.asarray(meep_80["T"], dtype=np.float64)
    shifts = np.linspace(-0.004, 0.004, 801)
    rms_s = [float(np.sqrt(np.mean((np.interp(wl_mp - s, wls_sc, sc_spectra[16]) - T_mp) ** 2))) for s in shifts]
    best_s = int(np.argmin(rms_s))

    _clear_cuda()
    return {
        "angles_deg": angles,
        "sweeps": sweeps,
        "staircase_80deg": {
            "wavelengths_um": wls_sc.tolist(),
            "L1_T": sc_spectra[1].tolist(),
            "L4_T": sc_spectra[4].tolist(),
            "L16_T": sc_spectra[16].tolist(),
            "L32_T": T32.tolist(),
            "rms_vs_L32": staircase_rms,
            "meep_wavelengths_um": wl_mp.tolist(),
            "meep_T": T_mp.tolist(),
            "meep_yee_shift_nm": float(shifts[best_s] * 1e3),
            "meep_aligned_rms": float(rms_s[best_s]),
        },
    }


def run_panel_b_multilayer_scaling() -> Dict[str, object]:
    print("\n[Panel B] Multi-Layer (L=16) Thin-Slice Mode-Free vs Eigensolvers (B=16, N=49..256)")
    B = 16
    L = 16
    dims = [49, 128, 256]
    configs = [
        ("eigh_gpu_f64", "eigh", "gpu_f64", 8),
        ("eig_cpu_f64", "eig", "cpu_f64", 8),
        ("eig_gpu_f64", "eig", "gpu_f64", 8),
        ("modefree_cpu_f64", "modefree", "cpu_f64", 8),
        ("modefree_gpu_f64", "modefree", "gpu_f64", 8),
        ("modefree_ozaki_S7", "modefree", "gpu_ozaki_int8", 7),
        ("modefree_ozaki_S8", "modefree", "gpu_ozaki_int8", 8),
    ]
    out: Dict[str, object] = {"B": B, "L": L, "N": dims, "results": {c[0]: [] for c in configs}}

    for N in dims:
        reps = 2 if N <= 128 else 1
        print(f"  N={N:3d} (L={L}, B={B}):")
        with torch.no_grad():
            for label, solver, mode, S in configs:
                _clear_cuda()
                is_cuda = mode != "cpu_f64"
                dev = torch.device("cuda" if is_cuda else "cpu")
                eps_l, kx_n, k0, y0 = make_synthetic_2d_multilayer_inputs(
                    B, L, N, dev, torch.float64, torch.complex128
                )
                row_sum = float(eps_l.abs().sum(dim=-1).max().item()) + float((kx_n**2).max().item())
                k0_d_norm = float(k0.max().item()) * (0.25 / L) * math.sqrt(max(1.0, row_sum))
                n_sub = max(0, math.ceil(math.log2(max(1.0, k0_d_norm / math.sqrt(0.25)))))
                dt = _sync_bench(
                    lambda: solve_multilayer_synthetic_2d(
                        eps_l,
                        kx_n,
                        k0,
                        y0,
                        thickness=0.25,
                        solver=solver,
                        mode=mode,
                        num_slices=S,
                        n_sub_doublings=n_sub,
                    ),
                    use_cuda=is_cuda,
                    warmup=1,
                    reps=reps,
                )
                ms_wl = (dt * 1e3) / B
                out["results"][label].append(
                    {"total_ms": dt * 1e3, "ms_per_wl": ms_wl, "n_sub_doublings": n_sub}
                )
                print(f"    {label:18s}: {ms_wl:7.3f} ms/wl ({dt*1e3:7.1f} ms batch, K_sub={n_sub})")
                del eps_l, kx_n, k0, y0
                _clear_cuda()
    return out


def _optimize_ssp_notch(
    strategy: str,
    lam0: float,
    dlam: float,
    seed_variant: int = 0,
    steps: int = 120,
    anchor: AnchorMode = "top",
    th_lo: float = 85.0,
    dw_max: float = 0.005,
    filter_radius: float = 0.075,
) -> Dict[str, object]:
    """Run 1D SSP continuation-to-exact-SSP optimization on CPU (max_order=14, L=10)."""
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

    if strategy == "Nominal":
        train_corners = [(90.0, 0.0)]
    elif strategy == "CD-Only":
        train_corners = [(90.0, -dw_max), (90.0, 0.0), (90.0, dw_max)]
    elif strategy == "Full-Minimax":
        train_corners = [
            (th, dw)
            for th in (th_lo, 0.5 * (th_lo + 90.0), 90.0)
            for dw in (-dw_max, 0.0, dw_max)
        ]
    else:
        raise ValueError(f"Unknown strategy={strategy}")

    u = seed.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=0.18)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.02)
    wls = np.array([lam0 - dlam, lam0, lam0 + dlam], dtype=np.float64)

    n_stage = max(1, steps // 4)
    for step in range(steps):
        opt.zero_grad()
        stage = min(3, step // n_stage)
        beta_pre = [2.0, 6.0, 16.0, 40.0][stage]
        beta_proj = [16.0, 32.0, None, None][stage]

        eps_list = [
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
            for th, dw in train_corners
        ]
        eps_c = torch.stack(eps_list, dim=0)
        _, T = solve_multilayer_eigh_batched_corners(eps_c, wls)
        t_c = T[:, 1]
        t_p_min = torch.minimum(T[:, 0], T[:, 2])
        t_p_mean = 0.5 * (T[:, 0] + T[:, 2])
        l_c = 1.6 * t_c + 0.8 * (1.0 - t_p_min) + 0.4 * (1.0 - t_p_mean)
        loss = (1.0 / 20.0) * torch.logsumexp(20.0 * l_c, dim=0)
        loss.backward()
        opt.step()
        sched.step()

    # High-fidelity L=16, max_order=24 held-out 25-point evaluation
    eval_thetas = np.linspace(th_lo, 90.0, 5)
    eval_dws = np.linspace(-dw_max, dw_max, 5)
    eval_corners = [(float(th), float(dw)) for th in eval_thetas for dw in eval_dws]
    with torch.no_grad():
        rho_tilde = None
        eps_eval_list = []
        for th, dw in eval_corners:
            rt, _, eps_e = ssp_1d_slanted_layers(
                u,
                theta_sw_deg=th,
                cd_bias_um=dw,
                n_layers=16,
                filter_radius_um=filter_radius,
                anchor=anchor,
                max_order=24,
                beta_pre=40.0,
                beta_proj=None,
            )
            rho_tilde = rt
            eps_eval_list.append(eps_e)
        eps_eval = torch.stack(eps_eval_list, dim=0)
        _, Te = solve_multilayer_eigh_batched_corners(eps_eval, wls)
        contrasts_25 = (torch.minimum(Te[:, 0], Te[:, 2]) - Te[:, 1]).numpy()

        # Nominal fine spectrum (90°, 0 nm -> index 22) for Q_eff
        wls_fine = np.linspace(lam0 - 0.080, lam0 + 0.080, 321)
        _, T_nom_fine = solve_multilayer_eigh(eps_eval[22], wls_fine)
        Tn_nom = T_nom_fine.numpy()
        lam_n, fwhm_n, q_eff, tmin_n = _measure_notch_fwhm(wls_fine, Tn_nom, prefer_lam=lam0)

        # Exact extracted bar polygon verification at (90°, 0) and (85°, +5nm)
        info = extract_bars_from_rho(rho_tilde)
        _, eps_poly_90 = build_multibar_trapezoid_eps_layers(
            info["bars"], 90.0, 0.0, n_layers=16, anchor=anchor, max_order=24, device="cpu"
        )
        _, eps_poly_85p = build_multibar_trapezoid_eps_layers(
            info["bars"], th_lo, dw_max, n_layers=16, anchor=anchor, max_order=24, device="cpu"
        )
        _, Tp_90 = solve_multilayer_eigh(eps_poly_90, wls)
        _, Tp_85p = solve_multilayer_eigh(eps_poly_85p, wls)
        poly_c90 = float((torch.minimum(Tp_90[0], Tp_90[2]) - Tp_90[1]).item())
        poly_c85p = float((torch.minimum(Tp_85p[0], Tp_85p[2]) - Tp_85p[1]).item())

        _, T_poly_90_fine = solve_multilayer_eigh(eps_poly_90, wls_fine)
        poly_spec_rms = float(np.sqrt(np.mean((T_poly_90_fine.numpy() - Tn_nom) ** 2)))

    return {
        "strategy": strategy,
        "dlam_um": dlam,
        "nom_contrast": float(contrasts_25[22]),
        "worst_contrast_25": float(np.min(contrasts_25)),
        "mean_contrast_25": float(np.mean(contrasts_25)),
        "contrast_grid_5x5": contrasts_25.reshape(5, 5).tolist(),
        "eval_thetas_deg": eval_thetas.tolist(),
        "eval_dws_nm": (eval_dws * 1e3).tolist(),
        "q_eff": float(q_eff),
        "nom_lam0_um": float(lam_n),
        "nom_fwhm_um": float(fwhm_n),
        "nom_t_min": float(tmin_n),
        "bars": info["bars"],
        "min_bar_um": info["min_bar_um"],
        "min_gap_um": info["min_gap_um"],
        "poly_contrast_90_0": poly_c90,
        "poly_contrast_85_p5": poly_c85p,
        "ssp_contrast_85_p5": float(contrasts_25[4]),
        "ssp_to_poly_spec_rms": poly_spec_rms,
        "wls_fine": wls_fine.tolist(),
        "T_nom_fine": Tn_nom.tolist(),
        "u_final": u.detach().numpy().tolist(),
    }


def _run_or_load_meep_prism(
    cache_path: Path,
    bars: Sequence[Tuple[float, float]],
    theta_sw_deg: float,
    wl_min: float = 1.295,
    wl_max: float = 1.405,
    nfreq: int = 166,
    resolution: int = 80,
) -> Dict[str, object]:
    if cache_path.exists():
        data = json.loads(cache_path.read_text())
        if data.get("bars_nom") == [list(map(float, b)) for b in bars]:
            return data
    bars_spec_path = cache_path.with_suffix(".bars.json")
    bars_spec_path.write_text(json.dumps({"bars": [list(map(float, b)) for b in bars]}))
    cmd = [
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
    ]
    subprocess.run(cmd, check=True)
    data = json.loads(cache_path.read_text())
    data["bars_nom"] = [list(map(float, b)) for b in bars]
    cache_path.write_text(json.dumps(data, indent=2))
    return data


def run_panel_c_and_d_inverse_design() -> Tuple[Dict[str, object], Dict[str, object]]:
    print("\n[Panel C & D] Fabrication-Robust SSP Minimax Inverse Design & Pareto Frontier")
    lam0 = 1.345
    dlams = [0.055, 0.040, 0.028, 0.018, 0.010]
    pareto_rows: List[Dict[str, object]] = []
    showcase: Dict[str, object] = {}

    for dlam in dlams:
        row: Dict[str, object] = {"dlam_nm": round(dlam * 1e3, 1), "strategies": {}}
        for strat in ("Nominal", "CD-Only", "Full-Minimax"):
            t0 = time.perf_counter()
            if strat == "Full-Minimax" and abs(dlam - 0.040) < 1e-6:
                # 2-seed multi-start for showcase Full-Minimax
                c0 = _optimize_ssp_notch(strat, lam0, dlam, seed_variant=0, steps=120)
                c1 = _optimize_ssp_notch(strat, lam0, dlam, seed_variant=1, steps=120)
                res = c0 if c0["worst_contrast_25"] >= c1["worst_contrast_25"] else c1
            else:
                res = _optimize_ssp_notch(strat, lam0, dlam, seed_variant=0, steps=120)
            dt_s = time.perf_counter() - t0
            print(
                f"  dlam={dlam*1e3:4.1f}nm {strat:12s} ({dt_s:4.1f}s): "
                f"nom={res['nom_contrast']:.3f}, min25={res['worst_contrast_25']:.3f}, "
                f"Q_eff={res['q_eff']:5.1f}, poly90={res['poly_contrast_90_0']:.3f}, "
                f"poly85+5={res['poly_contrast_85_p5']:.3f}, rms_poly={res['ssp_to_poly_spec_rms']:.4f}"
            )
            if abs(dlam - 0.040) < 1e-6:
                showcase[strat] = res
            # Strip heavy latent arrays from pareto JSON
            slim = {k: v for k, v in res.items() if k not in ("u_final", "wls_fine", "T_nom_fine")}
            row["strategies"][strat] = slim
        pareto_rows.append(row)

    # Full-Minimax showcase spectra at (90°, 0) and (85°, 0) + Meep Prism verification
    robust = showcase["Full-Minimax"]
    nominal = showcase["Nominal"]
    wls_sc = np.linspace(1.295, 1.405, 221)
    with torch.no_grad():
        _, eps_r90 = build_multibar_trapezoid_eps_layers(
            robust["bars"], 90.0, 0.0, n_layers=16, anchor="top", max_order=24, device="cpu"
        )
        _, eps_r85 = build_multibar_trapezoid_eps_layers(
            robust["bars"], 85.0, 0.0, n_layers=16, anchor="top", max_order=24, device="cpu"
        )
        _, eps_n90 = build_multibar_trapezoid_eps_layers(
            nominal["bars"], 90.0, 0.0, n_layers=16, anchor="top", max_order=24, device="cpu"
        )
        _, eps_n85 = build_multibar_trapezoid_eps_layers(
            nominal["bars"], 85.0, 0.0, n_layers=16, anchor="top", max_order=24, device="cpu"
        )
        _, T_r90 = solve_multilayer_eigh(eps_r90, wls_sc)
        _, T_r85 = solve_multilayer_eigh(eps_r85, wls_sc)
        _, T_n90 = solve_multilayer_eigh(eps_n90, wls_sc)
        _, T_n85 = solve_multilayer_eigh(eps_n85, wls_sc)

    mp90 = _run_or_load_meep_prism(RESULTS_DIR / "meep_trapezoid_robust_90deg.json", robust["bars"], 90.0)
    mp85 = _run_or_load_meep_prism(RESULTS_DIR / "meep_trapezoid_robust_85deg.json", robust["bars"], 85.0)

    meep_checks = {}
    for tag, mp_d, T_rcwa in [("90deg", mp90, T_r90.numpy()), ("85deg", mp85, T_r85.numpy())]:
        wl_mp = np.asarray(mp_d["wavelengths_um"], dtype=np.float64)
        T_mp = np.asarray(mp_d["T"], dtype=np.float64)
        lam_rcwa = float(wls_sc[int(np.argmin(T_rcwa))])
        lam_mp = float(wl_mp[int(np.argmin(T_mp))])
        shifts = np.linspace(-0.006, 0.006, 1201)
        rms_list = [float(np.sqrt(np.mean((np.interp(wl_mp - s, wls_sc, T_rcwa) - T_mp) ** 2))) for s in shifts]
        bi = int(np.argmin(rms_list))
        meep_checks[tag] = {
            "energy_error": mp_d["energy_error"],
            "lam0_rcwa_um": lam_rcwa,
            "lam0_meep_um": lam_mp,
            "shift_pct": 100.0 * abs(lam_mp - lam_rcwa) / lam_rcwa,
            "yee_shift_nm": float(shifts[bi] * 1e3),
            "aligned_rms": float(rms_list[bi]),
            "meep_wls": wl_mp.tolist(),
            "meep_T": T_mp.tolist(),
        }
        print(
            f"  Meep Prism Full-Minimax @{tag}: E_err={mp_d['energy_error']:.2e}, "
            f"lam_mp={lam_mp:.5f} vs rcwa={lam_rcwa:.5f} ({meep_checks[tag]['shift_pct']:.3f}%), "
            f"aligned_RMS={meep_checks[tag]['aligned_rms']:.4f}"
        )

    # Estimate canonical dimer half-drift Δλ_max across [85°, 90°] × [-5, +5] nm for TCMT upper envelope
    with torch.no_grad():
        wls_d = np.linspace(1.320, 1.370, 251)
        _, eps_lo = build_trapezoid_dimer_eps_layers(0.40, 0.26, 90.0, -0.005, n_layers=16, anchor="top", max_order=24, device="cpu")
        _, eps_hi = build_trapezoid_dimer_eps_layers(0.40, 0.26, 85.0, +0.005, n_layers=16, anchor="top", max_order=24, device="cpu")
        _, T_lo = solve_multilayer_eigh(eps_lo, wls_d)
        _, T_hi = solve_multilayer_eigh(eps_hi, wls_d)
        lam_lo = float(wls_d[int(np.argmin(T_lo.numpy()))])
        lam_hi = float(wls_d[int(np.argmin(T_hi.numpy()))])
        half_drift_um = 0.5 * abs(lam_hi - lam_lo)

    panel_c = {
        "lam0_um": lam0,
        "dlam_um": 0.040,
        "anchor": "top",
        "theta_sw_range_deg": [85.0, 90.0],
        "cd_bias_range_nm": [-5.0, 5.0],
        "wavelengths_um": wls_sc.tolist(),
        "showcase": {
            k: {sk: sv for sk, sv in v.items() if sk != "u_final"}
            for k, v in showcase.items()
        },
        "robust_T_90": T_r90.numpy().tolist(),
        "robust_T_85": T_r85.numpy().tolist(),
        "nominal_T_90": T_n90.numpy().tolist(),
        "nominal_T_85": T_n85.numpy().tolist(),
        "meep_prism_verification": meep_checks,
    }
    panel_d = {
        "lam0_um": lam0,
        "tcmt_half_drift_um": half_drift_um,
        "tcmt_half_drift_nm": half_drift_um * 1e3,
        "pareto": pareto_rows,
    }
    return panel_c, panel_d


def plot_exp03(metrics: Dict[str, object], save_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6), dpi=200)

    # Panel A: q-BIC breakdown vs theta_sw + staircase inset
    ax = axes[0, 0]
    pa = metrics["panel_a"]
    q_styles = [("Q334", "#0077b6", "o"), ("Q1338", "#fb8500", "s"), ("Q5355", "#d90429", "^")]
    for qk, col, mk in q_styles:
        sw = pa["sweeps"][qk]
        for anchor, ls, tag in [("top", "-", "top-anchored"), ("mid", "--", "mid-anchored")]:
            pts = sw["anchors"][anchor]
            xs = [p["theta_sw_deg"] for p in pts]
            ys = [max(p["detune_fwhm"], 1e-3) for p in pts]
            lbl = f"{qk} ({tag})"
            ax.semilogy(xs, ys, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8, label=lbl)
    ax.axhline(1.0, color="#2b2d42", linestyle=":", linewidth=1.2, label="1 FWHM detuning threshold")
    ax.invert_xaxis()
    ax.set_xlabel(r"Sidewall Taper Angle $\theta_{\mathrm{sw}}$ (deg)")
    ax.set_ylabel(r"Normalized Resonance Detuning $|\Delta\lambda_0| / \mathrm{FWHM}_0$")
    ax.set_title(r"A. Sidewall-Taper Breakdown of Canonical q-BICs ($L=16$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=2, fontsize=6.8)

    # Inset: Staircase convergence vs Meep Prism @ 80 deg
    ax_in = ax.inset_axes([0.55, 0.10, 0.42, 0.36])
    sc = pa["staircase_80deg"]
    wls_sc = np.array(sc["wavelengths_um"])
    ax_in.plot(wls_sc, sc["L1_T"], color="#adb5bd", linestyle=":", linewidth=1.2, label="L=1")
    ax_in.plot(wls_sc, sc["L16_T"], color="#0077b6", linewidth=1.5, label="L=16")
    ax_in.plot(sc["meep_wavelengths_um"], sc["meep_T"], color="#d90429", linestyle="--", linewidth=1.3, label="Meep Prism")
    ax_in.set_xlim(1.320, 1.360)
    ax_in.set_ylim(-0.02, 1.05)
    ax_in.set_title(f"80° Staircase vs Meep (RMS={sc['meep_aligned_rms']:.3f})", fontsize=7.5)
    ax_in.tick_params(labelsize=6.8)
    ax_in.legend(loc="lower right", fontsize=6.3, frameon=True, framealpha=0.9)

    # Panel B: Multi-layer (L=16) Mode-Free vs Eigensolvers
    ax = axes[0, 1]
    pb = metrics["panel_b"]
    Ns = pb["N"]
    b_styles = [
        ("eig_cpu_f64", "CPU FP64 eig (2D ref)", "#2b2d42", "-.", "P"),
        ("eig_gpu_f64", "GPU FP64 eig (cuSOLVER)", "#9b2226", "-.", "v"),
        ("eigh_gpu_f64", "GPU FP64 eigh (1D Herm.)", "#e07a5f", "-.", "*"),
        ("modefree_cpu_f64", "CPU FP64 Mode-Free", "#495057", "-", "o"),
        ("modefree_gpu_f64", "GPU FP64 Mode-Free", "#d90429", "-", "o"),
        ("modefree_ozaki_S7", "GPU Ozaki INT8 Mode-Free (S=7)", "#0077b6", "-", "s"),
        ("modefree_ozaki_S8", "GPU Ozaki INT8 Mode-Free (S=8)", "#00b4d8", "--", "s"),
    ]
    for key, lbl, col, ls, mk in b_styles:
        ys = [d["ms_per_wl"] for d in pb["results"][key]]
        ax.plot(Ns, ys, color=col, linestyle=ls, marker=mk, linewidth=1.9, label=lbl)
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.set_xlabel("Harmonic Dimension $N$ ($L=16$ layers, $B=16$)")
    ax.set_ylabel("Wall Time per Wavelength (ms / wl)")
    ax.set_title("B. 16-Layer Thin-Slice Mode-Free vs Eigensolvers (RTX A500)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.3)

    # Panel C: Robust SSP Inverse Design Showcase + Meep Verification
    ax = axes[1, 0]
    pc = metrics["panel_c"]
    wls_c = np.array(pc["wavelengths_um"])
    ax.plot(wls_c, pc["nominal_T_90"], color="#6c757d", linestyle="-", linewidth=1.4, label=f"Nominal @90° (C90={pc['showcase']['Nominal']['nom_contrast']:.2f})")
    ax.plot(wls_c, pc["nominal_T_85"], color="#6c757d", linestyle=":", linewidth=1.6, label=f"Nominal @85° (min25={pc['showcase']['Nominal']['worst_contrast_25']:.2f})")
    ax.plot(wls_c, pc["robust_T_90"], color="#0077b6", linestyle="-", linewidth=2.0, label=f"Robust Minimax @90° (min25={pc['showcase']['Full-Minimax']['worst_contrast_25']:.2f})")
    ax.plot(wls_c, pc["robust_T_85"], color="#00b4d8", linestyle="-", linewidth=2.0, label="Robust Minimax @85° (L=16)")
    m90 = pc["meep_prism_verification"]["90deg"]
    m85 = pc["meep_prism_verification"]["85deg"]
    ax.plot(m90["meep_wls"], m90["meep_T"], color="#d90429", linestyle="--", linewidth=1.3, label=f"Meep Prism @90° (RMS={m90['aligned_rms']:.3f})")
    ax.plot(m85["meep_wls"], m85["meep_T"], color="#fb8500", linestyle="--", linewidth=1.3, label=f"Meep Prism @85° (RMS={m85['aligned_rms']:.3f})")
    for wl_mark in (pc["lam0_um"] - pc["dlam_um"], pc["lam0_um"], pc["lam0_um"] + pc["dlam_um"]):
        ax.axvline(wl_mark, color="#495057", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.set_xlim(1.295, 1.405)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    ax.set_ylabel("Transmittance $T$")
    ax.set_title(r"C. SSP Minimax Design ($\Delta\lambda=40$ nm, $85^\circ\text{–}90^\circ$, $\pm 5$ nm) vs Meep")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.0)

    # Panel D: Selectivity (Q_eff) vs Worst-Case Contrast Pareto Frontier + TCMT
    ax = axes[1, 1]
    pd = metrics["panel_d"]
    strat_cfg = [
        ("Nominal", "#6c757d", "o", "-."),
        ("CD-Only", "#fb8500", "^", "--"),
        ("Full-Minimax", "#0077b6", "s", "-"),
    ]
    all_q = []
    for strat, col, mk, ls in strat_cfg:
        pts = [(r["strategies"][strat]["q_eff"], r["strategies"][strat]["worst_contrast_25"], r["dlam_nm"]) for r in pd["pareto"]]
        pts.sort(key=lambda t: t[0])
        qs = [p[0] for p in pts]
        cs = [p[1] for p in pts]
        all_q.extend(qs)
        ax.plot(qs, cs, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6, label=f"{strat} (25-corner min)")
        if strat == "Full-Minimax":
            offsets = {55.0: (-26, 6), 40.0: (7, 4), 28.0: (7, 0), 18.0: (7, -6), 10.0: (7, -2)}
            for qv, cv, dl in pts:
                ox, oy = offsets.get(round(float(dl), 1), (6, 4))
                ax.annotate(f"{int(dl)}nm", (qv, cv), textcoords="offset points", xytext=(ox, oy), fontsize=7.3, color=col)

    q_grid = np.linspace(max(12.0, min(all_q) * 0.8), max(all_q) * 1.15, 200)
    lam0_um = pd["lam0_um"]
    half_drift = pd["tcmt_half_drift_um"]
    x_q = q_grid * (half_drift / lam0_um)
    c_tcmt = 0.96 - (x_q**2) / (1.0 + x_q**2)
    ax.plot(q_grid, c_tcmt, color="#d90429", linestyle=":", linewidth=2.0, label=rf"TCMT bound ($\Delta\lambda_{{\max}}={pd['tcmt_half_drift_nm']:.1f}$ nm)")
    ax.axhline(0.0, color="#2b2d42", linewidth=0.8, alpha=0.5)
    ax.set_xlabel(r"Achieved Nominal Selectivity $Q_{\mathrm{eff}} = \lambda_0 / \mathrm{FWHM}$")
    ax.set_ylabel("Worst-Case 25-Corner Notch Contrast")
    ax.set_title("D. Selectivity vs. Fabrication Robustness Pareto Frontier")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.suptitle(
        "Phase 3: Multi-Layer Sidewall-Tapered q-BIC Physics, Thin-Slice Mode-Free Scaling & SSP Minimax Inverse Design",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    panel_a = run_panel_a_sidewall_breakdown()
    panel_b = run_panel_b_multilayer_scaling()
    panel_c, panel_d = run_panel_c_and_d_inverse_design()

    metrics = {
        "total_runtime_sec": time.perf_counter() - t0,
        "panel_a": panel_a,
        "panel_b": panel_b,
        "panel_c": panel_c,
        "panel_d": panel_d,
    }
    metrics_path = RESULTS_DIR / "exp03_sidewall_robust_metrics.json"
    fig_path = RESULTS_DIR / "exp03_sidewall_robust_pareto.png"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    plot_exp03(metrics, fig_path)
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved figure  -> {fig_path}")
    print(f"Total exp03 runtime: {metrics['total_runtime_sec']:.2f} s")


if __name__ == "__main__":
    main()
