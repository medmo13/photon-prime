"""Cross-solver verification for the canonical 1D q-BIC Si-on-SiO2 grating."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from photon_prime.benchmarks.fmmax_grating import (
    solve_grating_spectrum,
    verify_autodiff_gradient,
)
from photon_prime.config import CANONICAL_GRATING, MEEP_PYTHON, RESULTS_DIR


def _run_meep_subprocess(
    w1: float,
    w2: float,
    wl_min: float,
    wl_max: float,
    nfreq: int,
    resolution: int,
    out_path: Path,
) -> dict:
    """Execute Meep grating script in the isolated micromamba environment."""
    cmd = [
        str(MEEP_PYTHON),
        "-m",
        "photon_prime.benchmarks.meep_grating",
        "--period",
        str(CANONICAL_GRATING.period_x),
        "--thickness",
        str(CANONICAL_GRATING.thickness),
        "--w1",
        str(w1),
        "--w2",
        str(w2),
        "--n-si",
        str(CANONICAL_GRATING.n_si),
        "--n-sub",
        str(CANONICAL_GRATING.n_sub),
        "--wl-min",
        f"{wl_min:.6f}",
        "--wl-max",
        f"{wl_max:.6f}",
        "--nfreq",
        str(nfreq),
        "--resolution",
        str(resolution),
        "--out",
        str(out_path),
    ]
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    if proc.stdout.strip():
        print(proc.stdout.strip())
    return json.loads(out_path.read_text(encoding="utf-8"))


def _estimate_fano_q(w1: float, w2: float, wl_center: float) -> dict:
    """Estimate q-BIC minimum wavelength, FWHM, and Q-factor on a fine local grid."""
    fine_wls = np.linspace(wl_center - 0.015, wl_center + 0.015, 101)
    fine_res = solve_grating_spectrum(fine_wls, w1, w2)
    T_fine = fine_res["T"]
    idx_min = int(np.argmin(T_fine))
    wl_min = float(fine_wls[idx_min])
    T_min = float(T_fine[idx_min])

    left_peak = float(np.max(T_fine[: max(idx_min, 1)]))
    right_bg = float(np.max(T_fine[min(idx_min + 1, len(T_fine) - 1) :]))
    ref_high = 0.5 * (left_peak + right_bg)
    half_level = 0.5 * (T_min + ref_high)

    below = np.where(T_fine <= half_level)[0]
    if len(below) >= 2:
        fwhm = float(fine_wls[below[-1]] - fine_wls[below[0]])
        q_est = float(wl_min / fwhm) if fwhm > 0 else float("nan")
    else:
        fwhm = float("nan")
        q_est = float("nan")

    return {
        "fine_wl_min": wl_min,
        "fine_T_min": T_min,
        "fwhm_um": fwhm,
        "q_factor": q_est,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify FMMAX vs Meep canonical q-BIC parity.")
    parser.add_argument(
        "--force-meep",
        action="store_true",
        help="Re-run Meep FDTD even if cached JSON results exist.",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    spec = CANONICAL_GRATING

    # 1. Coarse FMMAX scan [1.10, 2.00] um to locate the q-BIC resonance dynamically
    coarse_wls = np.linspace(1.10, 2.00, 121)
    t0 = time.perf_counter()
    coarse_sym = solve_grating_spectrum(coarse_wls, spec.w_sym, spec.w_sym)
    coarse_asym = solve_grating_spectrum(coarse_wls, spec.w1_asym, spec.w2_asym)
    coarse_time = time.perf_counter() - t0

    diff_coarse = np.abs(coarse_asym["T"] - coarse_sym["T"])
    lambda0_coarse = float(coarse_wls[int(np.argmax(diff_coarse))])
    wl_min = round(lambda0_coarse - 0.12, 3)
    wl_max = round(lambda0_coarse + 0.12, 3)
    print(
        f"Coarse FMMAX scan ({coarse_time:.2f}s): q-BIC near {lambda0_coarse:.4f} um -> "
        f"zoom band [{wl_min:.3f}, {wl_max:.3f}] um"
    )

    # 2. Load or run Meep on zoomed parity band
    nfreq = 121
    sym_json = RESULTS_DIR / "meep_grating_sym.json"
    asym_json = RESULTS_DIR / "meep_grating_asym.json"

    if not args.force_meep and sym_json.exists():
        meep_sym = json.loads(sym_json.read_text(encoding="utf-8"))
        print(f"Loaded cached Meep sym -> {sym_json} (res={meep_sym['resolution']})")
    else:
        meep_sym = _run_meep_subprocess(
            spec.w_sym, spec.w_sym, wl_min, wl_max, nfreq, spec.meep_resolution, sym_json
        )

    if not args.force_meep and asym_json.exists():
        meep_asym = json.loads(asym_json.read_text(encoding="utf-8"))
        print(f"Loaded cached Meep asym -> {asym_json} (res={meep_asym['resolution']})")
    else:
        meep_asym = _run_meep_subprocess(
            spec.w1_asym, spec.w2_asym, wl_min, wl_max, nfreq, spec.meep_resolution, asym_json
        )

    wls_sym = np.asarray(meep_sym["wavelengths"], dtype=np.float64)
    wls_asym = np.asarray(meep_asym["wavelengths"], dtype=np.float64)

    # 3. Evaluate FMMAX on the exact Meep wavelength grids (zero interpolation error)
    t_f0 = time.perf_counter()
    fm_sym = solve_grating_spectrum(wls_sym, spec.w_sym, spec.w_sym)
    t_f1 = time.perf_counter()
    fm_asym = solve_grating_spectrum(wls_asym, spec.w1_asym, spec.w2_asym)
    t_f2 = time.perf_counter()

    asym_rms_T = float(np.sqrt(np.mean((np.asarray(meep_asym["T"]) - fm_asym["T"]) ** 2)))
    if args.force_meep and asym_rms_T >= 0.025 and meep_asym["resolution"] < 100:
        print(
            f"Asym RMS(T)={asym_rms_T:.4f} at res={meep_asym['resolution']} >= 0.025; "
            "upgrading Meep asym run to res=100..."
        )
        meep_asym = _run_meep_subprocess(
            spec.w1_asym, spec.w2_asym, wl_min, wl_max, nfreq, 100, asym_json
        )
        wls_asym = np.asarray(meep_asym["wavelengths"], dtype=np.float64)
        fm_asym = solve_grating_spectrum(wls_asym, spec.w1_asym, spec.w2_asym)
        asym_rms_T = float(np.sqrt(np.mean((np.asarray(meep_asym["T"]) - fm_asym["T"]) ** 2)))

    # 4. Harmonic convergence (N=51, 71, 91) and autodiff verification
    fm_51 = solve_grating_spectrum(wls_asym, spec.w1_asym, spec.w2_asym, approximate_num_terms=51)
    fm_91 = solve_grating_spectrum(wls_asym, spec.w1_asym, spec.w2_asym, approximate_num_terms=91)

    conv_51_vs_71_max = float(np.max(np.abs(fm_51["T"] - fm_asym["T"])))
    conv_71_vs_91_max = float(np.max(np.abs(fm_asym["T"] - fm_91["T"])))

    idx_fm_min = int(np.argmin(fm_asym["T"]))
    idx_mp_min = int(np.argmin(meep_asym["T"]))
    lambda0_fmmax = float(wls_asym[idx_fm_min])
    lambda0_meep = float(wls_asym[idx_mp_min])
    lambda0_rel_err_pct = float(abs(lambda0_fmmax - lambda0_meep) / lambda0_fmmax * 100.0)

    q_info = _estimate_fano_q(spec.w1_asym, spec.w2_asym, lambda0_fmmax)
    lambda0_fmmax_fine = float(q_info["fine_wl_min"])
    grad_check = verify_autodiff_gradient(lambda0_fmmax_fine, spec.w1_asym, spec.w2_asym)

    # 5. Sub-grid Yee dispersion shift & lineshape-aligned RMS
    # Build dense FMMAX curve covering [wl_min - 0.006, wl_max + 0.006] for continuous shift fit,
    # then verify the aligned RMS with an exact FMMAX evaluation at (wls_asym - delta_lambda0_um).
    dense_wls = np.unique(
        np.concatenate(
            [
                np.linspace(wl_min - 0.006, wl_max + 0.006, 121),
                np.linspace(1.310, 1.336, 101),
            ]
        )
    )
    fm_dense = solve_grating_spectrum(dense_wls, spec.w1_asym, spec.w2_asym)
    fm_sym_dense = fm_sym
    spline_T = CubicSpline(dense_wls, fm_dense["T"])

    R_mp_sym = np.asarray(meep_sym["R"], dtype=np.float64)
    T_mp_sym = np.asarray(meep_sym["T"], dtype=np.float64)
    R_mp_asym = np.asarray(meep_asym["R"], dtype=np.float64)
    T_mp_asym = np.asarray(meep_asym["T"], dtype=np.float64)

    opt = minimize_scalar(
        lambda dw: float(np.mean((T_mp_asym - spline_T(wls_asym - dw)) ** 2)),
        bounds=(-0.005, 0.005),
        method="bounded",
    )
    delta_lambda0_um = float(opt.x)
    delta_lambda0_nm = float(delta_lambda0_um * 1e3)
    delta_lambda0_rel_pct = float(abs(delta_lambda0_um) / lambda0_fmmax_fine * 100.0)

    fm_aligned = solve_grating_spectrum(wls_asym - delta_lambda0_um, spec.w1_asym, spec.w2_asym)
    asym_aligned_rms_T = float(np.sqrt(np.mean((T_mp_asym - fm_aligned["T"]) ** 2)))

    off_res_mask = np.abs(wls_asym - lambda0_fmmax_fine) > 3.0 * q_info["fwhm_um"]
    asym_off_resonance_rms_T = float(
        np.sqrt(np.mean((T_mp_asym[off_res_mask] - fm_asym["T"][off_res_mask]) ** 2))
    )

    sym_rms_T = float(np.sqrt(np.mean((T_mp_sym - fm_sym["T"]) ** 2)))
    fmmax_max_energy_err = float(
        max(
            np.max(np.abs(fm_sym["R"] + fm_sym["T"] - 1.0)),
            np.max(np.abs(fm_asym["R"] + fm_asym["T"] - 1.0)),
        )
    )
    meep_sym_max_energy_err = float(np.max(np.abs(R_mp_sym + T_mp_sym - 1.0)))
    meep_asym_max_energy_err = float(np.max(np.abs(R_mp_asym + T_mp_asym - 1.0)))

    metrics = {
        "zoom_band_um": [float(wl_min), float(wl_max)],
        "nfreq": nfreq,
        "fmmax_num_terms_default": int(fm_asym["num_terms"]),
        "fmmax_num_terms_51": int(fm_51["num_terms"]),
        "fmmax_num_terms_91": int(fm_91["num_terms"]),
        "fmmax_sym_elapsed_s": float(t_f1 - t_f0),
        "fmmax_asym_elapsed_s": float(t_f2 - t_f1),
        "meep_sym_resolution": int(meep_sym["resolution"]),
        "meep_asym_resolution": int(meep_asym["resolution"]),
        "meep_sym_elapsed_s": float(meep_sym["elapsed_s"]),
        "meep_asym_elapsed_s": float(meep_asym["elapsed_s"]),
        "fmmax_max_energy_err": fmmax_max_energy_err,
        "meep_sym_max_energy_err": meep_sym_max_energy_err,
        "meep_asym_max_energy_err": meep_asym_max_energy_err,
        "fmmax_conv_51_vs_71_max": conv_51_vs_71_max,
        "fmmax_conv_71_vs_91_max": conv_71_vs_91_max,
        "fmmax_grad_rel_error": float(grad_check["rel_error"]),
        "fmmax_grad_check": grad_check,
        "sym_min_T_fmmax": float(np.min(fm_sym["T"])),
        "sym_min_T_meep": float(np.min(T_mp_sym)),
        "asym_min_T_fmmax": float(np.min(fm_asym["T"])),
        "asym_min_T_meep": float(np.min(T_mp_asym)),
        "lambda0_fmmax_um": lambda0_fmmax,
        "lambda0_fmmax_fine_um": lambda0_fmmax_fine,
        "lambda0_meep_um": lambda0_meep,
        "lambda0_rel_err_pct": lambda0_rel_err_pct,
        "delta_lambda0_um": delta_lambda0_um,
        "delta_lambda0_nm": delta_lambda0_nm,
        "delta_lambda0_rel_pct": delta_lambda0_rel_pct,
        "sym_rms_T": sym_rms_T,
        "asym_rms_T": asym_rms_T,
        "asym_aligned_rms_T": asym_aligned_rms_T,
        "asym_off_resonance_rms_T": asym_off_resonance_rms_T,
        "q_bic_estimate": q_info,
    }

    metrics_path = RESULTS_DIR / "parity_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Saved parity metrics ->", metrics_path)
    print(json.dumps(metrics, indent=2))

    # 6. Plot publication-clean parity figure
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.4, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1]}
    )

    ax1.plot(
        fm_sym_dense["wavelengths"],
        fm_sym_dense["T"],
        color="#4C72B0",
        lw=2.0,
        label="FMMAX Symmetric ($w_1=w_2=0.27\\,\\mu$m, dark BIC)",
    )
    ax1.plot(
        wls_sym[::3],
        T_mp_sym[::3],
        "o",
        color="#4C72B0",
        ms=4.3,
        mfc="white",
        mew=1.2,
        label="Meep FDTD Symmetric ($\\mathrm{res}=80$)",
    )

    ax1.plot(
        dense_wls,
        fm_dense["T"],
        color="#C44E52",
        lw=2.0,
        label="FMMAX Asymmetric ($w_1=0.30, w_2=0.24\\,\\mu$m, q-BIC)",
    )
    near_res = np.abs(wls_asym - lambda0_fmmax_fine) <= 0.015
    asym_idx = np.unique(
        np.concatenate([np.arange(0, len(wls_asym), 3), np.where(near_res)[0]])
    )
    ax1.plot(
        wls_asym[asym_idx],
        T_mp_asym[asym_idx],
        "s",
        color="#C44E52",
        ms=3.8,
        mfc="none",
        mew=1.2,
        label="Meep FDTD Asymmetric ($\\mathrm{res}=100$)",
    )

    ax1.axvline(lambda0_fmmax_fine, color="#C44E52", ls="--", lw=1.0, alpha=0.55)
    ax1.annotate(
        f"q-BIC $\\lambda_0 = {lambda0_fmmax_fine:.4f}\\,\\mu$m ($Q \\approx {q_info['q_factor']:.0f}$)\n"
        f"Meep Yee shift $\\Delta\\lambda_0 = {delta_lambda0_nm:+.2f}$ nm ({delta_lambda0_rel_pct:.2f}%)",
        xy=(lambda0_fmmax_fine, q_info["fine_T_min"]),
        xytext=(lambda0_fmmax_fine + 0.026, 0.44),
        arrowprops={"arrowstyle": "->", "color": "#8B2629", "lw": 1.0},
        fontsize=8.8,
        color="#8B2629",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#E0B4B4", "alpha": 0.92},
    )
    ax1.set_ylabel("Transmittance $T(\\lambda)$")
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_title(
        "Cross-Solver Parity: Dimerized Si-on-SiO$_2$ Grating (TE, $\\Lambda=0.90\\,\\mu$m, $h=0.25\\,\\mu$m)"
    )
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True)

    ax2.plot(
        wls_sym,
        T_mp_sym - fm_sym["T"],
        color="#4C72B0",
        lw=1.3,
        label=f"$\\Delta T$ Sym (RMS={sym_rms_T:.4f})",
    )
    ax2.plot(
        wls_asym,
        T_mp_asym - fm_asym["T"],
        color="#C44E52",
        lw=1.0,
        alpha=0.45,
        label=f"$\\Delta T$ Asym raw (RMS={asym_rms_T:.4f})",
    )
    ax2.plot(
        wls_asym,
        T_mp_asym - fm_aligned["T"],
        color="#8172B3",
        lw=1.5,
        label=f"$\\Delta T$ Asym aligned (RMS={asym_aligned_rms_T:.4f})",
    )
    ax2.plot(
        wls_asym,
        (R_mp_asym + T_mp_asym) - 1.0,
        color="#55A868",
        lw=1.1,
        ls=":",
        label=f"Meep $R+T-1$ (max={meep_asym_max_energy_err:.2e})",
    )
    ax2.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax2.set_xlabel("Wavelength $\\lambda$ ($\\mu$m)")
    ax2.set_ylabel("Residual")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.9, ncol=2, frameon=True)

    fig.tight_layout()
    plot_path = RESULTS_DIR / "parity_check_grating.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print("Saved parity plot ->", plot_path)


if __name__ == "__main__":
    main()
