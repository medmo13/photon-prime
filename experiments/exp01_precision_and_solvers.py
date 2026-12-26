"""Experiment 01: q-BIC Scaling, Float32 Precision Breakdown, Solver Speed, and Inverse Design Demo."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax

from photon_prime.config import CANONICAL_GRATING, RESULTS_DIR
from photon_prime.benchmarks.fmmax_grating import solve_grating_spectrum
from photon_prime.solvers.rcwa_1d_hermitian import (
    _build_dimer_eps_1d,
    _eps_toeplitz_matrix,
    _solve_single_wl_eigh,
    solve_spectrum_eigh,
    transmittance_eigh,
)
from photon_prime.solvers.rcwa_1d_modefree import (
    _choose_num_doublings,
    _solve_single_wl_modefree,
    solve_spectrum_modefree,
    transmittance_modefree,
)

jax.config.update("jax_enable_x64", True)


def _locate_qbic(w1: float, w2: float, wl_hint: float, search_span: float) -> dict:
    """Adaptively zoom onto a high-Q q-BIC resonance and measure lambda0, T_min, FWHM, and Q."""
    spec = CANONICAL_GRATING
    delta = max(1e-4, abs(w1 - w2))
    # Textbook scaling: FWHM scales proportionally to delta^2 (not 1/delta^2!)
    est_fwhm = max(1.5e-5, 0.0036 * (delta / 0.06) ** 2)
    span = min(search_span, max(0.002, 80.0 * est_fwhm))
    n_scan = max(241, min(1201, int(np.ceil(2.0 * span / (0.25 * est_fwhm)))))
    wls_scan = np.linspace(wl_hint - span, wl_hint + span, n_scan)
    res_scan = solve_spectrum_eigh(wls_scan, w1, w2, spec=spec, max_order=24, dtype="float64")
    wl_min = float(wls_scan[int(np.argmin(res_scan["T"]))])

    # Zoom tightly to resolve FWHM accurately even at Q ~ 50,000
    half_win = max(6.0 * est_fwhm, 4.0 * (2.0 * span / (n_scan - 1)))
    fwhm = est_fwhm
    T_min = 1.0
    for _ in range(2):
        wls_zoom = np.linspace(wl_min - half_win, wl_min + half_win, 241)
        res_zoom = solve_spectrum_eigh(wls_zoom, w1, w2, spec=spec, max_order=24, dtype="float64")
        T = res_zoom["T"]
        idx = int(np.argmin(T))
        wl_min = float(wls_zoom[idx])
        T_min = float(T[idx])
        left_pk = float(np.max(T[: max(idx, 1)]))
        right_pk = float(np.max(T[min(idx + 1, len(T) - 1) :]))
        half_lvl = 0.5 * (T_min + 0.5 * (left_pk + right_pk))
        below = np.where(T <= half_lvl)[0]
        if len(below) >= 2:
            fwhm = float(wls_zoom[below[-1]] - wls_zoom[below[0]])
            half_win = 4.0 * fwhm
        else:
            half_win *= 0.35

    q_val = float(wl_min / fwhm)
    return {
        "lambda0_um": wl_min,
        "T_min": T_min,
        "fwhm_um": fwhm,
        "Q": q_val,
    }


def _run_fmmax_f32_and_f64_batch(cases: list[dict]) -> dict:
    """Run FMMAX in pure float32 (JAX_ENABLE_X64=0 subprocess) and float64 reference."""
    helper = """
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["JAX_PLATFORMS"] = "cpu"
import json, sys, numpy as np, jax, jax.numpy as jnp, fmmax

enable_x64 = bool(int(sys.argv[1]))
jax.config.update("jax_enable_x64", enable_x64)
rdtype = jnp.float64 if enable_x64 else jnp.float32
cdtype = jnp.complex128 if enable_x64 else jnp.complex64

payload = json.loads(sys.stdin.read())
period_x, thickness, n_si, n_sub, n_air = 0.90, 0.25, 3.48, 1.45, 1.0
lattice = fmmax.LatticeVectors(u=jnp.array([period_x, 0.0], dtype=rdtype), v=jnp.array([0.0, 1e-3 * period_x], dtype=rdtype))
expansion = fmmax.generate_expansion(lattice, 51, fmmax.Truncation.PARALLELOGRAMIC)
x_grid, _ = fmmax.unit_cell_coordinates(lattice, (512, 1))
x_1d = x_grid[:, 0].astype(rdtype)

def build_eps(w1, w2, smooth_beta=None):
    c1, c2 = 0.25 * period_x, 0.75 * period_x
    if smooth_beta is None:
        dx = period_x / 512.0
        lo, hi = x_1d - 0.5 * dx, x_1d + 0.5 * dx
        ov1 = jnp.clip((jnp.minimum(hi, c1 + 0.5 * w1) - jnp.maximum(lo, c1 - 0.5 * w1)) / dx, 0.0, 1.0)
        ov2 = jnp.clip((jnp.minimum(hi, c2 + 0.5 * w2) - jnp.maximum(lo, c2 - 0.5 * w2)) / dx, 0.0, 1.0)
        fill = jnp.clip(ov1 + ov2, 0.0, 1.0)
    else:
        m1 = jax.nn.sigmoid(smooth_beta * (0.5 * w1 - jnp.abs(x_1d - c1)))
        m2 = jax.nn.sigmoid(smooth_beta * (0.5 * w2 - jnp.abs(x_1d - c2)))
        fill = jnp.clip(m1 + m2, 0.0, 1.0)
    return (n_air**2 + (n_si**2 - n_air**2) * fill)[:, None]

inc_amp = jnp.zeros((2 * expansion.num_terms, 1), dtype=cdtype).at[0, 0].set(1.0 + 0.0j)

def single_T(wl, eps_gr):
    k_in = fmmax.plane_wave_in_plane_wavevector(wl, jnp.asarray(0.0, dtype=rdtype), jnp.asarray(0.0, dtype=rdtype), jnp.asarray(n_air**2, dtype=rdtype))
    sa = fmmax.eigensolve_isotropic_media(wl, k_in, lattice, jnp.asarray([[n_air**2]], dtype=rdtype), expansion, fmmax.Formulation.FFT)
    sg = fmmax.eigensolve_isotropic_media(wl, k_in, lattice, eps_gr, expansion, fmmax.Formulation.FFT)
    ss = fmmax.eigensolve_isotropic_media(wl, k_in, lattice, jnp.asarray([[n_sub**2]], dtype=rdtype), expansion, fmmax.Formulation.FFT)
    sm = fmmax.stack_s_matrix([sa, sg, ss], [jnp.asarray(0.0, dtype=rdtype), jnp.asarray(thickness, dtype=rdtype), jnp.asarray(0.0, dtype=rdtype)], force_x64_solve=enable_x64)
    ta = sm.s11 @ inc_amp
    inc_f, _ = fmmax.directional_poynting_flux(inc_amp, jnp.zeros_like(inc_amp), sa)
    tr_f, _ = fmmax.directional_poynting_flux(ta, jnp.zeros_like(ta), ss)
    return jnp.sum(tr_f) / jnp.sum(inc_f)

vmap_T = jax.jit(jax.vmap(single_T, in_axes=(0, None)))
vg_T = jax.jit(jax.value_and_grad(lambda wl, ws: single_T(wl, build_eps(ws[0], ws[1], None)), argnums=1))

out = []
for c in payload:
    T_arr = vmap_T(jnp.asarray(c["wls"], dtype=rdtype), build_eps(c["w1"], c["w2"], None))
    val, grad = vg_T(jnp.asarray(c["wl_slope"], dtype=rdtype), jnp.asarray([c["w1"], c["w2"]], dtype=rdtype))
    out.append({"T": np.asarray(T_arr, dtype=np.float64).tolist(), "grad": np.asarray(grad, dtype=np.float64).tolist()})
print(json.dumps(out))
"""
    env = {k: v for k, v in os.environ.items()}
    res_f32 = subprocess.run(
        [sys.executable, "-c", helper, "0"],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    res_f64 = subprocess.run(
        [sys.executable, "-c", helper, "1"],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return {
        "f32": json.loads(res_f32.stdout),
        "f64": json.loads(res_f64.stdout),
    }


def _benchmark_solvers(wls: np.ndarray) -> dict:
    """Measure warm-JIT per-wavelength runtime (ms/wl) for all solvers at N=49 harmonics."""
    spec = CANONICAL_GRATING
    w1, w2 = spec.w1_asym, spec.w2_asym
    timings_ms_per_wl: dict[str, float] = {}

    def _bench(name: str, fn) -> None:
        _ = fn()  # warmup compile
        runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            out = fn()
            _ = float(np.sum(out["T"]))
            runs.append((time.perf_counter() - t0) * 1000.0 / len(wls))
        timings_ms_per_wl[name] = float(np.median(runs))

    _bench("FMMAX (2D eig, f64)", lambda: solve_grating_spectrum(wls, w1, w2, approximate_num_terms=51))
    _bench("1D eigh (f64)", lambda: solve_spectrum_eigh(wls, w1, w2, max_order=24, dtype="float64"))
    _bench("1D eigh (f32)", lambda: solve_spectrum_eigh(wls, w1, w2, max_order=24, dtype="float32"))
    _bench("1D Mode-Free (f64)", lambda: solve_spectrum_modefree(wls, w1, w2, max_order=24, precision="float64"))
    _bench("1D Mode-Free (f32)", lambda: solve_spectrum_modefree(wls, w1, w2, max_order=24, precision="float32"))
    _bench("1D Mode-Free (mixed)", lambda: solve_spectrum_modefree(wls, w1, w2, max_order=24, precision="mixed"))
    _bench("1D Mode-Free (ozaki)", lambda: solve_spectrum_modefree(wls, w1, w2, max_order=24, precision="ozaki"))
    return timings_ms_per_wl


def _run_inverse_design_demo() -> dict:
    """4-stage frequency continuation (jax.grad + optax.adam) shifting q-BIC to 1.340 um."""
    spec = CANONICAL_GRATING
    stages = [1.327, 1.331, 1.336, 1.340]
    wl_target = stages[-1]
    max_order = 24
    x_1d = (jnp.arange(spec.fmmax_nx, dtype=jnp.float64) + 0.5) * (spec.period_x / spec.fmmax_nx)
    n_doublings = _choose_num_doublings(1.310, spec.period_x, spec.thickness, max_order, spec.n_si)

    def loss_fn(wl_k: jax.Array, widths: jax.Array) -> jax.Array:
        eps_1d = _build_dimer_eps_1d(
            x_1d, widths[0], widths[1], spec, smooth_beta=None, real_dtype=jnp.float64
        )
        eps_mat = _eps_toeplitz_matrix(eps_1d, max_order, jnp.complex128)
        _, t_dip = _solve_single_wl_modefree(
            wl_k, eps_mat, spec, max_order, n_doublings, 0.0, "float64"
        )
        _, t_lo = _solve_single_wl_modefree(
            wl_k - 0.012, eps_mat, spec, max_order, n_doublings, 0.0, "float64"
        )
        _, t_hi = _solve_single_wl_modefree(
            wl_k + 0.012, eps_mat, spec, max_order, n_doublings, 0.0, "float64"
        )
        return t_dip**2 + 0.05 * (1.0 - t_lo) ** 2 + 0.05 * (1.0 - t_hi) ** 2

    step_vg = jax.jit(jax.value_and_grad(loss_fn, argnums=1))
    opt_coarse = optax.adam(learning_rate=0.0025)
    opt_polish = optax.adam(learning_rate=0.0012)
    params = jnp.asarray([spec.w1_asym, spec.w2_asym], dtype=jnp.float64)
    opt_state = opt_coarse.init(params)

    # Warmup compile before timing continuation loop
    l0, _ = step_vg(jnp.asarray(stages[0], dtype=jnp.float64), params)
    l0.block_until_ready()

    t0 = time.perf_counter()
    history = []
    for wl_s in stages[:-1]:
        wl_j = jnp.asarray(wl_s, dtype=jnp.float64)
        for _ in range(15):
            loss_val, grads = step_vg(wl_j, params)
            updates, opt_state = opt_coarse.update(grads, opt_state, params)
            params = jnp.clip(optax.apply_updates(params, updates), 0.14, 0.39)
            history.append(float(loss_val))

    wl_final = jnp.asarray(stages[-1], dtype=jnp.float64)
    opt_state_polish = opt_polish.init(params)
    for _ in range(35):
        loss_val, grads = step_vg(wl_final, params)
        updates, opt_state_polish = opt_polish.update(grads, opt_state_polish, params)
        params = jnp.clip(optax.apply_updates(params, updates), 0.14, 0.39)
        history.append(float(loss_val))
    elapsed = time.perf_counter() - t0

    w1_opt, w2_opt = float(params[0]), float(params[1])
    t_target, _ = transmittance_modefree(
        wl_target, w1_opt, w2_opt, smooth_beta=None, precision="float64"
    )
    return {
        "wl_target_um": wl_target,
        "stages_um": stages,
        "w_init": [spec.w1_asym, spec.w2_asym],
        "w_opt": [w1_opt, w2_opt],
        "loss_init": history[0],
        "loss_final": history[-1],
        "T_at_target": float(t_target),
        "elapsed_s": float(elapsed),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_total_start = time.perf_counter()
    spec = CANONICAL_GRATING

    # --- Panel A: Textbook q-BIC Q vs delta scaling ---
    deltas = [0.06, 0.03, 0.015, 0.005]
    q_records = []
    wl_hint = 1.323
    for i, d in enumerate(deltas):
        w1 = 0.27 + 0.5 * d
        w2 = 0.27 - 0.5 * d
        span = 0.012 if i == 0 else 0.004
        info = _locate_qbic(w1, w2, wl_hint=wl_hint, search_span=span)
        wl_hint = info["lambda0_um"]
        info["delta_um"] = d
        info["w1"] = w1
        info["w2"] = w2
        q_records.append(info)
        print(f"delta={d*1e3:4.1f} nm -> lambda0={info['lambda0_um']:.5f} um, FWHM={info['fwhm_um']*1e3:.4f} nm, Q={info['Q']:.0f}")

    log_d = np.log10([r["delta_um"] for r in q_records])
    log_q = np.log10([r["Q"] for r in q_records])
    slope_q = float(np.polyfit(log_d, log_q, 1)[0])

    # --- Panel B: Float32 Precision Breakdown across Q ---
    fm_cases = []
    for r in q_records:
        wls = np.linspace(r["lambda0_um"] - 2.0 * r["fwhm_um"], r["lambda0_um"] + 2.0 * r["fwhm_um"], 21)
        wl_slope = r["lambda0_um"] + 0.5 * r["fwhm_um"]
        fm_cases.append({"delta_um": r["delta_um"], "w1": r["w1"], "w2": r["w2"], "wls": wls.tolist(), "wl_slope": wl_slope})

    fm_batch = _run_fmmax_f32_and_f64_batch(fm_cases)

    precision_curves: dict[str, list[dict]] = {
        "FMMAX (2D eig, f32)": [],
        "1D eigh (f32)": [],
        "1D Mode-Free (f32)": [],
        "1D Mode-Free (ozaki)": [],
    }

    for idx, (r, c) in enumerate(zip(q_records, fm_cases)):
        wls = np.asarray(c["wls"], dtype=np.float64)
        w1, w2, wl_s = c["w1"], c["w2"], c["wl_slope"]

        def _safe_rel(g_test: np.ndarray, g_ref: np.ndarray) -> float | None:
            val = float(np.linalg.norm(g_test - g_ref) / np.linalg.norm(g_ref))
            return val if np.isfinite(val) else None

        # FMMAX f32 vs f64
        t_fm32 = np.asarray(fm_batch["f32"][idx]["T"])
        t_fm64 = np.asarray(fm_batch["f64"][idx]["T"])
        g_fm32 = np.asarray(fm_batch["f32"][idx]["grad"])
        g_fm64 = np.asarray(fm_batch["f64"][idx]["grad"])
        precision_curves["FMMAX (2D eig, f32)"].append({
            "Q": r["Q"],
            "fwd_max_err": float(np.max(np.abs(t_fm32 - t_fm64))),
            "grad_rel_err": _safe_rel(g_fm32, g_fm64),
        })

        # 1D eigh f32 vs f64 (on-resonance subpixel gradient, smooth_beta=None)
        eigh_f64 = solve_spectrum_eigh(wls, w1, w2, dtype="float64")
        eigh_f32 = solve_spectrum_eigh(wls, w1, w2, dtype="float32")
        _, ge64 = transmittance_eigh(wl_s, w1, w2, smooth_beta=None, dtype="float64")
        _, ge32 = transmittance_eigh(wl_s, w1, w2, smooth_beta=None, dtype="float32")
        precision_curves["1D eigh (f32)"].append({
            "Q": r["Q"],
            "fwd_max_err": float(np.max(np.abs(eigh_f32["T"] - eigh_f64["T"]))),
            "grad_rel_err": _safe_rel(ge32, ge64),
        })

        # 1D Mode-Free f32 & Ozaki vs f64 (on-resonance subpixel gradient, smooth_beta=None)
        mf_f64 = solve_spectrum_modefree(wls, w1, w2, precision="float64")
        _, gmf64 = transmittance_modefree(wl_s, w1, w2, smooth_beta=None, precision="float64")
        for label, prec in [("1D Mode-Free (f32)", "float32"), ("1D Mode-Free (ozaki)", "ozaki")]:
            mf_p = solve_spectrum_modefree(wls, w1, w2, precision=prec)
            _, gmf_p = transmittance_modefree(wl_s, w1, w2, smooth_beta=None, precision=prec)
            precision_curves[label].append({
                "Q": r["Q"],
                "fwd_max_err": float(np.max(np.abs(mf_p["T"] - mf_f64["T"]))),
                "grad_rel_err": _safe_rel(gmf_p, gmf64),
            })

    # --- Panel C: Speed Benchmark ---
    bench_wls = np.linspace(1.25, 1.40, 101)
    speed_ms = _benchmark_solvers(bench_wls)
    print("Speed (ms/wl):", speed_ms)

    # --- Panel D: Etch Bias + 4-Stage Continuation Inverse Design Demo ---
    demo_wls = np.linspace(1.30, 1.365, 221)
    T_nom = solve_spectrum_modefree(demo_wls, spec.w1_asym, spec.w2_asym, precision="float64")["T"]
    T_plus = solve_spectrum_modefree(demo_wls, spec.w1_asym + 0.010, spec.w2_asym + 0.010, precision="float64")["T"]
    T_minus = solve_spectrum_modefree(demo_wls, spec.w1_asym - 0.010, spec.w2_asym - 0.010, precision="float64")["T"]
    inv_res = _run_inverse_design_demo()
    T_opt = solve_spectrum_modefree(
        demo_wls, inv_res["w_opt"][0], inv_res["w_opt"][1], smooth_beta=None, precision="float64"
    )["T"]
    print("Inverse design demo:", inv_res)

    # --- Save JSON Metrics ---
    total_elapsed = time.perf_counter() - t_total_start
    metrics = {
        "total_elapsed_s": float(total_elapsed),
        "q_scaling": q_records,
        "log_q_vs_log_delta_slope": slope_q,
        "precision_breakdown": precision_curves,
        "speed_ms_per_wl": speed_ms,
        "inverse_design_demo": inv_res,
    }
    (RESULTS_DIR / "exp01_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # --- Plot 2x2 Summary Figure ---
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0))
    axA, axB, axC, axD = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A
    d_nm = np.array([r["delta_um"] * 1e3 for r in q_records])
    q_arr = np.array([r["Q"] for r in q_records])
    axA.loglog(d_nm, q_arr, "o-", color="#2C5F8A", lw=2.0, ms=6.5, label=f"Measured $Q$ (slope = {slope_q:.2f})")
    d_fit = np.linspace(d_nm.min(), d_nm.max(), 50)
    q_ref = q_arr[0] * (d_nm[0] / d_fit) ** 2
    axA.loglog(d_fit, q_ref, "--", color="#7F8C8D", lw=1.4, label=r"Theory $Q \propto 1/\delta^2$ (slope = $-2$)")
    axA.set_xlabel(r"Asymmetry $\delta = w_1 - w_2$ (nm)")
    axA.set_ylabel("Quality Factor $Q$")
    axA.set_title("A. Quasi-BIC Scaling Law ($w_{\\mathrm{avg}} = 270$ nm)")
    axA.grid(True, which="both", alpha=0.25)
    axA.legend(loc="upper right", fontsize=8.5)

    # Panel B
    styles = {
        "FMMAX (2D eig, f32)": ("#C44E52", "s"),
        "1D eigh (f32)": ("#DD8452", "^"),
        "1D Mode-Free (f32)": ("#4C72B0", "o"),
        "1D Mode-Free (ozaki)": ("#55A868", "D"),
    }
    for label, pts in precision_curves.items():
        col, mk = styles[label]
        qs = [p["Q"] for p in pts]
        ferr = [max(p["fwd_max_err"], 1e-16) for p in pts]
        axB.loglog(qs, ferr, marker=mk, ls="-", color=col, lw=1.8, ms=5.5, label=f"{label} (fwd)")
        g_valid = [(p["Q"], max(p["grad_rel_err"], 1e-16)) for p in pts if p["grad_rel_err"] is not None]
        if g_valid:
            axB.loglog(
                [v[0] for v in g_valid],
                [v[1] for v in g_valid],
                marker=mk,
                ls="--",
                color=col,
                lw=1.2,
                ms=4.2,
                alpha=0.82,
                label=f"{label} (grad)",
            )
        for p in pts:
            if p["grad_rel_err"] is None:
                axB.loglog([p["Q"]], [0.45], marker="X", color=col, ms=8.0, ls="none")
                axB.annotate(
                    f"NaN grad\n({label.split(' (')[0]} f32)",
                    xy=(p["Q"], 0.45),
                    xytext=(p["Q"] * 0.55, 0.14),
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
                    fontsize=7.2,
                    color=col,
                )
    axB.axhline(1e-3, color="black", ls=":", lw=1.0, alpha=0.6)
    axB.text(1.1e4, 4.5e-4, "1e-3 threshold", fontsize=7.8, color="#333333")
    axB.set_ylim(2e-13, 1.0)
    axB.set_xlabel("Quality Factor $Q$")
    axB.set_ylabel("Error vs. float64 Reference")
    axB.set_title("B. Precision Breakdown: Forward (solid) & Grad (dashed)")
    axB.grid(True, which="both", alpha=0.25)
    axB.legend(loc="lower right", fontsize=7.0, ncol=2, frameon=True)

    # Panel C
    names = list(speed_ms.keys())
    vals = [speed_ms[k] for k in names]
    fm_ms = speed_ms["FMMAX (2D eig, f64)"]
    colors_c = ["#C44E52" if "FMMAX" in n else ("#55A868" if "ozaki" in n or "mixed" in n else "#4C72B0") for n in names]
    y_pos = np.arange(len(names))
    axC.barh(y_pos, vals, color=colors_c, alpha=0.88)
    axC.set_yticks(y_pos)
    axC.set_yticklabels(names, fontsize=8.5)
    axC.invert_yaxis()
    axC.set_xscale("log")
    axC.set_xlabel("Runtime per Wavelength (ms / wl, CPU, $N=49$)")
    axC.set_title("C. Solver Throughput Comparison")
    axC.set_xlim(min(vals) * 0.6, max(vals) * 3.8)
    for yp, v in zip(y_pos, vals):
        axC.text(v * 1.12, yp, f"{v:.2f} ms ({fm_ms / v:.1f}x)", va="center", fontsize=8.0)
    axC.grid(True, axis="x", which="both", alpha=0.25)

    # Panel D
    axD.plot(demo_wls, T_nom, color="#2C5F8A", lw=2.0, label="Nominal ($0.30, 0.24\\,\\mu$m)")
    axD.plot(demo_wls, T_plus, "--", color="#DD8452", lw=1.5, label="$+10$ nm over-etch")
    axD.plot(demo_wls, T_minus, "-.", color="#8172B3", lw=1.5, label="$-10$ nm under-etch")
    axD.plot(
        demo_wls,
        T_opt,
        color="#55A868",
        lw=2.1,
        label=f"Continuation ({inv_res['elapsed_s']:.2f}s) -> $1.340\\,\\mu$m",
    )
    axD.axvline(inv_res["wl_target_um"], color="#55A868", ls=":", lw=1.2)
    axD.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    axD.set_ylabel(r"Transmittance $T(\lambda)$")
    axD.set_title(r"D. Etch Sensitivity ($\pm 10$ nm) & First 1s JAX Inverse Design")
    axD.set_ylim(-0.04, 1.06)
    axD.grid(True, alpha=0.25)
    axD.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Empirical Lab: Quasi-BIC Physics, Float32 Breakdown, Ozaki Mixed-Precision & Speed",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = RESULTS_DIR / "exp01_qbic_precision_and_speed.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Done in {total_elapsed:.2f}s -> {out_png}")


if __name__ == "__main__":
    main()
