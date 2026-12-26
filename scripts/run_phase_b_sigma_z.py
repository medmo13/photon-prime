"""Phase B physics study: origin of the 82-deg slanted-sidewall |t_sp| peak.

Sweeps sidewall slant theta_sw in [90.0, 75.0] deg and wavelength lambda in [1.48, 1.62] um
at oblique incidence (kx0=0.12, ky0=0.08) using photon_prime.vector3d (ps16, M=5, L=8).

Measures:
  1. 2D map |t_sp|(lambda, theta_sw) + Jones magnitudes (|t_ss|, |t_pp|, |t_sp|, |t_ps|),
     T_s, T_p, and energy conservation error.
  2. Oxide-clad (eps_sup = eps_sub = eps_SiO2) vertical mirror-symmetry breaking
     |r_up - r_down|(lambda) at theta_sw = 90, 82, 75 deg.
  3. At lambda = 1.55 um and at each angle's peak-conversion wavelength lambda_peak(theta_sw):
       - Exact Feshbach odd/even operator coupling ratio ||H_odd||_F / ||H_even||_F
       - Exact 3D Cartesian multipole breakdown (sigma_ed, sigma_md, sigma_td, sigma_eq, sigma_mq)
  4. Saves JSON to results/phase_b_sigma_z/sigma_z_sweep.json and a multi-panel publication
     figure to results/phase_b_sigma_z/fig_sigma_z_82deg_peak.png.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from photon_prime.vector3d.fields_multipoles import compute_3d_fields_and_multipoles
from photon_prime.vector3d.geometry_2d import ssp_2d_slanted_layers
from photon_prime.vector3d.materials import eps_si_sellmeier, eps_sio2_sellmeier
from photon_prime.vector3d.rcwa_3d import (
    Metasurface3DSpec,
    build_layer_pq_matrices,
    solve_3d_multilayer,
)

ROOT = Path("/home/mohammed/Desktop/Work_station/photon_prime")
OUT_DIR = ROOT / "results" / "phase_b_sigma_z"
OUT_JSON = OUT_DIR / "sigma_z_sweep.json"
OUT_FIG = OUT_DIR / "fig_sigma_z_82deg_peak.png"


def make_latent(spec: Metasurface3DSpec, device: torch.device) -> torch.Tensor:
    """Identical C4v unit-cell latent field used in exp3_fp32lu_ir_feshbach.py."""
    nx, ny = spec.grid_nx, spec.grid_ny
    x = torch.linspace(-0.5, 0.5, nx, device=device, dtype=torch.float64)
    y = torch.linspace(-0.5, 0.5, ny, device=device, dtype=torch.float64)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    return torch.cos(2.0 * math.pi * X) * torch.cos(2.0 * math.pi * Y) - 0.35 * (
        torch.cos(4.0 * math.pi * X) + torch.cos(4.0 * math.pi * Y)
    )


def build_slanted_stack(
    latent: torch.Tensor,
    theta_sw_deg: float,
    wl_um: float,
    spec: Metasurface3DSpec,
    nl: int = 8,
):
    eps_si = eps_si_sellmeier(torch.tensor(wl_um, device=latent.device, dtype=torch.float64))
    _, eps_l, nxl, nyl = ssp_2d_slanted_layers(
        latent,
        theta_sw_deg=theta_sw_deg,
        cd_bias_um=0.0,
        n_layers=nl,
        spec=spec,
        eps_si=eps_si,
        eps_hole=1.0,
    )
    return eps_l.to(torch.complex128), nxl, nyl


def feshbach_coupling_ratio(
    eps_l: torch.Tensor,
    nxl: torch.Tensor,
    nyl: torch.Tensor,
    wl_um: float,
    kx0: float,
    ky0: float,
    spec: Metasurface3DSpec,
) -> float:
    """Exact ||H_odd||_F / ||H_even||_F under z -> H - z vertical mirror sigma_z."""
    dev = eps_l.device
    wl_t = torch.tensor([wl_um], device=dev, dtype=torch.float64)
    kx0_t = torch.tensor([kx0], device=dev, dtype=torch.float64)
    ky0_t = torch.tensor([ky0], device=dev, dtype=torch.float64)
    P, Q, _, _, _, _ = build_layer_pq_matrices(
        eps_l,
        wl_t,
        kx0_t,
        ky0_t,
        spec.period_x,
        spec.period_y,
        spec.max_order,
        formulation="normal",
        nx_layers=nxl,
        ny_layers=nyl,
    )
    P_even = 0.5 * (P + torch.flip(P, dims=[1]))
    P_odd = 0.5 * (P - torch.flip(P, dims=[1]))
    Q_even = 0.5 * (Q + torch.flip(Q, dims=[1]))
    Q_odd = 0.5 * (Q - torch.flip(Q, dims=[1]))
    h_even = math.sqrt(float(torch.sum(P_even.abs() ** 2 + Q_even.abs() ** 2).item()))
    h_odd = math.sqrt(float(torch.sum(P_odd.abs() ** 2 + Q_odd.abs() ** 2).item()))
    return h_odd / max(h_even, 1e-30)


def extract_jones_metrics(res) -> Dict[str, float]:
    Jt = res.J_t[0]
    Jr = res.J_r[0]
    return {
        "abs_t_ss": float(Jt[0, 0].abs().item()),
        "abs_t_sp": float(Jt[0, 1].abs().item()),
        "abs_t_ps": float(Jt[1, 0].abs().item()),
        "abs_t_pp": float(Jt[1, 1].abs().item()),
        "abs_r_sp": float(Jr[0, 1].abs().item()),
        "T_s": float(res.T_s[0].item()),
        "T_p": float(res.T_p[0].item()),
        "R_s": float(res.R_s[0].item()),
        "R_p": float(res.R_p[0].item()),
        "energy_err": float(res.energy_err[0].item()),
    }


def extract_multipoles(
    eps_l: torch.Tensor,
    nxl: torch.Tensor,
    nyl: torch.Tensor,
    wl_um: float,
    kx0: float,
    ky0: float,
    spec: Metasurface3DSpec,
    pol: str = "s",
) -> Dict[str, float]:
    mp = compute_3d_fields_and_multipoles(
        eps_l,
        wavelength_um=wl_um,
        kx0_norm=kx0,
        ky0_norm=ky0,
        pol=pol,
        spec=spec,
        formulation="normal",
        nx_layers=nxl,
        ny_layers=nyl,
    )
    sum_all = mp.sigma_ed + mp.sigma_md + mp.sigma_td + mp.sigma_eq + mp.sigma_mq
    denom = max(sum_all, 1e-30)
    return {
        "sigma_ed": float(mp.sigma_ed),
        "sigma_md": float(mp.sigma_md),
        "sigma_td": float(mp.sigma_td),
        "sigma_eq": float(mp.sigma_eq),
        "sigma_mq": float(mp.sigma_mq),
        "sigma_total": float(mp.sigma_total),
        "frac_ed": float(mp.sigma_ed / denom),
        "frac_md": float(mp.sigma_md / denom),
        "frac_td": float(mp.sigma_td / denom),
        "frac_eq": float(mp.sigma_eq / denom),
        "frac_mq": float(mp.sigma_mq / denom),
        "up_down_flux_ratio": float(mp.up_down_flux_ratio),
    }


def make_figure(data: dict, out_path: Path) -> None:
    thetas = np.array(data["theta_sw_deg"], dtype=float)
    wls = np.array(data["wavelengths_um"], dtype=float)
    t_sp_map = np.array(data["map_abs_t_sp"], dtype=float)  # (n_theta, n_wl)

    at_155 = data["at_1550nm"]
    at_peak = data["at_peak"]
    oxide = data["oxide_clad_asymmetry"]

    t_sp_155 = np.array([r["abs_t_sp"] for r in at_155], dtype=float)
    fesh_155 = np.array([r["feshbach_Hodd_over_Heven"] for r in at_155], dtype=float)
    wl_peak = np.array([r["wavelength_um"] for r in at_peak], dtype=float)
    t_sp_peak = np.array([r["abs_t_sp"] for r in at_peak], dtype=float)

    frac_ed = np.array([r["multipoles_s"]["frac_ed"] for r in at_155], dtype=float)
    frac_md = np.array([r["multipoles_s"]["frac_md"] for r in at_155], dtype=float)
    frac_td = np.array([r["multipoles_s"]["frac_td"] for r in at_155], dtype=float)
    frac_eq = np.array([r["multipoles_s"]["frac_eq"] for r in at_155], dtype=float)
    frac_mq = np.array([r["multipoles_s"]["frac_mq"] for r in at_155], dtype=float)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=220)
    fig.subplots_adjust(wspace=0.30, hspace=0.34, left=0.075, right=0.935, top=0.90, bottom=0.08)

    # Panel (a): 2D |t_sp|(lambda, theta_sw) map
    ax = axes[0, 0]
    im = ax.pcolormesh(
        wls, thetas, t_sp_map, shading="auto", cmap="inferno", vmin=0.0, vmax=float(np.max(t_sp_map))
    )
    ax.axvline(1.55, color="#56f0ff", ls="--", lw=1.25, label=r"$\lambda = 1.55\,\mu\mathrm{m}$")
    ax.plot(wl_peak, thetas, color="white", ls="none", marker="o", ms=3.5, mec="black", mew=0.5, label=r"Peak $\lambda_{\mathrm{res}}(\theta_{\mathrm{sw}})$")
    ax.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    ax.set_ylabel(r"Sidewall angle $\theta_{\mathrm{sw}}$ (deg)")
    ax.set_title(r"(a) $|t_{sp}|(\lambda, \theta_{\mathrm{sw}})$ Resonance Map")
    ax.invert_yaxis()
    ax.legend(loc="lower left", frameon=True, facecolor="black", framealpha=0.55, edgecolor="none", labelcolor="white")
    cbar = fig.colorbar(im, ax=ax, pad=0.02, aspect=24)
    cbar.set_label(r"$|t_{sp}|$")

    # Panel (b): |t_sp| vs Feshbach coupling ratio across theta_sw
    ax = axes[0, 1]
    l1, = ax.plot(thetas, t_sp_155, "o-", color="#d62728", lw=1.9, ms=4.8, label=r"$|t_{sp}|$ at $1.55\,\mu\mathrm{m}$")
    l2, = ax.plot(thetas, t_sp_peak, "s--", color="#ff7f0e", lw=1.5, ms=4.0, alpha=0.9, label=r"Peak $|t_{sp}|(\lambda_{\mathrm{res}})$")
    ax.axvline(82.0, color="#888888", ls=":", lw=1.1)
    ax.set_xlabel(r"Sidewall angle $\theta_{\mathrm{sw}}$ (deg)")
    ax.set_ylabel(r"Cross-polarization $|t_{sp}|$", color="#b02020")
    ax.tick_params(axis="y", labelcolor="#b02020")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.25, ls="--")

    ax2 = ax.twinx()
    l3, = ax2.plot(thetas, fesh_155, "^-", color="#1f77b4", lw=1.8, ms=4.5, label=r"$\|H_{\mathrm{odd}}\|_F / \|H_{\mathrm{even}}\|_F$")
    ax2.set_ylabel(r"Feshbach ratio $\|H_{\mathrm{odd}}\|_F / \|H_{\mathrm{even}}\|_F$", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    lines = [l1, l2, l3]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper left", frameon=True, framealpha=0.9)
    ax.set_title(r"(b) $|t_{sp}|$ vs. Feshbach $\sigma_z$-Odd Coupling")

    # Panel (c): 3D Cartesian multipole fractional powers at 1.55 um
    ax = axes[1, 0]
    ax.stackplot(
        thetas,
        frac_ed,
        frac_md,
        frac_td,
        frac_eq,
        frac_mq,
        labels=["ED", "MD", "TD", "EQ", "MQ"],
        colors=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"],
        alpha=0.88,
        edgecolor="white",
        linewidth=0.35,
    )
    ax.axvline(82.0, color="black", ls=":", lw=1.2)
    ax.set_xlabel(r"Sidewall angle $\theta_{\mathrm{sw}}$ (deg)")
    ax.set_ylabel("Multipole power fraction")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(thetas.max(), thetas.min())
    ax.set_title(r"(c) 3D Cartesian Multipoles at $1.55\,\mu\mathrm{m}$ ($s$-pol)")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.5), frameon=True, framealpha=0.88, ncol=1)

    # Panel (d): Oxide-clad |r_up - r_down| symmetry-breaking spectrum
    ax = axes[1, 1]
    colors_ox = {90.0: "#2ca02c", 82.0: "#d62728", 75.0: "#1f77b4"}
    for ang_key in ["90.0", "82.0", "75.0"]:
        ang = float(ang_key)
        entry = oxide[ang_key]
        r_diff = np.array(entry["abs_r_up_minus_r_down_ss"], dtype=float)
        r_diff_sp = np.array(entry["abs_r_up_minus_r_down_sp"], dtype=float)
        ax.plot(wls, r_diff, "-", color=colors_ox[ang], lw=1.8, label=rf"$\theta_{{\mathrm{{sw}}}}={ang:.0f}^\circ$ ($ss$)")
        if ang < 90.0:
            ax.plot(wls, r_diff_sp, "--", color=colors_ox[ang], lw=1.2, alpha=0.8, label=rf"$\theta_{{\mathrm{{sw}}}}={ang:.0f}^\circ$ ($sp$)")
    ax.axvline(1.55, color="#666666", ls=":", lw=1.1)
    ax.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    ax.set_ylabel(r"Oxide-clad $|r_{\uparrow} - r_{\downarrow}|$")
    ax.set_title(r"(d) $\sigma_z$ Asymmetry $|r_{\uparrow} - r_{\downarrow}|$ ($\mathrm{SiO_2}$ clad)")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, ncol=1)

    fig.suptitle(
        r"Origin of the $82^\circ$ Slanted-Sidewall $|t_{sp}|$ Peak ($M=5, L=8$, $k_{x0}=0.12, k_{y0}=0.08$, $\mathrm{ps16}$)",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    t0_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "gpu_f64" if dev.type == "cuda" else "cpu_f64"

    max_order = 5
    n_layers = 8
    kx0 = 0.12
    ky0 = 0.08
    spec = Metasurface3DSpec(max_order=max_order)
    latent = make_latent(spec, dev)

    thetas = [round(90.0 - float(i), 2) for i in range(16)]  # 90, 89, ..., 75
    wls = [round(1.48 + 0.005 * i, 4) for i in range(29)]  # 1.48 .. 1.62 um (includes 1.55 exactly)
    idx_155 = wls.index(1.55)

    print(
        f"[Phase B] Sweeping {len(thetas)} angles x {len(wls)} wavelengths "
        f"on {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'} "
        f"(backend={backend}, propagator=ps16, M={max_order}, L={n_layers})"
    )

    map_abs_t_sp: List[List[float]] = []
    map_abs_t_ps: List[List[float]] = []
    map_abs_t_ss: List[List[float]] = []
    map_abs_t_pp: List[List[float]] = []
    map_energy_err: List[List[float]] = []

    at_155: List[dict] = []
    at_peak: List[dict] = []
    max_energy_err_global = 0.0

    for ti, theta_sw in enumerate(thetas):
        t_ang = time.perf_counter()
        row_t_sp: List[float] = []
        row_t_ps: List[float] = []
        row_t_ss: List[float] = []
        row_t_pp: List[float] = []
        row_err: List[float] = []
        row_full: List[dict] = []

        for wi, wl in enumerate(wls):
            eps_l, nxl, nyl = build_slanted_stack(latent, theta_sw, wl, spec, nl=n_layers)
            res = solve_3d_multilayer(
                eps_l,
                wl,
                kx0_norm=kx0,
                ky0_norm=ky0,
                spec=spec,
                formulation="normal",
                backend=backend,
                nx_layers=nxl,
                ny_layers=nyl,
                propagator="ps16",
            )
            m = extract_jones_metrics(res)
            row_t_sp.append(m["abs_t_sp"])
            row_t_ps.append(m["abs_t_ps"])
            row_t_ss.append(m["abs_t_ss"])
            row_t_pp.append(m["abs_t_pp"])
            row_err.append(m["energy_err"])
            row_full.append(m)
            max_energy_err_global = max(max_energy_err_global, m["energy_err"])

        map_abs_t_sp.append(row_t_sp)
        map_abs_t_ps.append(row_t_ps)
        map_abs_t_ss.append(row_t_ss)
        map_abs_t_pp.append(row_t_pp)
        map_energy_err.append(row_err)

        # Detailed diagnostics at lambda = 1.55 um
        eps_155, nxl_155, nyl_155 = build_slanted_stack(latent, theta_sw, 1.55, spec, nl=n_layers)
        fesh_155 = feshbach_coupling_ratio(eps_155, nxl_155, nyl_155, 1.55, kx0, ky0, spec)
        mp_s_155 = extract_multipoles(eps_155, nxl_155, nyl_155, 1.55, kx0, ky0, spec, pol="s")
        rec_155 = {
            "theta_sw_deg": theta_sw,
            "wavelength_um": 1.55,
            **row_full[idx_155],
            "feshbach_Hodd_over_Heven": fesh_155,
            "multipoles_s": mp_s_155,
        }
        at_155.append(rec_155)

        # Detailed diagnostics at peak resonance wavelength for this theta_sw
        idx_pk = int(np.argmax(row_t_sp))
        wl_pk = wls[idx_pk]
        eps_pk, nxl_pk, nyl_pk = build_slanted_stack(latent, theta_sw, wl_pk, spec, nl=n_layers)
        fesh_pk = feshbach_coupling_ratio(eps_pk, nxl_pk, nyl_pk, wl_pk, kx0, ky0, spec)
        mp_s_pk = extract_multipoles(eps_pk, nxl_pk, nyl_pk, wl_pk, kx0, ky0, spec, pol="s")
        rec_pk = {
            "theta_sw_deg": theta_sw,
            "wavelength_um": wl_pk,
            **row_full[idx_pk],
            "feshbach_Hodd_over_Heven": fesh_pk,
            "multipoles_s": mp_s_pk,
        }
        at_peak.append(rec_pk)

        dt_ang = time.perf_counter() - t_ang
        print(
            f"  [{ti+1:2d}/{len(thetas)}] theta_sw={theta_sw:4.1f} deg | "
            f"1.55um: |t_sp|={row_t_sp[idx_155]:.4e}, H_odd/H_even={fesh_155:.4f} | "
            f"peak: wl={wl_pk:.3f}um, |t_sp|={row_t_sp[idx_pk]:.4e} | "
            f"max_err={max(row_err):.2e} ({dt_ang:.1f}s)"
        )

    # Oxide-clad sigma_z asymmetry |r_up - r_down| for 90, 82, 75 deg
    print("\n[Phase B] Computing oxide-clad sigma_z asymmetry |r_up - r_down| (eps_sup = eps_sub = eps_SiO2)")
    oxide_clad: Dict[str, dict] = {}
    for theta_ox in [90.0, 82.0, 75.0]:
        diff_ss_list: List[float] = []
        diff_sp_list: List[float] = []
        diff_pp_list: List[float] = []
        ox_err_max = 0.0
        for wl in wls:
            eps_l, nxl, nyl = build_slanted_stack(latent, theta_ox, wl, spec, nl=n_layers)
            eps_sio2 = eps_sio2_sellmeier(torch.tensor([wl], device=dev, dtype=torch.float64))
            res_up = solve_3d_multilayer(
                eps_l, wl, kx0_norm=kx0, ky0_norm=ky0, spec=spec,
                formulation="normal", backend=backend,
                nx_layers=nxl, ny_layers=nyl,
                eps_sup=eps_sio2, eps_sub=eps_sio2,
                propagator="ps16",
            )
            eps_dn = torch.flip(eps_l, dims=[0])
            nxl_dn = torch.flip(nxl, dims=[0])
            nyl_dn = torch.flip(nyl, dims=[0])
            res_dn = solve_3d_multilayer(
                eps_dn, wl, kx0_norm=kx0, ky0_norm=ky0, spec=spec,
                formulation="normal", backend=backend,
                nx_layers=nxl_dn, ny_layers=nyl_dn,
                eps_sup=eps_sio2, eps_sub=eps_sio2,
                propagator="ps16",
            )
            dJr = (res_up.J_r[0] - res_dn.J_r[0]).abs()
            diff_ss_list.append(float(dJr[0, 0].item()))
            diff_sp_list.append(float(dJr[0, 1].item()))
            diff_pp_list.append(float(dJr[1, 1].item()))
            ox_err_max = max(ox_err_max, float(res_up.energy_err[0].item()), float(res_dn.energy_err[0].item()))
            max_energy_err_global = max(max_energy_err_global, ox_err_max)

        oxide_clad[f"{theta_ox:.1f}"] = {
            "theta_sw_deg": theta_ox,
            "wavelengths_um": wls,
            "abs_r_up_minus_r_down_ss": diff_ss_list,
            "abs_r_up_minus_r_down_sp": diff_sp_list,
            "abs_r_up_minus_r_down_pp": diff_pp_list,
            "max_diff_ss": float(max(diff_ss_list)),
            "max_diff_sp": float(max(diff_sp_list)),
            "max_energy_err": ox_err_max,
        }
        print(
            f"  theta_sw={theta_ox:4.1f} deg | max|r_up-r_dn|_ss={max(diff_ss_list):.4e} | "
            f"max|r_up-r_dn|_sp={max(diff_sp_list):.4e} | max_err={ox_err_max:.2e}"
        )

    # Summarize peak finding
    idx_155_best = int(np.argmax([r["abs_t_sp"] for r in at_155]))
    best_155 = at_155[idx_155_best]
    idx_global_best = int(np.argmax([r["abs_t_sp"] for r in at_peak]))
    best_global = at_peak[idx_global_best]

    payload = {
        "metadata": {
            "backend": backend,
            "propagator": "ps16",
            "formulation": "normal",
            "max_order": max_order,
            "n_layers": n_layers,
            "kx0_norm": kx0,
            "ky0_norm": ky0,
            "period_x_um": spec.period_x,
            "period_y_um": spec.period_y,
            "thickness_um": spec.thickness,
            "grid_nx": spec.grid_nx,
            "grid_ny": spec.grid_ny,
            "max_energy_err_global": max_energy_err_global,
            "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        },
        "summary": {
            "peak_at_1550nm_theta_sw_deg": best_155["theta_sw_deg"],
            "peak_at_1550nm_abs_t_sp": best_155["abs_t_sp"],
            "peak_at_1550nm_feshbach_ratio": best_155["feshbach_Hodd_over_Heven"],
            "at_90deg_1550nm_abs_t_sp": at_155[0]["abs_t_sp"],
            "at_90deg_1550nm_feshbach_ratio": at_155[0]["feshbach_Hodd_over_Heven"],
            "at_75deg_1550nm_abs_t_sp": at_155[-1]["abs_t_sp"],
            "at_75deg_1550nm_feshbach_ratio": at_155[-1]["feshbach_Hodd_over_Heven"],
            "global_peak_theta_sw_deg": best_global["theta_sw_deg"],
            "global_peak_wavelength_um": best_global["wavelength_um"],
            "global_peak_abs_t_sp": best_global["abs_t_sp"],
            "global_peak_feshbach_ratio": best_global["feshbach_Hodd_over_Heven"],
        },
        "theta_sw_deg": thetas,
        "wavelengths_um": wls,
        "map_abs_t_sp": map_abs_t_sp,
        "map_abs_t_ps": map_abs_t_ps,
        "map_abs_t_ss": map_abs_t_ss,
        "map_abs_t_pp": map_abs_t_pp,
        "map_energy_err": map_energy_err,
        "at_1550nm": at_155,
        "at_peak": at_peak,
        "oxide_clad_asymmetry": oxide_clad,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2))
    make_figure(payload, OUT_FIG)
    print(f"\nSaved JSON:   {OUT_JSON}")
    print(f"Saved figure: {OUT_FIG}")
    print(f"Global max energy_err = {max_energy_err_global:.2e} | Total elapsed = {payload['metadata']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
