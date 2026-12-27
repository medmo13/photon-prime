"""Generate publication-grade PNG and manuscript vector PDF figures for the 3D C4v Laplacian benchmark."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from photon_prime.config import RESULTS_DIR, ROOT_DIR

OUT_DIR = RESULTS_DIR / "phase_b_3d_laplacian"
ART_DIR = Path("/home/mohammed/.gemini/antigravity/brain/ac787841-d836-4058-9970-36ece9014337")
MS_FIG_DIR = ROOT_DIR / "manuscript" / "figures"


def plot_design_and_kspace() -> Path:
    design = json.loads((OUT_DIR / "design_3d_c4v_laplacian.json").read_text(encoding="utf-8"))
    drc = json.loads((OUT_DIR / "gds_drc_report.json").read_text(encoding="utf-8"))
    npz = np.load(OUT_DIR / "design_3d_c4v_laplacian.npz")
    meep_r40 = json.loads((OUT_DIR / "meep_3d_c4v_res40_spectrum.json").read_text(encoding="utf-8"))
    meep_r50 = json.loads((OUT_DIR / "meep_3d_c4v_res50_spectrum.json").read_text(encoding="utf-8"))

    P = float(design["metadata"]["period_um"])
    H_nm = float(design["metadata"]["thickness_um"]) * 1e3
    K_MAX = float(design["metadata"]["k_max_na"])
    k_radii = np.array(design["robust"]["eval"]["k_radii"])
    k_axis = npz["rob_k_axis"]
    rho = npz["rob_rho_tilde"]
    eps85 = npz["rob_eps_layers_85"]

    wls_rcwa = np.array(meep_r50["rcwa_wls_um"])
    T_rcwa_spec = np.array(meep_r50["rcwa_T_s"])

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.4,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.8), constrained_layout=True)

    # (a) C4v unit-cell layout (top view, rho_tilde)
    ax = axes[0, 0]
    ext = [-0.5 * P, 0.5 * P, -0.5 * P, 0.5 * P]
    im = ax.imshow(rho.T, origin="lower", extent=ext, cmap="PuBu", vmin=0.0, vmax=1.0)
    x_grid = (np.arange(rho.shape[0]) + 0.5) * (P / rho.shape[0]) - 0.5 * P
    ax.contour(x_grid, x_grid, rho.T, levels=[0.5], colors=["#0b2545"], linewidths=1.5)
    hole_r = 0.5 * drc["min_hole_opening_nm"] * 1e-3
    ax.annotate("", xy=(hole_r, 0.0), xytext=(-hole_r, 0.0),
                arrowprops=dict(arrowstyle="<->", color="#d62828", lw=1.4))
    ax.text(0.0, 0.045, f"Hole\n{drc['min_hole_opening_nm']:.0f} nm", color="#7a0d0d",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.84))
    ax.annotate("", xy=(0.5 * P, -0.36), xytext=(hole_r, -0.36),
                arrowprops=dict(arrowstyle="<->", color="white", lw=1.4))
    ax.text(0.35, -0.33, f"{0.5 * drc['min_si_bridge_xy_nm']:.0f} nm", color="white",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_title("(a) Robust C4v unit cell (mid-height)")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Si fill ρ̃")

    # (b) x-z slanted cross-section at y=0, theta_sw = 85 deg (anchor="mid")
    ax = axes[0, 1]
    mid_idx = eps85.shape[1] // 2
    xz = eps85[:, :, mid_idx][::-1, :]
    air_pad = np.ones((3, xz.shape[1]))
    sub_pad = np.full((3, xz.shape[1]), 2.0852)
    xz_full = np.vstack([sub_pad, xz, air_pad])
    im_xz = ax.imshow(
        xz_full, origin="lower", aspect="auto",
        extent=[-0.5 * P, 0.5 * P, -82.5, H_nm + 82.5],
        cmap="YlGnBu", vmin=1.0, vmax=12.1,
    )
    ax.axhline(0.0, color="k", lw=0.9)
    ax.axhline(H_nm, color="k", lw=0.9)
    ax.axhline(0.5 * H_nm, color="#d62828", ls="--", lw=1.1, label="Anchor z = 110 nm")
    ax.text(-0.44, H_nm + 34, "Air (n = 1.00)", fontsize=8.0, color="#1b263b", fontweight="bold")
    ax.text(-0.44, -50, "SiO₂ (n = 1.44)", fontsize=8.0, color="#1b263b", fontweight="bold")
    ax.text(0.35, 162, "Si\nθ = 85°", fontsize=7.8, color="white",
            ha="center", va="center", fontweight="bold")
    ax.set_title("(b) Cross-section along y = 0 (θsw = 85°)")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("z (nm)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88)
    cb2 = fig.colorbar(im_xz, ax=ax, fraction=0.046, pad=0.03)
    cb2.set_label("εᵣ")

    # (c) 2D transfer magnitude |T_xx(kx, ky)| at 85 deg (Robust)
    ax = axes[0, 2]
    T_full_85 = npz["rob_T_full_85"]
    KX, KY = np.meshgrid(k_axis, k_axis, indexing="xy")
    mag = np.abs(T_full_85[..., 0, 0])
    mag_masked = np.ma.masked_where(np.hypot(KX, KY) > K_MAX, mag)
    pm = ax.pcolormesh(KX, KY, mag_masked, shading="auto", cmap="inferno", vmin=0.0, vmax=max(0.60, float(mag_masked.max())))
    th_c = np.linspace(0.0, 2.0 * np.pi, 360)
    ax.plot(K_MAX * np.cos(th_c), K_MAX * np.sin(th_c), color="#1b263b", lw=1.2)
    ax.set_aspect("equal")
    ax.set_xlim(-K_MAX * 1.06, K_MAX * 1.06)
    ax.set_ylim(-K_MAX * 1.06, K_MAX * 1.06)
    ax.set_title("(c) |Tₓₓ(kₓ, kᵧ)|, Robust @ 85°")
    ax.set_xlabel("kₓ / k₀")
    ax.set_ylabel("kᵧ / k₀")
    cb3 = fig.colorbar(pm, ax=ax, fraction=0.046, pad=0.03)
    cb3.set_label("|Tₓₓ|")

    # (d) Radial transfer amplitude vs k_r (phi=0) comparing Nominal vs Robust
    ax = axes[1, 0]
    w_r = (k_radii / K_MAX) ** 2
    cols = {"90": "#1d3557", "85": "#e76f51", "82": "#2a9d8f"}
    for th in ("90", "85", "82"):
        t_rob = 0.5 * (np.abs(npz[f"rob_T_oct_{th}"][:, 0, 0, 0]) + np.abs(npz[f"rob_T_oct_{th}"][:, 0, 1, 1]))
        t_nom = 0.5 * (np.abs(npz[f"nom_T_oct_{th}"][:, 0, 0, 0]) + np.abs(npz[f"nom_T_oct_{th}"][:, 0, 1, 1]))
        ax.plot(k_radii, t_rob, "-o", color=cols[th], ms=4.2, lw=1.8, label=f"Robust {th}°")
        ax.plot(k_radii, t_nom, "--s", color=cols[th], ms=3.5, lw=1.2, alpha=0.65, label=f"Nominal {th}°")
    c_ref = float(design["robust"]["eval"]["by_theta"]["85"]["alpha_edge_amp"])
    ax.plot(k_radii, c_ref * w_r, "k:", lw=1.6, label=f"Ideal {c_ref:.2f} (kᵣ/NA)²")
    ax.set_title("(d) Radial response along φ = 0°")
    ax.set_xlabel("kᵣ / k₀")
    ax.set_ylabel("Mean |Tₓₓ|, |Tᵧᵧ|")
    ax.set_xlim(0.0, K_MAX)
    ax.set_ylim(0.0, 0.66)
    ax.grid(alpha=0.28)
    ax.legend(ncol=2, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    # (e) Sidewall robustness summary: Tensor Laplacian R^2 and DC leakage T_dc
    ax = axes[1, 1]
    ths = ["90", "85", "82"]
    x_pos = np.arange(len(ths))
    w_bar = 0.34
    r2_nom = [design["nominal"]["eval"]["by_theta"][t]["r2_tensor_laplacian"] for t in ths]
    r2_rob = [design["robust"]["eval"]["by_theta"][t]["r2_tensor_laplacian"] for t in ths]
    tdc_nom = [design["nominal"]["eval"]["by_theta"][t]["dc_transmittance"] for t in ths]
    tdc_rob = [design["robust"]["eval"]["by_theta"][t]["dc_transmittance"] for t in ths]
    b1 = ax.bar(x_pos - 0.5 * w_bar, r2_nom, w_bar, color="#8d99ae", edgecolor="#2b2d42", lw=0.7, label="Nominal (90° only)")
    b2 = ax.bar(x_pos + 0.5 * w_bar, r2_rob, w_bar, color="#2a9d8f", edgecolor="#1b4332", lw=0.7, label="Robust (82°–90°)")
    ax.axhline(0.0, color="k", lw=0.8)
    for bar, val, tdc in zip(b1, r2_nom, tdc_nom, strict=True):
        lbl = f"{val:+.2f}\n({tdc*100:.2f}%)" if tdc >= 1e-3 else f"{val:+.2f}\n({tdc:.1e})"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.025, lbl,
                ha="center", va="bottom", fontsize=6.9, color="#2b2d42")
    for bar, val, tdc in zip(b2, r2_rob, tdc_rob, strict=True):
        lbl = f"{val:+.2f}\n({tdc*100:.2f}%)" if tdc >= 1e-3 else f"{val:+.2f}\n({tdc:.1e})"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.025, lbl,
                ha="center", va="bottom", fontsize=6.9, color="#145a51", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["90°", "85°", "82°"])
    ax.set_ylim(0.0, 0.99)
    ax.set_title("(e) Tensor Laplacian R² (and Tdc)")
    ax.set_xlabel("Sidewall angle θsw")
    ax.set_ylabel("Tensor R² (vs. c·kᵣ² I₂)")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # (f) Independent 3D Meep FDTD notch convergence vs RCWA 3D
    ax = axes[1, 2]
    ax.plot(wls_rcwa, T_rcwa_spec, "-", color="#1d3557", lw=2.0,
            label=f"RCWA 3D (λmin={meep_r50['rcwa_min_T_wl_um']:.3f} µm)")
    ax.plot(np.array(meep_r50["wls_um"]), np.array(meep_r50["T"]), "-o", color="#2a9d8f", ms=3.5, lw=1.7,
            label=f"Meep res=50 ({meep_r50['min_T_wl_um']:.3f} µm, exact)")
    ax.plot(np.array(meep_r40["wls_um"]), np.array(meep_r40["T"]), "--", color="#e76f51", lw=1.3, alpha=0.85,
            label=f"Meep res=40 ({meep_r40['min_T_wl_um']:.3f} µm)")
    ax.axvline(meep_r50["rcwa_min_T_wl_um"], color="#1d3557", ls="--", lw=0.9, alpha=0.55)
    ax.set_title("(f) 3D Meep vs. RCWA notch (kᵣ = 0, 85°)")
    ax.set_xlabel("Wavelength (µm)")
    ax.set_ylabel("Normal transmittance T")
    ax.set_xlim(1.48, 1.62)
    ax.set_ylim(-0.02, 1.09)
    ax.grid(alpha=0.28)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=True, framealpha=0.92, fontsize=6.9)

    out_png = OUT_DIR / "fig_3d_laplacian_design_and_kspace.png"
    out_pdf = MS_FIG_DIR / "fig6_3d_c4v_laplacian.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, ART_DIR / out_png.name)
    return out_png


def plot_cell_edges() -> Path:
    design = json.loads((OUT_DIR / "design_3d_c4v_laplacian.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUT_DIR / "cell_benchmark_metrics.json").read_text(encoding="utf-8"))
    imgs = np.load(OUT_DIR / "cell_benchmark_images.npz")

    sl = slice(8, -8)
    cell = imgs["cell_img"][sl, sl]
    gt_a = imgs["gt_amp"][sl, sl]
    nom_a85 = imgs["nominal_90_amp_85"][sl, sl]
    rob_a85 = imgs["robust_82_90_amp_85"][sl, sl]
    gt_p = imgs["gt_phase"][sl, sl]
    nom_p85 = imgs["nominal_90_phase_85"][sl, sl]
    rob_p85 = imgs["robust_82_90_phase_85"][sl, sl]

    def _norm(arr: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(arr, 1), np.percentile(arr, 99.5)
        return np.clip((arr - lo) / max(float(hi - lo), 1e-18), 0.0, 1.0)

    r_na85 = metrics["amplitude"]["nominal_90"]["85"]["pearson_r"]
    r_ra85 = metrics["amplitude"]["robust_82_90"]["85"]["pearson_r"]
    r_np85 = metrics["phase"]["nominal_90"]["85"]["pearson_r"]
    r_rp85 = metrics["phase"]["robust_82_90"]["85"]["pearson_r"]
    tdc_r85 = float(design["robust"]["eval"]["by_theta"]["85"]["dc_transmittance"])

    fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.6), constrained_layout=True)

    r1_items = [
        (cell, "gray", "(a) Cell micrograph (input)"),
        (_norm(gt_a), "magma", "(b) Ideal Laplacian (amp)"),
        (_norm(nom_a85), "magma", f"(c) Nominal @ 85° (r={r_na85:.3f})"),
        (_norm(rob_a85), "magma", f"(d) Robust @ 85° (r={r_ra85:.3f})"),
    ]
    for j, (arr, cmap, title) in enumerate(r1_items):
        ax = axes[0, j]
        ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=9.2)
        ax.axis("off")

    # (e) Phase Pearson r across sidewall angles
    ax = axes[0, 4]
    ths = ["90", "85", "82"]
    x_pos = np.arange(len(ths))
    w_bar = 0.34
    rp_nom = [metrics["phase"]["nominal_90"][t]["pearson_r"] for t in ths]
    rp_rob = [metrics["phase"]["robust_82_90"][t]["pearson_r"] for t in ths]
    b1 = ax.bar(x_pos - 0.5 * w_bar, rp_nom, w_bar, color="#8d99ae", edgecolor="#2b2d42", lw=0.7, label="Nominal (90°)")
    b2 = ax.bar(x_pos + 0.5 * w_bar, rp_rob, w_bar, color="#2a9d8f", edgecolor="#1b4332", lw=0.7, label="Robust (82°–90°)")
    ax.axhline(0.0, color="k", lw=0.8)
    for bar, val in zip(b1, rp_nom, strict=True):
        va = "bottom" if val >= 0 else "top"
        dy = 0.03 if val >= 0 else -0.03
        ax.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.2f}", ha="center", va=va, fontsize=7.5)
    for bar, val in zip(b2, rp_rob, strict=True):
        va = "bottom" if val >= 0 else "top"
        dy = 0.03 if val >= 0 else -0.03
        ax.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.2f}", ha="center", va=va, fontsize=7.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["90°", "85°", "82°"])
    ax.set_ylim(-0.88, 1.12)
    ax.set_title("(e) Phase-mode Pearson r", fontsize=9.2)
    ax.set_ylabel("r vs. ideal |∇²E|²")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)

    r2_items = [
        (cell * np.pi, "twilight", "(f) Phase map (0–π rad)", 0.0, np.pi),
        (_norm(gt_p), "magma", "(g) Ideal Laplacian (phase)", 0.0, 1.0),
        (_norm(nom_p85), "magma", f"(h) Nominal @ 85° (r={r_np85:.3f})", 0.0, 1.0),
        (_norm(rob_p85), "magma", f"(i) Robust @ 85° (r={r_rp85:.3f})", 0.0, 1.0),
    ]
    for j, (arr, cmap, title, vmin, vmax) in enumerate(r2_items):
        ax = axes[1, j]
        ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9.2)
        ax.axis("off")

    # (j) Signal vs. DC leakage at 85 deg (using actual Robust T_dc)
    ax = axes[1, 4]
    E_amp = np.sqrt(0.05 + 0.95 * imgs["cell_img"])
    E_ph = np.exp(1j * np.pi * imgs["cell_img"])
    cats = ["Ideal |∇²E|²\nmean power", f"Tdc = {tdc_r85:.1e}\nDC leakage"]
    amp_vals = [float(np.mean(imgs["gt_amp"])), float(tdc_r85 * np.abs(E_amp.mean()) ** 2)]
    ph_vals = [float(np.mean(imgs["gt_phase"])), float(tdc_r85 * np.abs(E_ph.mean()) ** 2)]
    xp = np.arange(len(cats))
    ax.bar(xp - 0.18, amp_vals, 0.34, color="#457b9d", edgecolor="#1d3557", lw=0.7, label="Amplitude")
    ax.bar(xp + 0.18, ph_vals, 0.34, color="#e76f51", edgecolor="#8a2e16", lw=0.7, label="Phase")
    ax.set_yscale("log")
    ax.set_ylim(3e-7, 2e-4)
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_title("(j) Signal vs. DC leakage (@ 85°)", fontsize=9.2)
    ax.set_ylabel("Mean intensity (log scale)")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    out_png = OUT_DIR / "fig_3d_biomedical_cell_edges.png"
    out_pdf = MS_FIG_DIR / "figS3_3d_cell_edges.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, ART_DIR / out_png.name)
    return out_png


def main() -> None:
    p1 = plot_design_and_kspace()
    p2 = plot_cell_edges()
    print(f"Saved PNGs & PDFs:\n  {p1}\n  {p2}\n  {MS_FIG_DIR / 'fig6_3d_c4v_laplacian.pdf'}\n  {MS_FIG_DIR / 'figS3_3d_cell_edges.pdf'}")


if __name__ == "__main__":
    main()
