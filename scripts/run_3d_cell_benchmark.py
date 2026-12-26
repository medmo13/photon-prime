"""Benchmark Nominal vs Slanted-Robust 3D C4v optical edge detectors on a real cell micrograph.

Uses the exact reconstructed 2D vector Jones transfer matrix T_lab(kx, ky) from
results/phase_b_3d_laplacian/design_3d_c4v_laplacian.npz across theta_sw in {90, 85, 82} deg
on both amplitude and quantitative-phase (QPI-emulated) encodings of the open-access
scikit-image cell.png micrograph (SHA-256 recorded verbatim).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator

from photon_prime.config import RESULTS_DIR


OUT_DIR = RESULTS_DIR / "phase_b_3d_laplacian"
CELL_PATH = OUT_DIR / "cell.png"
CELL_URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/cell.png"
K_MAX = 0.12


def _load_cell_image(size: int = 256) -> tuple[np.ndarray, str]:
    raw_bytes = CELL_PATH.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    img = Image.open(CELL_PATH).convert("L")
    # Center-crop to square so isotropic k-space NA matches aspect ratio exactly
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float64)
    arr = (arr - arr.min()) / max(float(arr.max() - arr.min()), 1e-12)
    return arr, sha


def _sample_t_lab_on_fft_grid(k_axis: np.ndarray, T_full: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Map full 2D T_lab(kx, ky) tensor onto image FFT grid (circular NA disk <= K_MAX)."""
    # Map image Nyquist frequency to K_MAX * 1.15 so biological structures sit across the full NA disk
    f1d = np.fft.fftfreq(n, d=1.0 / (2.0 * K_MAX))
    KX, KY = np.meshgrid(f1d, f1d, indexing="xy")
    KR = np.hypot(KX, KY)
    mask = KR <= K_MAX

    T_fft = np.zeros((n, n, 2, 2), dtype=np.complex128)
    pts = np.stack([KY[mask], KX[mask]], axis=-1)
    for a in range(2):
        for b in range(2):
            ir = RegularGridInterpolator((k_axis, k_axis), T_full[..., a, b].real, bounds_error=False, fill_value=0.0)
            ii = RegularGridInterpolator((k_axis, k_axis), T_full[..., a, b].imag, bounds_error=False, fill_value=0.0)
            T_fft[mask, a, b] = ir(pts) + 1j * ii(pts)
    return T_fft, KR


def _apply_vector_transfer(E_in: np.ndarray, T_fft: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply full 2x2 Jones matrix T_lab to unpolarized + x-polarized illumination.

    Returns:
      I_unpol: 0.5 * (|T_xx F|^2 + |T_yx F|^2 + |T_xy F|^2 + |T_yy F|^2) in image space.
      I_co_x:  |E_x_out|^2 under pure x-polarized illumination.
      I_cr_x:  |E_y_out|^2 (cross-polarization leakage) under pure x-polarized illumination.
    """
    F = np.fft.fft2(E_in)
    Ex_from_x = np.fft.ifft2(T_fft[..., 0, 0] * F)
    Ey_from_x = np.fft.ifft2(T_fft[..., 1, 0] * F)
    Ex_from_y = np.fft.ifft2(T_fft[..., 0, 1] * F)
    Ey_from_y = np.fft.ifft2(T_fft[..., 1, 1] * F)

    I_co_x = np.abs(Ex_from_x) ** 2
    I_cr_x = np.abs(Ey_from_x) ** 2
    I_unpol = 0.5 * (I_co_x + I_cr_x + np.abs(Ex_from_y) ** 2 + np.abs(Ey_from_y) ** 2)
    return I_unpol, I_co_x, I_cr_x


def _edge_metrics(I_out: np.ndarray, I_gt: np.ndarray, I_co_x: np.ndarray, I_cr_x: np.ndarray) -> dict:
    # Crop 8-pixel periodic border before scoring
    sl = slice(8, -8)
    o = I_out[sl, sl].ravel()
    g = I_gt[sl, sl].ravel()
    o_n = o / max(float(np.percentile(o, 99)), 1e-18)
    g_n = g / max(float(np.percentile(g, 99)), 1e-18)
    r_pearson = float(np.corrcoef(o_n, g_n)[0, 1])

    # Edge F1 using top-15% ground-truth edge pixels vs top-15% predicted pixels
    gt_bin = g_n >= np.percentile(g_n, 85)
    pr_bin = o_n >= np.percentile(o_n, 85)
    tp = int(np.sum(gt_bin & pr_bin))
    fp = int(np.sum(~gt_bin & pr_bin))
    fn = int(np.sum(gt_bin & ~pr_bin))
    f1 = float(2.0 * tp / max(2 * tp + fp + fn, 1))

    # Off-edge background halo ratio: mean output in quietest 30% of GT divided by 95th pct edge
    bg_mask = g_n <= np.percentile(g_n, 30)
    halo = float(np.mean(o[bg_mask]) / max(float(np.percentile(o, 95)), 1e-18))

    # Cross-polarization energy fraction under x-polarized input
    cross_frac = float(np.sum(I_cr_x[sl, sl]) / max(float(np.sum(I_co_x[sl, sl] + I_cr_x[sl, sl])), 1e-18))
    # Signal-to-background ratio (dB)
    edge_mean = float(np.mean(o[gt_bin]))
    bg_mean = float(np.mean(o[bg_mask]))
    sbr_db = float(10.0 * np.log10(max(edge_mean, 1e-18) / max(bg_mean, 1e-18)))

    return {
        "pearson_r": r_pearson,
        "edge_f1": f1,
        "halo_ratio": halo,
        "sbr_db": sbr_db,
        "cross_pol_energy_frac": cross_frac,
    }


def main() -> None:
    cell_img, sha = _load_cell_image(size=256)
    npz = np.load(OUT_DIR / "design_3d_c4v_laplacian.npz")
    k_axis = npz["rob_k_axis"]
    n = cell_img.shape[0]

    E_amp = np.sqrt(0.05 + 0.95 * cell_img)
    E_phase = np.exp(1j * np.pi * cell_img)

    # Ideal aperture-limited 2D isotropic Laplacian ground truth
    f1d = np.fft.fftfreq(n, d=1.0 / (2.0 * K_MAX))
    KX, KY = np.meshgrid(f1d, f1d, indexing="xy")
    KR = np.hypot(KX, KY)
    H_lap = ((KR / K_MAX) ** 2) * (KR <= K_MAX)

    I_gt_amp = np.abs(np.fft.ifft2(H_lap * np.fft.fft2(E_amp))) ** 2
    I_gt_ph = np.abs(np.fft.ifft2(H_lap * np.fft.fft2(E_phase))) ** 2

    results: dict = {
        "source_image": {"name": "skimage/data/cell.png", "url": CELL_URL, "sha256": sha, "crop_size": n},
        "k_max_na": K_MAX,
        "amplitude": {},
        "phase": {},
    }
    saved_imgs: dict = {"cell_img": cell_img, "gt_amp": I_gt_amp, "gt_phase": I_gt_ph}

    for design_prefix, dlabel in [("nom", "nominal_90"), ("rob", "robust_82_90")]:
        results["amplitude"][dlabel] = {}
        results["phase"][dlabel] = {}
        for th_key in ("90", "85", "82"):
            T_full = npz[f"{design_prefix}_T_full_{th_key}"]
            T_fft, _ = _sample_t_lab_on_fft_grid(k_axis, T_full, n)

            Ia, Ia_co, Ia_cr = _apply_vector_transfer(E_amp, T_fft)
            Ip, Ip_co, Ip_cr = _apply_vector_transfer(E_phase, T_fft)

            ma = _edge_metrics(Ia, I_gt_amp, Ia_co, Ia_cr)
            mp_ = _edge_metrics(Ip, I_gt_ph, Ip_co, Ip_cr)
            results["amplitude"][dlabel][th_key] = ma
            results["phase"][dlabel][th_key] = mp_
            saved_imgs[f"{dlabel}_amp_{th_key}"] = Ia
            saved_imgs[f"{dlabel}_phase_{th_key}"] = Ip
            print(
                f"  [{dlabel:12s} @ {th_key}°] AMP: r={ma['pearson_r']:.3f} F1={ma['edge_f1']:.3f} "
                f"halo={ma['halo_ratio']:.3f} SBR={ma['sbr_db']:.1f}dB xpol={ma['cross_pol_energy_frac']:.2e} | "
                f"PHASE: r={mp_['pearson_r']:.3f} F1={mp_['edge_f1']:.3f} halo={mp_['halo_ratio']:.3f}",
                flush=True,
            )

    (OUT_DIR / "cell_benchmark_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "cell_benchmark_images.npz", **saved_imgs)
    print(f"Saved -> {OUT_DIR / 'cell_benchmark_metrics.json'}")


if __name__ == "__main__":
    main()
