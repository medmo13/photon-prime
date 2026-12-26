"""True 3D bi-periodic C4v isotropic optical Laplacian inverse design (220 nm SOI, 1550 nm).

Compares two C4v slanted-sidewall SSP designs initialized from the exact same seed:
  1. Nominal (90 deg only): optimized solely for vertical sidewalls.
  2. Slanted-Robust (82-90 deg minimax): smooth log-sum-exp minimax across 3 fabrication
     corners (theta_sw, cd_bias) in {(90,0), (86,0), (82,0)}.

Uses photon_prime.vector3d with:
  - degree-16 Paterson-Stockmeyer propagator ("ps16"),
  - Revolve-style gradient checkpointing (torch.utils.checkpoint) across corners,
  - dispersive Sellmeier c-Si (with realistic kappa_eff=1e-4 loss) on SiO2,
  - final high-resolution evaluation at M=6 (N_G=113, 2N_G=226), L=8, 128x128 on
    zero-FP64 gpu_ozaki_int8 (plus lossless energy-conservation check).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from photon_prime.config import RESULTS_DIR
from photon_prime.vector3d.geometry_2d import ssp_2d_slanted_layers, symmetrize_c4v
from photon_prime.vector3d.materials import eps_si_sellmeier, eps_sio2_sellmeier
from photon_prime.vector3d.rcwa_3d import Metasurface3DSpec, solve_3d_multilayer


OUT_DIR = RESULTS_DIR / "phase_b_3d_laplacian"
WL_UM = 1.55
PERIOD_UM = 0.96
THICKNESS_UM = 0.22
FILTER_R_UM = 0.065
KAPPA_SI = 1e-4
K_MAX = 0.12


def _make_octant_kpts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """7 representative k-points in the irreducible C4v octant spanning [0, K_MAX]."""
    pts = [(0.0, 0.0)]
    for kr in (0.06, 0.12):
        for phi_deg in (0.0, 22.5, 45.0):
            ph = math.radians(phi_deg)
            pts.append((kr * math.cos(ph), kr * math.sin(ph)))
    kx = torch.tensor([p[0] for p in pts], dtype=torch.float64, device=device)
    ky = torch.tensor([p[1] for p in pts], dtype=torch.float64, device=device)
    w = (kx * kx + ky * ky) / (K_MAX * K_MAX)
    return kx, ky, w


def _laplacian_corner_loss(
    T_lab: torch.Tensor,
    w: torch.Tensor,
    dc_weight: float = 25.0,
    dc_log_weight: float = 0.04,
    dc_log_scale: float = 1e-4,
    sign_weight: float = 120.0,
    sign_margin: float = 0.004,
    amp_floor: float = 0.45,
    amp_weight: float = 8.0,
) -> torch.Tensor:
    """Isotropic 2D quadratic Laplacian objective on T_lab(kx, ky) (B, 2, 2).

    Includes a smooth log-floor on DC power (T_dc < 1e-4) and a half-plane
    phase-monotonicity penalty preventing the DC notch from crossing zero
    into the opposite phase (which inverts quantitative-phase edge contrast).
    """
    # Closed-form optimal complex scalar c* minimizing sum_j ||T_j - c* w_j I_2||_F^2
    tr = T_lab[:, 0, 0] + T_lab[:, 1, 1]
    denom = 2.0 * torch.sum(w * w)
    c_opt = torch.sum(w.to(T_lab.dtype) * tr) / denom.clamp(min=1e-12)

    eye2 = torch.eye(2, dtype=T_lab.dtype, device=T_lab.device).unsqueeze(0)
    T_ideal = c_opt * w[:, None, None].to(T_lab.dtype) * eye2
    err_sq = torch.sum((T_lab - T_ideal).abs() ** 2, dim=(-2, -1))
    norm_fac = (2.0 * torch.sum(w * w) * (c_opt.abs() ** 2).clamp(min=0.05))
    loss_fit = torch.sum(err_sq) / norm_fac

    # Deep DC suppression + smooth log-floor active below T_dc = 1e-3
    dc_term = 0.5 * torch.sum(T_lab[0].abs() ** 2)
    dc_log_term = torch.log1p(dc_term / dc_log_scale)

    # Pin DC complex amplitude in the same half-plane as edge response c_opt
    t_dc = 0.5 * (T_lab[0, 0, 0] + T_lab[0, 1, 1])
    c_hat = c_opt / (c_opt.abs() + 1e-12)
    proj_dc = (c_hat.conj() * t_dc).real
    sign_term = torch.relu(sign_margin - proj_dc) ** 2

    amp_term = torch.relu(amp_floor - c_opt.abs()) ** 2
    return (
        loss_fit
        + dc_weight * dc_term
        + dc_log_weight * dc_log_term
        + sign_weight * sign_term
        + amp_weight * amp_term
    )


def _corner_forward_loss(
    latent_u: torch.Tensor,
    theta_sw_deg: float,
    cd_bias_um: float,
    beta_pre: float,
    kx: torch.Tensor,
    ky: torch.Tensor,
    w: torch.Tensor,
    spec: Metasurface3DSpec,
    eps_si: torch.Tensor,
    eps_sub: torch.Tensor,
    n_layers: int,
    backend: str,
) -> torch.Tensor:
    _, eps_l, nxl, nyl = ssp_2d_slanted_layers(
        latent_u,
        theta_sw_deg=theta_sw_deg,
        cd_bias_um=cd_bias_um,
        n_layers=n_layers,
        filter_radius_um=FILTER_R_UM,
        anchor="mid",
        spec=spec,
        eps_si=eps_si,
        eps_hole=1.0,
        beta_pre=beta_pre,
        beta_proj=None,
        c4v=True,
    )
    res = solve_3d_multilayer(
        eps_l,
        WL_UM,
        kx,
        ky,
        spec=spec,
        formulation="normal",
        backend=backend,
        nx_layers=nxl,
        ny_layers=nyl,
        eps_sub=eps_sub,
        propagator="ps16",
    )
    return _laplacian_corner_loss(res.T_lab, w)


def _optimize_design(
    label: str,
    u_init: torch.Tensor,
    corners: list[tuple[float, float]],
    stages: list[tuple[int, int]] | None = None,
    lr_max: float = 0.055,
    lr_min: float = 0.006,
    lse_gamma: float = 6.0,
) -> tuple[torch.Tensor, dict]:
    if stages is None:
        stages = [(4, 25), (5, 20)]
    n_steps = sum(s for _, s in stages)
    device = u_init.device
    kx, ky, w = _make_octant_kpts(device)
    eps_si = eps_si_sellmeier(WL_UM, kappa_eff=KAPPA_SI).to(device)
    eps_sub = eps_sio2_sellmeier(WL_UM).to(device)

    u = u_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr_max)
    history: list[dict] = []
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    step = 0
    for max_order, stage_steps in stages:
        spec_opt = Metasurface3DSpec(
            period_x=PERIOD_UM, period_y=PERIOD_UM, thickness=THICKNESS_UM,
            max_order=max_order, grid_nx=64, grid_ny=64,
        )
        print(f"  [{label}] entering stage max_order={max_order} ({stage_steps} steps)", flush=True)
        for _ in range(stage_steps):
            frac = step / max(1, n_steps - 1)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr
            beta_pre = 2.0 + 3.5 * frac

            opt.zero_grad(set_to_none=True)
            c_losses = []
            for th_sw, cd_b in corners:
                def _fn(
                    u_arg: torch.Tensor,
                    _th: float = th_sw,
                    _cd: float = cd_b,
                    _bp: float = beta_pre,
                    _sp: Metasurface3DSpec = spec_opt,
                ) -> torch.Tensor:
                    return _corner_forward_loss(
                        u_arg, _th, _cd, _bp, kx, ky, w, _sp, eps_si, eps_sub, n_layers=6, backend="gpu_f64"
                    )
                c_losses.append(checkpoint(_fn, u, use_reentrant=False))

            c_stack = torch.stack(c_losses)
            if len(corners) == 1:
                loss = c_stack[0]
            else:
                loss = (1.0 / lse_gamma) * torch.logsumexp(lse_gamma * c_stack, dim=0)

            loss.backward()
            with torch.no_grad():
                if u.grad is not None:
                    u.grad.copy_(symmetrize_c4v(u.grad))
            torch.nn.utils.clip_grad_norm_([u], max_norm=2.0)
            opt.step()
            with torch.no_grad():
                u.clamp_(-5.0, 5.0)
                u.copy_(symmetrize_c4v(u))

            vals = [float(x.item()) for x in c_losses]
            if step == 0 or (step + 1) % 5 == 0 or step == n_steps - 1:
                print(
                    f"  [{label}] step {step+1:2d}/{n_steps} (M={max_order}) | beta={beta_pre:.2f} | "
                    f"loss={float(loss.item()):.4f} | max_c={max(vals):.4f} | t={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            history.append({
                "step": step,
                "max_order": max_order,
                "beta_pre": beta_pre,
                "loss": float(loss.item()),
                "corner_losses": vals,
            })
            step += 1

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    elapsed = time.perf_counter() - t0
    print(f"  [{label}] finished in {elapsed:.1f}s | peak VRAM = {peak_mb:.1f} MiB", flush=True)
    return u.detach().clone(), {"history": history, "elapsed_sec": elapsed, "peak_vram_mib": peak_mb}


def _reconstruct_full_2d_tensor(
    k_radii: np.ndarray,
    phi_deg: np.ndarray,
    T_oct: np.ndarray,
    n_grid: int = 129,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use exact C4v symmetry to reconstruct full 2D (kx, ky) T_lab tensor on [-K_MAX, K_MAX]^2."""
    axis = np.linspace(-K_MAX, K_MAX, n_grid)
    KX, KY = np.meshgrid(axis, axis, indexing="xy")
    KR = np.hypot(KX, KY)
    PHI = np.arctan2(KY, KX)  # (-pi, pi]

    # Map any angle phi into irreducible octant [0, pi/4] via D4 group element R_g
    from scipy.interpolate import RegularGridInterpolator
    phi_rad = np.radians(phi_deg)
    interp_re = [[RegularGridInterpolator((k_radii, phi_rad), T_oct[..., a, b].real, bounds_error=False, fill_value=0.0) for b in range(2)] for a in range(2)]
    interp_im = [[RegularGridInterpolator((k_radii, phi_rad), T_oct[..., a, b].imag, bounds_error=False, fill_value=0.0) for b in range(2)] for a in range(2)]

    T_full = np.zeros((n_grid, n_grid, 2, 2), dtype=np.complex128)
    for i in range(n_grid):
        for j in range(n_grid):
            kr = KR[i, j]
            if kr > K_MAX:
                continue
            # Find D4 symmetry operation mapping (KX, KY) -> octant (kx_0 >= ky_0 >= 0)
            x, y = KX[i, j], KY[i, j]
            # Track 2x2 orthogonal matrix G such that G @ [x, y]^T = [x0, y0]^T
            G = np.eye(2)
            if x < 0:
                G = np.array([[-1.0, 0.0], [0.0, 1.0]]) @ G
                x = -x
            if y < 0:
                G = np.array([[1.0, 0.0], [0.0, -1.0]]) @ G
                y = -y
            if y > x:
                G = np.array([[0.0, 1.0], [1.0, 0.0]]) @ G
                x, y = y, x
            ph0 = math.atan2(y, x) if kr > 1e-12 else 0.0
            ph0 = min(max(ph0, 0.0), 0.25 * math.pi)
            pt = np.array([[min(kr, k_radii[-1]), ph0]])
            T0 = np.zeros((2, 2), dtype=np.complex128)
            for a in range(2):
                for b in range(2):
                    T0[a, b] = interp_re[a][b](pt)[0] + 1j * interp_im[a][b](pt)[0]
            # Transform back: T(k) = G^T @ T0 @ G
            T_full[i, j] = G.T @ T0 @ G
    return axis, T_full, KR


def _evaluate_highres(
    label: str,
    latent_u: torch.Tensor,
    thetas_eval: list[float],
    backend: str = "gpu_ozaki_int8",
) -> dict:
    """Evaluate final design at M=6 (N_G=113, 2N_G=226), L=8, 128x128 across octant grid."""
    device = latent_u.device
    spec_hi = Metasurface3DSpec(
        period_x=PERIOD_UM, period_y=PERIOD_UM, thickness=THICKNESS_UM,
        max_order=6, grid_nx=128, grid_ny=128,
    )
    # Upsample latent field cleanly to 128x128
    u_hi = torch.nn.functional.interpolate(
        latent_u[None, None, :, :], size=(128, 128), mode="bicubic", align_corners=False
    )[0, 0]
    u_hi = symmetrize_c4v(u_hi)

    k_radii = np.linspace(0.0, K_MAX, 6)  # 0.000, 0.024, 0.048, 0.072, 0.096, 0.120
    phi_deg = np.array([0.0, 11.25, 22.5, 33.75, 45.0])
    kx_list, ky_list = [], []
    for kr in k_radii:
        for ph in phi_deg:
            pr = math.radians(ph)
            kx_list.append(kr * math.cos(pr))
            ky_list.append(kr * math.sin(pr))
    kx_t = torch.tensor(kx_list, dtype=torch.float64, device=device)
    ky_t = torch.tensor(ky_list, dtype=torch.float64, device=device)

    eps_si_loss = eps_si_sellmeier(WL_UM, kappa_eff=KAPPA_SI).to(device)
    eps_si_pure = eps_si_sellmeier(WL_UM, kappa_eff=0.0).to(device)
    eps_sub = eps_sio2_sellmeier(WL_UM).to(device)

    out_eval: dict = {"k_radii": k_radii.tolist(), "phi_deg": phi_deg.tolist(), "by_theta": {}}
    saved_arrays: dict = {"u_hi": u_hi.detach().cpu().numpy()}

    for th_sw in thetas_eval:
        rho_tilde, eps_l, nxl, nyl = ssp_2d_slanted_layers(
            u_hi, theta_sw_deg=th_sw, cd_bias_um=0.0, n_layers=8,
            filter_radius_um=FILTER_R_UM, anchor="mid", spec=spec_hi,
            eps_si=eps_si_loss, eps_hole=1.0, beta_pre=5.5, beta_proj=None, c4v=True,
        )
        # Batched chunks of 6 k-points to stay comfortably under 3.77 GiB VRAM at M=6, L=8
        t_labs, j_ts, r_s_l, t_s_l, r_p_l, t_p_l = [], [], [], [], [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for st in range(0, len(kx_t), 6):
                en = min(st + 6, len(kx_t))
                res = solve_3d_multilayer(
                    eps_l, WL_UM, kx_t[st:en], ky_t[st:en],
                    spec=spec_hi, formulation="normal", backend=backend,
                    nx_layers=nxl, ny_layers=nyl, eps_sub=eps_sub,
                    propagator="ps16", num_slices=8, num_refine=2,
                )
                t_labs.append(res.T_lab.cpu().numpy())
                j_ts.append(res.J_t.cpu().numpy())
                r_s_l.append(res.R_s.cpu().numpy())
                t_s_l.append(res.T_s.cpu().numpy())
                r_p_l.append(res.R_p.cpu().numpy())
                t_p_l.append(res.T_p.cpu().numpy())

            # Lossless energy conservation verification at one representative oblique point (k_r=0.10, phi=22.5)
            _, eps_p, _, _ = ssp_2d_slanted_layers(
                u_hi, theta_sw_deg=th_sw, cd_bias_um=0.0, n_layers=8,
                filter_radius_um=FILTER_R_UM, anchor="mid", spec=spec_hi,
                eps_si=eps_si_pure, eps_hole=1.0, beta_pre=5.5, beta_proj=None, c4v=True,
            )
            res_p = solve_3d_multilayer(
                eps_p, WL_UM, 0.10 * math.cos(math.radians(22.5)), 0.10 * math.sin(math.radians(22.5)),
                spec=spec_hi, formulation="normal", backend=backend,
                nx_layers=nxl, ny_layers=nyl, eps_sub=eps_sub,
                propagator="ps16", num_slices=8, num_refine=2,
            )
            e_err_lossless = float(res_p.energy_err[0].item())

        T_oct = np.concatenate(t_labs, axis=0).reshape(len(k_radii), len(phi_deg), 2, 2)
        J_oct = np.concatenate(j_ts, axis=0).reshape(len(k_radii), len(phi_deg), 2, 2)
        R_s_arr = np.concatenate(r_s_l, axis=0)
        T_s_arr = np.concatenate(t_s_l, axis=0)
        R_p_arr = np.concatenate(r_p_l, axis=0)
        T_p_arr = np.concatenate(t_p_l, axis=0)

        # Compute exact Laplacian R^2 against optimal c* (kr/K_MAX)^2 I_2 across entire octant
        KR_g = np.repeat(k_radii[:, None], len(phi_deg), axis=1)
        W_g = (KR_g / K_MAX) ** 2
        tr = T_oct[..., 0, 0] + T_oct[..., 1, 1]
        c_opt = np.sum(W_g * tr) / (2.0 * np.sum(W_g ** 2))
        T_id = np.zeros_like(T_oct)
        T_id[..., 0, 0] = c_opt * W_g
        T_id[..., 1, 1] = c_opt * W_g
        ss_res = float(np.sum(np.abs(T_oct - T_id) ** 2))
        # Total variance around mean
        mean_T = np.mean(T_oct, axis=(0, 1), keepdims=True)
        ss_tot = float(np.sum(np.abs(T_oct - mean_T) ** 2))
        r2_tensor = 1.0 - ss_res / max(ss_tot, 1e-18)

        # Also radial amplitude R^2 of |T_xx| & |T_yy| vs |c_opt| * W_g
        t_dc_sq = float(0.5 * np.sum(np.abs(T_oct[0, 0]) ** 2))
        t_edge_sq = float(np.mean(0.5 * (np.abs(T_oct[-1, :, 0, 0]) ** 2 + np.abs(T_oct[-1, :, 1, 1]) ** 2)))
        max_tsp = float(np.max(np.abs(J_oct[..., 0, 1])))
        abs_mean = float(np.mean(np.maximum(0.0, 1.0 - 0.5 * (R_s_arr + T_s_arr + R_p_arr + T_p_arr))))

        axis, T_full, _ = _reconstruct_full_2d_tensor(k_radii, phi_deg, T_oct, n_grid=129)
        key = f"{int(th_sw)}"
        out_eval["by_theta"][key] = {
            "theta_sw_deg": th_sw,
            "r2_tensor_laplacian": r2_tensor,
            "alpha_edge_amp": float(abs(c_opt)),
            "dc_transmittance": t_dc_sq,
            "edge_transmittance": t_edge_sq,
            "contrast_edge_over_dc": float(t_edge_sq / max(t_dc_sq, 1e-12)),
            "max_abs_t_sp": max_tsp,
            "mean_absorption_kappa1e4": abs_mean,
            "lossless_energy_err": e_err_lossless,
            "eval_elapsed_sec": time.perf_counter() - t0,
        }
        saved_arrays[f"T_oct_{key}"] = T_oct
        saved_arrays[f"T_full_{key}"] = T_full
        saved_arrays[f"eps_layers_{key}"] = eps_l.detach().cpu().real.numpy()
        saved_arrays["k_axis"] = axis
        saved_arrays["rho_tilde"] = rho_tilde.detach().cpu().numpy()

        print(
            f"  [HI-RES {label} @ {th_sw:.0f}°] R²={r2_tensor:.4f} | |c*|={abs(c_opt):.3f} | "
            f"T_dc={t_dc_sq:.4f} | T_edge={t_edge_sq:.3f} | max|t_sp|={max_tsp:.4f} | "
            f"abs={abs_mean:.4f} | E_err={e_err_lossless:.2e} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    return out_eval, saved_arrays


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    nx = ny = 64
    dx = PERIOD_UM / nx
    x = (torch.arange(nx, dtype=torch.float64, device=device) + 0.5) * dx - 0.5 * PERIOD_UM
    X, Y = torch.meshgrid(x, x, indexing="ij")
    R = torch.sqrt(X * X + Y * Y)
    # Seed: circular air hole r = 0.220 um (natural deep DC notch T(0,0) = 0.0007 at 1.55 um, P=0.96 um)
    # plus small C4v cos(4*phi) perturbation to open topology freedom cleanly.
    phi = torch.atan2(Y, X)
    u_init = 2.2 * torch.tanh((R - 0.220) / 0.040) + 0.08 * torch.cos(4.0 * phi) * torch.exp(-((R - 0.22) / 0.08) ** 2)
    u_init = symmetrize_c4v(u_init)

    stages = [(4, 25), (5, 20)]
    print("=== [1/2] Optimizing Nominal (90 deg only) 3D C4v Laplacian Metasurface ===")
    u_nom, meta_nom = _optimize_design("NOMINAL-90", u_init, corners=[(90.0, 0.0)], stages=stages)

    print("\n=== [2/2] Optimizing Slanted-Robust (82-90 deg Minimax) 3D C4v Laplacian Metasurface ===")
    robust_corners = [(90.0, 0.0), (86.0, 0.0), (82.0, 0.0)]
    u_rob, meta_rob = _optimize_design("ROBUST-82-90", u_init, corners=robust_corners, stages=stages)

    print("\n=== High-Resolution Verification (M=6, N_G=113, 2N_G=226, L=8, 128x128, gpu_ozaki_int8 + ps16) ===")
    eval_nom, arr_nom = _evaluate_highres("NOMINAL-90", u_nom, [90.0, 85.0, 82.0], backend="gpu_ozaki_int8")
    eval_rob, arr_rob = _evaluate_highres("ROBUST-82-90", u_rob, [90.0, 85.0, 82.0], backend="gpu_ozaki_int8")

    summary = {
        "metadata": {
            "wl_um": WL_UM,
            "period_um": PERIOD_UM,
            "thickness_um": THICKNESS_UM,
            "filter_radius_um": FILTER_R_UM,
            "anchor": "mid",
            "kappa_si": KAPPA_SI,
            "n_si_1550_real": float(eps_si_sellmeier(WL_UM).real.sqrt().item()),
            "n_sio2_1550": float(eps_sio2_sellmeier(WL_UM).real.sqrt().item()),
            "k_max_na": K_MAX,
            "opt_config": {
                "stages": [{"max_order": 4, "steps": 25}, {"max_order": 5, "steps": 20}],
                "n_layers": 6,
                "grid": 64,
                "backend": "gpu_f64",
                "propagator": "ps16",
                "dc_weight": 25.0,
                "dc_log_weight": 0.04,
                "dc_log_scale": 1e-4,
                "sign_weight": 120.0,
                "sign_margin": 0.004,
            },
            "eval_config": {"max_order": 6, "N_G": 113, "matrix_dim": 226, "n_layers": 8, "grid": 128, "backend": "gpu_ozaki_int8", "propagator": "ps16"},
            "robust_corners": robust_corners,
        },
        "nominal": {"opt": meta_nom, "eval": eval_nom},
        "robust": {"opt": meta_rob, "eval": eval_rob},
    }
    json_path = OUT_DIR / "design_3d_c4v_laplacian.json"
    npz_path = OUT_DIR / "design_3d_c4v_laplacian.npz"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    npz_payload = {f"nom_{k}": v for k, v in arr_nom.items()}
    npz_payload.update({f"rob_{k}": v for k, v in arr_rob.items()})
    np.savez_compressed(npz_path, **npz_payload)
    print(f"\nSaved -> {json_path}\nSaved -> {npz_path}")


if __name__ == "__main__":
    main()
