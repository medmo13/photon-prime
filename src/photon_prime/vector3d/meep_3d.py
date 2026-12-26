"""Independent 3D periodic Meep FDTD validation for slanted-cone/frustum metasurfaces.

Run inside the isolated Meep environment:
  OMP_NUM_THREADS=8 PYTHONPATH=src .tools/envs/meep/bin/python -m photon_prime.vector3d.meep_3d ...
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import meep as mp
import numpy as np


def _run_3d_sim(
    period_x: float,
    period_y: float,
    thickness: float,
    r_top: float,
    r_bot: float,
    n_si: float,
    n_sub: float,
    wl_min: float,
    wl_max: float,
    nfreq: int,
    resolution: int,
    theta_deg: float,
    phi_deg: float,
    pol: str,
    with_device: bool,
    decay_threshold: float = 1e-4,
    max_until: float = 280.0,
) -> dict:
    d_pml = 0.65
    d_air = 0.85
    d_sub = 0.85
    sz = 2.0 * d_pml + d_air + thickness + d_sub
    cell = mp.Vector3(period_x, period_y, sz)

    fcen = 0.5 * (1.0 / wl_min + 1.0 / wl_max)
    df = 1.0 / wl_min - 1.0 / wl_max

    # Incident wavevector (in-plane kx, ky fixed at center frequency for single-Bloch run or matched dispersion)
    th_r = math.radians(theta_deg)
    ph_r = math.radians(phi_deg)
    kpar_x = fcen * math.sin(th_r) * math.cos(ph_r)
    kpar_y = fcen * math.sin(th_r) * math.sin(ph_r)
    kpt = mp.Vector3(kpar_x, kpar_y, 0.0)

    z_slab_min = -0.5 * sz + d_pml + d_air
    z_slab_max = z_slab_min + thickness
    z_slab_mid = 0.5 * (z_slab_min + z_slab_max)

    # Semi-infinite substrate extending flush from z_slab_max to +0.5*sz (no +z cell wraparound)
    sub_h = 0.5 * sz - z_slab_max
    geom = [
        mp.Block(
            size=mp.Vector3(mp.inf, mp.inf, sub_h),
            center=mp.Vector3(0, 0, z_slab_max + 0.5 * sub_h),
            material=mp.Medium(index=n_sub),
        )
    ]
    if with_device:
        geom.append(
            mp.Block(
                size=mp.Vector3(mp.inf, mp.inf, thickness),
                center=mp.Vector3(0, 0, z_slab_mid),
                material=mp.Medium(index=n_si),
            )
        )
        # Continuous slanted conical air hole centered at z_slab_mid
        # Meep Cone: radius at -0.5*height, radius2 at +0.5*height along axis +z
        geom.append(
            mp.Cone(
                radius=r_top,
                radius2=r_bot,
                height=thickness,
                center=mp.Vector3(0, 0, z_slab_mid),
                axis=mp.Vector3(0.0, 0.0, 1.0),
                material=mp.air,
            )
        )

    z_src = -0.5 * sz + d_pml + 0.20
    z_refl = -0.5 * sz + d_pml + 0.45
    z_tran = 0.5 * sz - d_pml - 0.25

    # Project s or p polarization vector at center frequency
    if abs(theta_deg) < 1e-9:
        ex_amp, ey_amp = (0.0, 1.0) if pol == "s" else (1.0, 0.0)
    else:
        if pol == "s":
            ex_amp, ey_amp = -math.sin(ph_r), math.cos(ph_r)
        else:
            # p in-plane polarization projected via cos(theta)
            ex_amp, ey_amp = math.cos(th_r) * math.cos(ph_r), math.cos(th_r) * math.sin(ph_r)

    def _amp_ex(p):
        return ex_amp * np.exp(1j * 2.0 * np.pi * (kpar_x * p.x + kpar_y * p.y))

    def _amp_ey(p):
        return ey_amp * np.exp(1j * 2.0 * np.pi * (kpar_x * p.x + kpar_y * p.y))

    src_fwidth = 3.0 * df
    sources = []
    if abs(ex_amp) > 1e-12:
        sources.append(
            mp.Source(
                mp.GaussianSource(fcen, fwidth=src_fwidth),
                component=mp.Ex,
                center=mp.Vector3(0, 0, z_src),
                size=mp.Vector3(period_x, period_y, 0),
                amp_func=_amp_ex,
            )
        )
    if abs(ey_amp) > 1e-12:
        sources.append(
            mp.Source(
                mp.GaussianSource(fcen, fwidth=src_fwidth),
                component=mp.Ey,
                center=mp.Vector3(0, 0, z_src),
                size=mp.Vector3(period_x, period_y, 0),
                amp_func=_amp_ey,
            )
        )

    sim = mp.Simulation(
        cell_size=cell,
        geometry=geom if with_device else [],
        sources=sources,
        boundary_layers=[mp.PML(d_pml, direction=mp.Z)],
        k_point=kpt,
        resolution=resolution,
        force_complex_fields=True,
        ensure_periodicity=True,
    )

    refl_mon = sim.add_flux(
        fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(0, 0, z_refl), size=mp.Vector3(period_x, period_y, 0))
    )
    tran_mon = sim.add_flux(
        fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(0, 0, z_tran), size=mp.Vector3(period_x, period_y, 0))
    )
    dft_tran = sim.add_dft_fields(
        [mp.Ex, mp.Ey], fcen, df, nfreq, center=mp.Vector3(0, 0, z_tran), size=mp.Vector3(period_x, period_y, 0)
    )

    t0 = time.perf_counter()
    if with_device:
        # Must capture normalization run first; caller handles subtracting refl_data
        pass

    return {
        "sim": sim,
        "refl_mon": refl_mon,
        "tran_mon": tran_mon,
        "dft_tran": dft_tran,
        "fcen": fcen,
        "df": df,
        "z_tran": z_tran,
        "kpar": (kpar_x, kpar_y),
        "t0": t0,
        "max_until": max_until,
        "decay_threshold": decay_threshold,
    }


def run_meep_3d_hole_benchmark(
    period_x: float = 0.96,
    period_y: float = 0.96,
    thickness: float = 0.22,
    r_top: float = 0.26,
    theta_sw_deg: float = 85.0,
    n_si: float = 3.4757,
    n_sub: float = 1.4440,
    wl_min: float = 1.48,
    wl_max: float = 1.62,
    nfreq: int = 36,
    resolution: int = 24,
    theta_deg: float = 0.0,
    phi_deg: float = 22.5,
    pol: str = "s",
    max_until: float = 260.0,
    dft_tol: float = 1e-7,
) -> dict:
    """Run paired air-ref + 3D slanted-cone SOI simulation and extract Jones order-0 amplitudes."""
    cot_sw = 0.0 if abs(theta_sw_deg - 90.0) < 1e-8 else 1.0 / math.tan(math.radians(theta_sw_deg))
    r_bot = max(0.02, r_top - thickness * cot_sw)

    # 1. Empty air reference run
    ref_ctx = _run_3d_sim(
        period_x, period_y, thickness, r_top, r_bot, n_si, n_sub, wl_min, wl_max, nfreq, resolution,
        theta_deg, phi_deg, pol, with_device=False, max_until=140.0
    )
    sim_r = ref_ctx["sim"]
    sim_r.run(until_after_sources=mp.stop_when_dft_decayed(tol=1e-6, maximum_run_time=150.0))
    inc_flux = np.array(mp.get_fluxes(ref_ctx["tran_mon"]), dtype=np.float64)
    refl_data = sim_r.get_flux_data(ref_ctx["refl_mon"])
    freqs = np.array(mp.get_flux_freqs(ref_ctx["tran_mon"]), dtype=np.float64)

    # Demodulate DFT planar monitor by exp(-i 2pi (kpar_x x + kpar_y y)) to isolate Bloch g=(0,0) order
    (x_arr, y_arr, _, _) = sim_r.get_array_metadata(dft_cell=ref_ctx["dft_tran"])
    X_m, Y_m = np.meshgrid(x_arr, y_arr, indexing="ij")
    demod = np.exp(-1j * 2.0 * np.pi * (ref_ctx["kpar"][0] * X_m + ref_ctx["kpar"][1] * Y_m))

    ex_ref_0 = []
    ey_ref_0 = []
    for fi in range(nfreq):
        ex_a = sim_r.get_dft_array(ref_ctx["dft_tran"], mp.Ex, fi)
        ey_a = sim_r.get_dft_array(ref_ctx["dft_tran"], mp.Ey, fi)
        ex_ref_0.append(complex(np.mean(ex_a * demod)))
        ey_ref_0.append(complex(np.mean(ey_a * demod)))
    ex_ref_0 = np.array(ex_ref_0, dtype=np.complex128)
    ey_ref_0 = np.array(ey_ref_0, dtype=np.complex128)
    sim_r.reset_meep()

    # 2. Full 3D device run with continuous slanted mp.Cone hole
    dev_ctx = _run_3d_sim(
        period_x, period_y, thickness, r_top, r_bot, n_si, n_sub, wl_min, wl_max, nfreq, resolution,
        theta_deg, phi_deg, pol, with_device=True, max_until=max_until
    )
    sim_d = dev_ctx["sim"]
    sim_d.load_minus_flux_data(dev_ctx["refl_mon"], refl_data)
    t_start = time.perf_counter()
    sim_d.run(until_after_sources=mp.stop_when_dft_decayed(tol=dft_tol, maximum_run_time=max_until))
    elapsed = time.perf_counter() - t_start

    R_spec = -np.array(mp.get_fluxes(dev_ctx["refl_mon"]), dtype=np.float64) / np.maximum(inc_flux, 1e-18)
    T_spec = np.array(mp.get_fluxes(dev_ctx["tran_mon"]), dtype=np.float64) / np.maximum(inc_flux, 1e-18)

    (x_d, y_d, _, _) = sim_d.get_array_metadata(dft_cell=dev_ctx["dft_tran"])
    Xd_m, Yd_m = np.meshgrid(x_d, y_d, indexing="ij")
    demod_d = np.exp(-1j * 2.0 * np.pi * (dev_ctx["kpar"][0] * Xd_m + dev_ctx["kpar"][1] * Yd_m))

    ex_dev_0 = []
    ey_dev_0 = []
    for fi in range(nfreq):
        ex_a = sim_d.get_dft_array(dev_ctx["dft_tran"], mp.Ex, fi)
        ey_a = sim_d.get_dft_array(dev_ctx["dft_tran"], mp.Ey, fi)
        ex_dev_0.append(complex(np.mean(ex_a * demod_d)))
        ey_dev_0.append(complex(np.mean(ey_a * demod_d)))
    ex_dev_0 = np.array(ex_dev_0, dtype=np.complex128)
    ey_dev_0 = np.array(ey_dev_0, dtype=np.complex128)

    # Project zero-order DFT averages onto (s, p) directions in substrate
    ph_r = math.radians(phi_deg)
    kpar_x, kpar_y = dev_ctx["kpar"]
    # Normalized k_par / fcen at each freq -> constant Bloch k_par!
    kpar_norm = np.sqrt(kpar_x**2 + kpar_y**2) / freqs
    kz_sup = np.sqrt(np.maximum(0.0, 1.0 - kpar_norm**2))
    kz_sub = np.sqrt(np.maximum(0.0, n_sub**2 - kpar_norm**2))
    ux, uy = (1.0, 0.0) if abs(theta_deg) < 1e-9 else (math.cos(ph_r), math.sin(ph_r))
    sx, sy = (0.0, 1.0) if abs(theta_deg) < 1e-9 else (-math.sin(ph_r), math.cos(ph_r))

    e_in_mag = np.sqrt(np.abs(sx * ex_ref_0 + sy * ey_ref_0) ** 2 + (1.0 / np.maximum(kz_sup, 1e-9)) ** 2 * np.abs(ux * ex_ref_0 + uy * ey_ref_0) ** 2)
    t_s_raw = (sx * ex_dev_0 + sy * ey_dev_0) / np.maximum(e_in_mag, 1e-12)
    t_p_raw = (n_sub / np.maximum(kz_sub, 1e-9)) * (ux * ex_dev_0 + uy * ey_dev_0) / np.maximum(e_in_mag, 1e-12)
    flux_scale = np.sqrt(kz_sub / np.maximum(kz_sup, 1e-9))
    t_s = flux_scale * t_s_raw
    t_p = flux_scale * t_p_raw

    return {
        "wavelengths_um": (1.0 / freqs).tolist(),
        "freqs": freqs.tolist(),
        "kpar_xy_inv_um": [kpar_x, kpar_y],
        "R": R_spec.tolist(),
        "T": T_spec.tolist(),
        "abs_t_s": np.abs(t_s).tolist(),
        "abs_t_p": np.abs(t_p).tolist(),
        "energy_err_max": float(np.max(np.abs(R_spec + T_spec - 1.0))),
        "runtime_sec": float(elapsed),
        "r_top": r_top,
        "r_bot": r_bot,
        "theta_sw_deg": theta_sw_deg,
        "resolution": resolution,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--period", type=float, default=0.96)
    ap.add_argument("--theta-sw", type=float, default=85.0)
    ap.add_argument("--r-top", type=float, default=0.26)
    ap.add_argument("--theta-deg", type=float, default=0.0)
    ap.add_argument("--phi-deg", type=float, default=22.5)
    ap.add_argument("--pol", choices=["s", "p"], default="s")
    ap.add_argument("--wl-min", type=float, default=1.48)
    ap.add_argument("--wl-max", type=float, default=1.62)
    ap.add_argument("--resolution", type=int, default=24)
    ap.add_argument("--nfreq", type=int, default=36)
    ap.add_argument("--dft-tol", type=float, default=1e-7)
    ap.add_argument("--max-until", type=float, default=500.0)
    args = ap.parse_args()

    res = run_meep_3d_hole_benchmark(
        period_x=args.period,
        period_y=args.period,
        r_top=args.r_top,
        theta_sw_deg=args.theta_sw,
        wl_min=args.wl_min,
        wl_max=args.wl_max,
        theta_deg=args.theta_deg,
        phi_deg=args.phi_deg,
        pol=args.pol,
        resolution=args.resolution,
        nfreq=args.nfreq,
        max_until=args.max_until,
        dft_tol=args.dft_tol,
    )
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved 3D Meep FDTD benchmark -> {out} (E_err={res['energy_err_max']:.3e}, t={res['runtime_sec']:.1f}s)")


if __name__ == "__main__":
    main()
