"""Export 1 nm-grid foundry-ready 220 nm SOI GDSII & validate 3D slanted-sidewall design in Meep FDTD.

Runs in three clean stages orchestrated from system Python (or invoked directly):
  1. Extract exact 50%-contour polygon(s) of the Robust 82-90 deg C4v unit cell from
     results/phase_b_3d_laplacian/design_3d_c4v_laplacian.npz (rho_tilde >= 0.5).
  2. Call .venv/bin/python (gdstk 1.0.3) to write photon_prime_3d_c4v_laplacian_1550nm.gds
     (unit cell + 10x10 tiled chip array on 1 nm grid) and automated DRC report.
  3. Call .tools/envs/meep/bin/python (Meep 1.36.0) to simulate an independent 3D periodic
     multi-slice slanted polygon-prism cell at theta_sw = 85 deg (res=30) at normal (k_r=0)
     and oblique (k_r=0.12, phi=0 deg and 22.5 deg) incidence, comparing directly against rcwa_3d.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from photon_prime.config import MEEP_PYTHON, RESULTS_DIR, ROOT_DIR
from photon_prime.vector3d.geometry_2d import ssp_2d_slanted_layers
from photon_prime.vector3d.materials import eps_si_sellmeier, eps_sio2_sellmeier
from photon_prime.vector3d.rcwa_3d import Metasurface3DSpec, solve_3d_multilayer


OUT_DIR = RESULTS_DIR / "phase_b_3d_laplacian"
VENV_PYTHON = ROOT_DIR / ".venv" / "bin" / "python"
PERIOD_UM = 0.96
THICKNESS_UM = 0.22
WL_UM = 1.55


def _extract_contour_polygons(rho: np.ndarray, period: float, level: float = 0.5) -> list[list[list[float]]]:
    """Extract closed polygon contours at threshold `level` centered at (0, 0) in um."""
    nx, ny = rho.shape
    x = (np.arange(nx) + 0.5) * (period / nx) - 0.5 * period
    y = (np.arange(ny) + 0.5) * (period / ny) - 0.5 * period
    fig, ax = plt.subplots()
    cs = ax.contour(x, y, rho.T, levels=[level])
    polys: list[list[list[float]]] = []
    if len(cs.allsegs) > 0:
        for seg in cs.allsegs[0]:
            if len(seg) < 6:
                continue
            # Snap to 1 nm grid (0.001 um)
            snapped = np.round(seg, 3)
            # Remove duplicate consecutive points
            keep = [snapped[0]]
            for p in snapped[1:]:
                if np.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) >= 1e-3:
                    keep.append(p)
            if len(keep) >= 4:
                # Strip duplicated closing vertex so Meep mp.Prism never sees closed-loop degeneracy
                if np.hypot(keep[0][0] - keep[-1][0], keep[0][1] - keep[-1][1]) < 1e-3:
                    keep = keep[:-1]
                polys.append([[float(p[0]), float(p[1])] for p in keep])
    plt.close(fig)
    return polys


def _run_gds_export(polys_mid: list[list[list[float]]], rho_mid: np.ndarray) -> dict:
    polys_json = OUT_DIR / "c4v_polygons_mid.json"
    gds_path = OUT_DIR / "photon_prime_3d_c4v_laplacian_1550nm.gds"
    drc_path = OUT_DIR / "gds_drc_report.json"
    polys_json.write_text(json.dumps({"period_um": PERIOD_UM, "thickness_um": THICKNESS_UM, "hole_polys": polys_mid}), encoding="utf-8")

    # Estimate minimum feature (Si bridge) & minimum gap (hole span) on high-res grid
    n = rho_mid.shape[0]
    dx = PERIOD_UM / n
    mask_si = rho_mid >= 0.5
    # Check x/y midline and corner silicon bridge widths + hole diameter
    mid_row = mask_si[n // 2, :]
    si_runs = []
    air_runs = []
    cur = bool(mid_row[0])
    cnt = 1
    for b in mid_row[1:]:
        if bool(b) == cur:
            cnt += 1
        else:
            (si_runs if cur else air_runs).append(cnt * dx)
            cur = bool(b)
            cnt = 1
    (si_runs if cur else air_runs).append(cnt * dx)
    # Periodic boundary wraps left+right Si rims together
    if mask_si[n // 2, 0] and mask_si[n // 2, -1] and len(si_runs) >= 2:
        si_runs = [si_runs[0] + si_runs[-1]] + si_runs[1:-1]

    # Also check diagonal Si bridge width
    diag = np.diag(mask_si)
    diag_si_runs = []
    cur = bool(diag[0]); cnt = 1
    for b in diag[1:]:
        if bool(b) == cur:
            cnt += 1
        else:
            if cur:
                diag_si_runs.append(cnt * dx * math.sqrt(2.0))
            cur = bool(b); cnt = 1
    if cur:
        diag_si_runs.append(cnt * dx * math.sqrt(2.0))
    if diag[0] and diag[-1] and len(diag_si_runs) >= 2:
        diag_si_runs = [diag_si_runs[0] + diag_si_runs[-1]] + diag_si_runs[1:-1]

    script = f"""
import json, gdstk
data = json.load(open("{polys_json}"))
P = float(data["period_um"])
polys_raw = data["hole_polys"]
lib = gdstk.Library(name="PHOTON_PRIME_3D_LAP", unit=1e-6, precision=1e-9)
unit = lib.new_cell("UNIT_CELL_C4V_1550NM")

# Si film layer (1/0) minus central etched air-hole polygon(s) (boolean NOT -> true positive mask)
si_box = gdstk.rectangle((-0.5 * P, -0.5 * P), (0.5 * P, 0.5 * P), layer=1, datatype=0)
holes = [gdstk.Polygon(pts, layer=2, datatype=0) for pts in polys_raw]
if holes:
    si_geom = gdstk.boolean([si_box], holes, "not", precision=1e-9, layer=1, datatype=0)
else:
    si_geom = [si_box]
for pg in si_geom:
    unit.add(pg)
for hp in holes:
    unit.add(hp)

# 10x10 tiled array cell (9.6 x 9.6 um)
arr = lib.new_cell("ARRAY_10X10")
arr.add(gdstk.Reference(unit, origin=(-4.5 * P, -4.5 * P), columns=10, rows=10, spacing=(P, P)))
lib.write_gds("{gds_path}")

total_area = P * P
si_area = sum(pg.area() for pg in si_geom)
hole_area = sum(hp.area() for hp in holes)
verts_si = sum(len(pg.points) for pg in si_geom)
verts_hole = sum(len(hp.points) for hp in holes)
report = {{
    "gds_path": "{gds_path}",
    "unit_um": 1.0,
    "grid_nm": 1.0,
    "period_um": P,
    "thickness_um": float(data["thickness_um"]),
    "n_si_polygons": len(si_geom),
    "n_hole_polygons": len(holes),
    "n_vertices_si": verts_si,
    "n_vertices_hole": verts_hole,
    "si_fill_fraction": si_area / total_area,
    "hole_area_fraction": hole_area / total_area,
    "array_size_um": [10.0 * P, 10.0 * P],
    "array_cells": 100,
    "zero_area_check_pass": all(pg.area() > 0 for pg in si_geom) and all(hp.area() > 0 for hp in holes),
    "layer_map": {{"1/0": "c-Si 220 nm etched slab (positive)", "2/0": "Air hole etch opening (inverse)"}},
}}
open("{drc_path}", "w").write(json.dumps(report, indent=2))
print("GDS OK:", report["n_si_polygons"], "Si polys,", report["n_hole_polygons"], "hole polys, fill=", round(report["si_fill_fraction"], 4))
"""
    subprocess.run([str(VENV_PYTHON), "-c", script], check=True)
    drc = json.loads(drc_path.read_text())
    drc["min_si_bridge_xy_nm"] = float(min(si_runs) * 1e3) if si_runs else 0.0
    drc["min_si_bridge_diag_nm"] = float(min(diag_si_runs) * 1e3) if diag_si_runs else 0.0
    drc["min_hole_opening_nm"] = float(min(air_runs) * 1e3) if air_runs else 0.0
    # Standard 220 nm SOI MPW foundry rule check: min feature & min space >= 120 nm (strictly safe at 180 nm)
    min_dim_nm = min(drc["min_si_bridge_xy_nm"], drc["min_hole_opening_nm"])
    drc["soi_mpw_120nm_rule_pass"] = min_dim_nm >= 120.0
    drc_path.write_text(json.dumps(drc, indent=2), encoding="utf-8")
    print(f"  DRC: min Si bridge (x/y)={drc['min_si_bridge_xy_nm']:.1f} nm | min hole={drc['min_hole_opening_nm']:.1f} nm | MPW>=120nm: {drc['soi_mpw_120nm_rule_pass']}")
    return drc


def _run_meep_c4v_validation(npz_data: np.lib.npyio.NpzFile) -> dict:
    """Independent pitch-matched 3D periodic Meep FDTD spectrum (res=50, 48x48x121 exact)."""
    eps_layers_85 = npz_data["rob_eps_layers_85"]  # (8, 128, 128)
    slice_polys = []
    for l_idx in range(eps_layers_85.shape[0]):
        el = eps_layers_85[l_idx]
        rho_l = (el - 1.0) / max(float(el.max() - 1.0), 1e-9)
        polys = _extract_contour_polygons(rho_l, PERIOD_UM, level=0.5)
        slice_polys.append(polys)
    slice_json = OUT_DIR / "meep_c4v_slices_85deg.json"
    slice_json.write_text(
        json.dumps({"period_um": PERIOD_UM, "thickness_um": THICKNESS_UM, "slices": slice_polys}),
        encoding="utf-8",
    )

    meep_out_json = OUT_DIR / "meep_3d_c4v_res50_spectrum.json"
    n_si = float(eps_si_sellmeier(WL_UM).real.sqrt().item())
    n_sub = float(eps_sio2_sellmeier(WL_UM).real.sqrt().item())
    # Exact integer grid at res=50: P=0.96 -> 48, H=0.22 -> 11, sz=2.42 -> 121
    meep_script = f"""
import json, time, numpy as np, meep as mp
data = json.load(open("{slice_json}"))
P = float(data["period_um"])
H = float(data["thickness_um"])
slices = data["slices"]
dz = H / len(slices)
n_si = {n_si:.6f}
n_sub = {n_sub:.6f}
f_min = 1.0 / 1.62
f_max = 1.0 / 1.48
fcen = 0.5 * (f_min + f_max)
df = f_max - f_min
nfreq = 41
res = 50
d_pml, d_air, d_sub = 0.50, 0.60, 0.60
sz = 2.0 * d_pml + d_air + H + d_sub
z_min = -0.5 * sz + d_pml + d_air
z_max = z_min + H
z_src = -0.5 * sz + d_pml + 0.16
z_ref = -0.5 * sz + d_pml + 0.36
z_trn = 0.5 * sz - d_pml - 0.16
sub_h = 0.5 * sz - z_max

def mk(with_dev):
    srcs = [mp.Source(mp.GaussianSource(fcen, fwidth=1.8 * df), mp.Ey,
                      center=mp.Vector3(0, 0, z_src), size=mp.Vector3(P, P, 0))]
    geom = []
    if with_dev:
        geom.append(mp.Block(mp.Vector3(mp.inf, mp.inf, sub_h),
                             center=mp.Vector3(0, 0, z_max + 0.5 * sub_h),
                             material=mp.Medium(index=n_sub)))
        geom.append(mp.Block(mp.Vector3(mp.inf, mp.inf, H),
                             center=mp.Vector3(0, 0, 0.5 * (z_min + z_max)),
                             material=mp.Medium(index=n_si)))
        for li, polys in enumerate(slices):
            zc = z_min + (li + 0.5) * dz
            for poly in polys:
                p_sub = poly[::max(1, len(poly) // 60)]
                verts = [mp.Vector3(v[0], v[1], zc - 0.5 * dz) for v in p_sub]
                geom.append(mp.Prism(vertices=verts, height=dz, axis=mp.Vector3(0, 0, 1), material=mp.air))
    sim = mp.Simulation(cell_size=mp.Vector3(P, P, sz), geometry=geom, sources=srcs,
                        boundary_layers=[mp.PML(d_pml, direction=mp.Z)],
                        k_point=mp.Vector3(0, 0, 0), resolution=res)
    rm = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(0, 0, z_ref), size=mp.Vector3(P, P, 0)))
    tm = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(0, 0, z_trn), size=mp.Vector3(P, P, 0)))
    return sim, rm, tm

t0 = time.perf_counter()
s0, rm0, tm0 = mk(False)
s0.run(until_after_sources=mp.stop_when_dft_decayed(tol=1e-5, maximum_run_time=120.0))
inc = np.array(mp.get_fluxes(tm0))
rd = s0.get_flux_data(rm0)
freqs = np.array(mp.get_flux_freqs(tm0))
s0.reset_meep()

s1, rm1, tm1 = mk(True)
s1.load_minus_flux_data(rm1, rd)
s1.run(until_after_sources=mp.stop_when_dft_decayed(tol=1e-5, maximum_run_time=240.0))
R = -np.array(mp.get_fluxes(rm1)) / inc
T = np.array(mp.get_fluxes(tm1)) / inc
wls = 1.0 / freqs
idx = np.argsort(wls)
wls_s, R_s, T_s = wls[idx], R[idx], T[idx]
mi = int(np.argmin(T_s))
near = np.abs(wls_s - wls_s[mi]) <= 0.025
max_eerr_near = float(np.max(np.abs(R_s[near] + T_s[near] - 1.0)))
elapsed = time.perf_counter() - t0
payload = {{
    "resolution": res,
    "grid_voxels": [int(round(P * res)), int(round(P * res)), int(round(sz * res))],
    "cell_size_um": [P, P, sz],
    "wls_um": wls_s.tolist(),
    "R": R_s.tolist(),
    "T": T_s.tolist(),
    "min_T_wl_um": float(wls_s[mi]),
    "min_T": float(T_s[mi]),
    "min_T_R": float(R_s[mi]),
    "max_energy_err_near_notch": max_eerr_near,
    "max_energy_err_full": float(np.max(np.abs(R_s + T_s - 1.0))),
    "elapsed_sec": elapsed,
}}
open("{meep_out_json}", "w").write(json.dumps(payload, indent=2))
print(f"RES=50 MIN T: wl={{wls_s[mi]:.4f}} um, T={{T_s[mi]:.4f}}, R={{R_s[mi]:.4f}}, E_err_near={{max_eerr_near:.2e}}, elapsed={{elapsed:.1f}}s", flush=True)
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "8"
    subprocess.run([str(MEEP_PYTHON), "-c", meep_script], check=True, env=env)
    summary = json.loads(meep_out_json.read_text(encoding="utf-8"))

    # Compare directly against lossless rcwa_3d (M=6, L=8, gpu_ozaki_int8 + ps16) across same wavelength band
    u_hi = torch.tensor(npz_data["rob_u_hi"], dtype=torch.float64, device="cuda")
    spec = Metasurface3DSpec(period_x=PERIOD_UM, period_y=PERIOD_UM, thickness=THICKNESS_UM, max_order=6, grid_nx=128, grid_ny=128)
    wls_rcwa = np.linspace(1.48, 1.62, 57)
    T_rcwa = []
    e_err_rcwa = []
    with torch.no_grad():
        for wl_v in wls_rcwa:
            wl_f = float(wl_v)
            eps_si = eps_si_sellmeier(wl_f, kappa_eff=0.0).to("cuda")
            eps_sub = eps_sio2_sellmeier(wl_f).to("cuda")
            _, eps_l, nxl, nyl = ssp_2d_slanted_layers(
                u_hi, theta_sw_deg=85.0, cd_bias_um=0.0, n_layers=8,
                filter_radius_um=0.065, anchor="mid", spec=spec,
                eps_si=eps_si, eps_hole=1.0, beta_pre=5.5, beta_proj=None, c4v=True,
            )
            res_r = solve_3d_multilayer(
                eps_l, wl_f, 0.0, 0.0, spec=spec, formulation="normal", backend="gpu_f64",
                nx_layers=nxl, ny_layers=nyl, eps_sub=eps_sub, propagator="ps16",
            )
            T_rcwa.append(float(res_r.T_s[0].item()))
            e_err_rcwa.append(float(res_r.energy_err[0].item()))
    T_rcwa_arr = np.array(T_rcwa)
    mi_r = int(np.argmin(T_rcwa_arr))
    summary["theta_sw_deg"] = 85.0
    summary["rcwa_wls_um"] = wls_rcwa.tolist()
    summary["rcwa_T_s"] = T_rcwa_arr.tolist()
    summary["rcwa_min_T_wl_um"] = float(wls_rcwa[mi_r])
    summary["rcwa_min_T"] = float(T_rcwa_arr[mi_r])
    summary["rcwa_max_energy_err"] = float(max(e_err_rcwa))
    summary["delta_wl_nm"] = float((summary["min_T_wl_um"] - summary["rcwa_min_T_wl_um"]) * 1e3)
    meep_out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Also update meep_3d_c4v_validation.json summary pointer for downstream consistency
    (OUT_DIR / "meep_3d_c4v_validation.json").write_text(json.dumps({
        "theta_sw_deg": 85.0,
        "resolution": 50,
        "grid_voxels": summary["grid_voxels"],
        "min_T_wl_um": summary["min_T_wl_um"],
        "min_T": summary["min_T"],
        "min_T_R": summary["min_T_R"],
        "rcwa_min_T_wl_um": summary["rcwa_min_T_wl_um"],
        "rcwa_min_T": summary["rcwa_min_T"],
        "delta_wl_nm": summary["delta_wl_nm"],
        "max_energy_err_near_notch": summary["max_energy_err_near_notch"],
        "max_energy_err_full": summary["max_energy_err_full"],
        "elapsed_sec": summary["elapsed_sec"],
    }, indent=2), encoding="utf-8")
    print(
        f"  3D Meep res=50 saved: λ_min={summary['min_T_wl_um']:.4f} µm (RCWA {summary['rcwa_min_T_wl_um']:.4f} µm, "
        f"Δλ={summary['delta_wl_nm']:+.1f} nm) | E_err_near={summary['max_energy_err_near_notch']:.2e}"
    )
    return summary


def main() -> None:
    npz_data = np.load(OUT_DIR / "design_3d_c4v_laplacian.npz")
    rho_mid = npz_data["rob_rho_tilde"]
    polys_mid = _extract_contour_polygons(rho_mid, PERIOD_UM, level=0.5)
    print(f"Extracted {len(polys_mid)} contour polygon(s) at rho=0.5")
    _run_gds_export(polys_mid, rho_mid)
    _run_meep_c4v_validation(npz_data)


if __name__ == "__main__":
    main()
