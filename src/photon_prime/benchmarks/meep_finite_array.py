"""Independent 2D finite-aperture FDTD simulator using continuous Meep Prism trapezoids."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import meep as mp
import numpy as np

from photon_prime.benchmarks.meep_trapezoid import (
    _compute_top_bot_widths,
    _make_trapezoid_prism,
)


def run_meep_finite_array(
    n_cells: int,
    period_x: float = 0.90,
    thickness: float = 0.25,
    bars_top_bot: Sequence[tuple[float, float, float]] = ((0.225, 0.30, 0.30), (0.675, 0.24, 0.24)),
    n_si: float = 3.48,
    n_sub: float = 1.45,
    wl_min: float = 1.29,
    wl_max: float = 1.40,
    nfreq: int = 121,
    resolution: int = 40,
    w0_frac: float = 0.30,
    decay_threshold: float = 1e-6,
    max_until_after_sources: float = 900.0,
    dft_wavelength_um: float | None = None,
    dft_out_npz: Path | None = None,
) -> dict:
    """Run finite-aperture 2D (x-y) TE (Ez) FDTD with 4-sided PMLs and closed-box flux."""
    mp.verbosity(0)
    t_start = time.perf_counter()

    l_array = float(n_cells) * float(period_x)
    w0 = float(w0_frac) * l_array

    dpml = 1.8
    pad_x = 2.5
    pad_air = 2.2
    pad_sub = 2.2

    sx = l_array + 2.0 * (pad_x + dpml)
    sy = 2.0 * dpml + pad_air + thickness + pad_sub

    y_slab_min = -0.5 * thickness
    y_slab_max = 0.5 * thickness
    y_top = 0.5 * sy

    y_src = y_slab_min - 1.5
    y_refl = y_slab_min - 0.8
    y_tran = y_slab_max + 1.0
    x_mon = 0.5 * l_array + 1.5

    f_min = 1.0 / wl_max
    f_max = 1.0 / wl_min
    fcen = 0.5 * (f_min + f_max)
    df = f_max - f_min
    src_df = 1.25 * df

    src_width = sx - 2.0 * dpml - 0.5
    sources = [
        mp.Source(
            mp.GaussianSource(frequency=fcen, fwidth=src_df),
            component=mp.Ez,
            center=mp.Vector3(0.0, y_src),
            size=mp.Vector3(src_width, 0.0),
            amp_func=lambda p, _w0=w0: math.exp(-((p.x / _w0) ** 2)),
        )
    ]
    pml_layers = [mp.PML(thickness=dpml)]
    cell_size = mp.Vector3(sx, sy, 0.0)

    refl_fr = mp.FluxRegion(center=mp.Vector3(0.0, y_refl), size=mp.Vector3(2.0 * x_mon, 0.0))
    tran_fr = mp.FluxRegion(center=mp.Vector3(0.0, y_tran), size=mp.Vector3(2.0 * x_mon, 0.0))
    y_side_mid = 0.5 * (y_refl + y_tran)
    h_side = y_tran - y_refl
    left_fr = mp.FluxRegion(center=mp.Vector3(-x_mon, y_side_mid), size=mp.Vector3(0.0, h_side), weight=-1.0)
    right_fr = mp.FluxRegion(center=mp.Vector3(x_mon, y_side_mid), size=mp.Vector3(0.0, h_side), weight=1.0)

    # 1. Reference empty-air run with closed-box forward normalization
    sim_ref = mp.Simulation(
        cell_size=cell_size,
        boundary_layers=pml_layers,
        geometry=[],
        sources=sources,
        resolution=resolution,
        ensure_periodicity=False,
    )
    refl_ref = sim_ref.add_flux(fcen, df, nfreq, refl_fr)
    tran_ref = sim_ref.add_flux(fcen, df, nfreq, tran_fr)
    left_ref = sim_ref.add_flux(fcen, df, nfreq, left_fr)
    right_ref = sim_ref.add_flux(fcen, df, nfreq, right_fr)

    sim_ref.run(
        until_after_sources=mp.stop_when_fields_decayed(
            20, mp.Ez, mp.Vector3(0.0, y_tran), 1e-6, sampling_interval=4
        )
    )
    inc_flux = (
        np.asarray(mp.get_fluxes(tran_ref), dtype=np.float64)
        + np.asarray(mp.get_fluxes(left_ref), dtype=np.float64)
        + np.asarray(mp.get_fluxes(right_ref), dtype=np.float64)
    )
    refl_data = sim_ref.get_flux_data(refl_ref)
    freqs = np.asarray(mp.get_flux_freqs(tran_ref), dtype=np.float64)

    # 2. Semi-infinite substrate + finite N_cells non-periodic trapezoid array
    sub_height = y_top - y_slab_max
    sub_center_y = y_slab_max + 0.5 * sub_height
    geometry: list[mp.GeometricObject] = [
        mp.Block(
            center=mp.Vector3(0.0, sub_center_y),
            size=mp.Vector3(mp.inf, sub_height, mp.inf),
            material=mp.Medium(index=n_sub),
        )
    ]

    for m in range(n_cells):
        x_left = -0.5 * l_array + m * period_x
        for xc_01, w_top, w_bot in bars_top_bot:
            if w_top <= 0.0 and w_bot <= 0.0:
                continue
            geometry.append(
                _make_trapezoid_prism(
                    x_center=x_left + float(xc_01),
                    w_top=max(1e-5, float(w_top)),
                    w_bot=max(1e-5, float(w_bot)),
                    y_slab_min=y_slab_min,
                    y_slab_max=y_slab_max,
                    n_si=n_si,
                )
            )

    sim = mp.Simulation(
        cell_size=cell_size,
        boundary_layers=pml_layers,
        geometry=geometry,
        sources=sources,
        resolution=resolution,
        ensure_periodicity=False,
    )
    refl = sim.add_flux(fcen, df, nfreq, refl_fr)
    tran = sim.add_flux(fcen, df, nfreq, tran_fr)
    left = sim.add_flux(fcen, df, nfreq, left_fr)
    right = sim.add_flux(fcen, df, nfreq, right_fr)
    sim.load_minus_flux_data(refl, refl_data)

    dft_vol = None
    dft_ez = None
    if dft_wavelength_um is not None:
        dft_width = min(sx - 2.0 * dpml - 0.4, l_array + 4.4)
        dft_vol = mp.Volume(center=mp.Vector3(0.0, 0.0), size=mp.Vector3(dft_width, 2.4))
        dft_ez = sim.add_dft_fields([mp.Ez], 1.0 / float(dft_wavelength_um), 0.0, 1, where=dft_vol)

    decayed_c = mp.stop_when_fields_decayed(
        25, mp.Ez, mp.Vector3(0.2 * period_x, 0.0), decay_threshold, sampling_interval=4
    )
    decayed_o = mp.stop_when_fields_decayed(
        25, mp.Ez, mp.Vector3(0.35 * l_array, 0.0), decay_threshold, sampling_interval=4
    )
    t_cap: list[float | None] = [None]

    def _stop(s: mp.Simulation) -> bool:
        if t_cap[0] is None:
            t_cap[0] = float(s.meep_time()) + float(max_until_after_sources)
        d_c = bool(decayed_c(s))
        d_o = bool(decayed_o(s))
        return bool((d_c and d_o) or float(s.meep_time()) >= float(t_cap[0]))

    sim.run(until_after_sources=_stop)

    refl_flux = np.asarray(mp.get_fluxes(refl), dtype=np.float64)
    tran_flux = np.asarray(mp.get_fluxes(tran), dtype=np.float64)
    left_flux = np.asarray(mp.get_fluxes(left), dtype=np.float64)
    right_flux = np.asarray(mp.get_fluxes(right), dtype=np.float64)

    R = -refl_flux / inc_flux
    T = tran_flux / inc_flux
    S_side = (left_flux + right_flux) / inc_flux
    wls = 1.0 / freqs

    order = np.argsort(wls)
    wls = wls[order]
    R = R[order]
    T = T[order]
    S_side = S_side[order]
    energy_error = float(np.max(np.abs(R + T + S_side - 1.0)))

    if dft_ez is not None and dft_vol is not None and dft_out_npz is not None:
        ez_arr = np.asarray(sim.get_dft_array(dft_ez, mp.Ez, 0))
        eps_arr = np.asarray(sim.get_array(vol=dft_vol, component=mp.Dielectric), dtype=np.float32)
        dft_out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dft_out_npz,
            ez_abs=np.abs(ez_arr).astype(np.float32),
            eps=eps_arr,
            x_extent=np.array([-0.5 * dft_vol.size.x, 0.5 * dft_vol.size.x], dtype=np.float32),
            y_extent=np.array([-0.5 * dft_vol.size.y, 0.5 * dft_vol.size.y], dtype=np.float32),
            dft_wavelength_um=np.float32(dft_wavelength_um),
            n_cells=np.int32(n_cells),
        )

    return {
        "n_cells": int(n_cells),
        "aperture_um": l_array,
        "w0_um": w0,
        "w0_frac": float(w0_frac),
        "wavelengths_um": wls.tolist(),
        "R": R.tolist(),
        "T": T.tolist(),
        "S_side": S_side.tolist(),
        "energy_error": energy_error,
        "runtime_sec": float(time.perf_counter() - t_start),
        "meep_time": float(sim.meep_time()),
        "resolution": int(resolution),
        "bars_top_bot": [list(map(float, b)) for b in bars_top_bot],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2D finite-aperture Meep Prism FDTD.")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--n-cells", type=int, required=True)
    parser.add_argument("--bars-json", type=Path, default=None, help="JSON list/dict of bars")
    parser.add_argument("--period-x", type=float, default=0.90)
    parser.add_argument("--thickness", type=float, default=0.25)
    parser.add_argument("--w1", type=float, default=0.30)
    parser.add_argument("--w2", type=float, default=0.24)
    parser.add_argument("--theta-sw", type=float, default=90.0)
    parser.add_argument("--cd-bias", type=float, default=0.0)
    parser.add_argument("--anchor", type=str, default="top", choices=["top", "mid"])
    parser.add_argument("--n-si", type=float, default=3.48)
    parser.add_argument("--n-sub", type=float, default=1.45)
    parser.add_argument("--wl-min", type=float, default=1.29)
    parser.add_argument("--wl-max", type=float, default=1.40)
    parser.add_argument("--nfreq", type=int, default=121)
    parser.add_argument("--resolution", type=int, default=40)
    parser.add_argument("--w0-frac", type=float, default=0.30)
    parser.add_argument("--decay-threshold", type=float, default=1e-6)
    parser.add_argument("--max-after", type=float, default=900.0)
    parser.add_argument("--dft-wl", type=float, default=None)
    parser.add_argument("--dft-npz", type=Path, default=None)
    args = parser.parse_args()

    if args.bars_json is not None:
        raw = json.loads(args.bars_json.read_text())
        if isinstance(raw, dict) and "bars_top_bot" in raw:
            bars_tb = [(float(item[0]), float(item[1]), float(item[2])) for item in raw["bars_top_bot"]]
        elif isinstance(raw, dict) and "bars" in raw:
            bars_nom = [(float(item[0]), float(item[1])) for item in raw["bars"]]
            bars_tb = _compute_top_bot_widths(
                bars_nom, args.thickness, args.theta_sw, args.cd_bias, args.anchor
            )
        else:
            if raw and len(raw[0]) == 3:
                bars_tb = [(float(item[0]), float(item[1]), float(item[2])) for item in raw]
            else:
                bars_nom = [(float(item[0]), float(item[1])) for item in raw]
                bars_tb = _compute_top_bot_widths(
                    bars_nom, args.thickness, args.theta_sw, args.cd_bias, args.anchor
                )
    else:
        bars_nom = [(0.25 * args.period_x, args.w1), (0.75 * args.period_x, args.w2)]
        bars_tb = _compute_top_bot_widths(
            bars_nom, args.thickness, args.theta_sw, args.cd_bias, args.anchor
        )

    res = run_meep_finite_array(
        n_cells=args.n_cells,
        period_x=args.period_x,
        thickness=args.thickness,
        bars_top_bot=bars_tb,
        n_si=args.n_si,
        n_sub=args.n_sub,
        wl_min=args.wl_min,
        wl_max=args.wl_max,
        nfreq=args.nfreq,
        resolution=args.resolution,
        w0_frac=args.w0_frac,
        decay_threshold=args.decay_threshold,
        max_until_after_sources=args.max_after,
        dft_wavelength_um=args.dft_wl,
        dft_out_npz=args.dft_npz,
    )
    res["theta_sw_deg"] = float(args.theta_sw)
    res["cd_bias_um"] = float(args.cd_bias)
    res["anchor"] = args.anchor
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2))
    print(
        f"Saved finite Meep (N={args.n_cells}, sw={args.theta_sw:.0f}deg) -> {args.out_json} | "
        f"energy_err={res['energy_error']:.2e} | S_side_max={max(res['S_side']):.4f} | "
        f"runtime={res['runtime_sec']:.2f}s"
    )


if __name__ == "__main__":
    main()
