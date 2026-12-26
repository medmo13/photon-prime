"""Independent 2D FDTD verification script using Meep for the canonical 1D q-BIC grating."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import meep as mp
import numpy as np


def run_meep_grating(
    period_x: float,
    thickness: float,
    w1: float,
    w2: float,
    n_si: float,
    n_sub: float,
    wl_min: float,
    wl_max: float,
    nfreq: int,
    resolution: int,
    x1_frac: float = 0.25,
    x2_frac: float = 0.75,
    decay_threshold: float = 1e-8,
    max_until_after_sources: float = 2000.0,
) -> dict:
    """Run periodic 2D (x-y) TE (Ez) FDTD simulation of the dimerized Si-on-SiO2 grating."""
    t_start = time.perf_counter()

    dpml = 2.5
    pad_air = 2.5
    pad_sub = 2.5
    sy = dpml + pad_air + thickness + pad_sub + dpml
    cell_size = mp.Vector3(period_x, sy, 0.0)

    # Place grating slab centered near y = 0: slab spans [-thickness/2, +thickness/2].
    y_slab_min = -0.5 * thickness
    y_slab_max = 0.5 * thickness
    y_bot = -0.5 * sy
    y_top = 0.5 * sy

    # Source in air (-y side), propagation along +y.
    y_src = y_slab_min - 1.5
    y_refl = y_slab_min - 0.8
    y_tran = y_slab_max + 1.0

    # Uniform frequency grid across [1/wl_max, 1/wl_min]
    f_min = 1.0 / wl_max
    f_max = 1.0 / wl_min
    fcen = 0.5 * (f_min + f_max)
    df = f_max - f_min
    # Use slightly wider source bandwidth so edge frequencies stay well-excited
    src_df = 1.25 * df

    sources = [
        mp.Source(
            mp.GaussianSource(frequency=fcen, fwidth=src_df),
            component=mp.Ez,
            center=mp.Vector3(0.0, y_src),
            size=mp.Vector3(period_x, 0.0),
        )
    ]

    pml_layers = [mp.PML(thickness=dpml, direction=mp.Y)]
    k_point = mp.Vector3(0.0, 0.0, 0.0)

    # 1. Reference empty-air simulation for incident flux normalization
    sim_ref = mp.Simulation(
        cell_size=cell_size,
        boundary_layers=pml_layers,
        geometry=[],
        sources=sources,
        resolution=resolution,
        k_point=k_point,
        ensure_periodicity=False,
    )
    refl_fr = mp.FluxRegion(
        center=mp.Vector3(0.0, y_refl),
        size=mp.Vector3(period_x, 0.0),
    )
    tran_fr = mp.FluxRegion(
        center=mp.Vector3(0.0, y_tran),
        size=mp.Vector3(period_x, 0.0),
    )
    refl_ref = sim_ref.add_flux(fcen, df, nfreq, refl_fr)
    tran_ref = sim_ref.add_flux(fcen, df, nfreq, tran_fr)

    sim_ref.run(
        until_after_sources=mp.stop_when_fields_decayed(
            20, mp.Ez, mp.Vector3(0.1 * period_x, y_tran), 1e-8
        )
    )
    inc_flux = np.asarray(mp.get_fluxes(tran_ref), dtype=np.float64)
    refl_data = sim_ref.get_flux_data(refl_ref)
    freqs = np.asarray(mp.get_flux_freqs(tran_ref), dtype=np.float64)

    # 2. Grating + semi-infinite SiO2 substrate simulation
    # Map x in [0, period_x) to [-period_x/2, +period_x/2)
    x1 = (x1_frac - 0.5) * period_x
    x2 = (x2_frac - 0.5) * period_x

    sub_height = y_top - y_slab_max
    sub_center_y = y_slab_max + 0.5 * sub_height

    geometry = [
        mp.Block(
            center=mp.Vector3(0.0, sub_center_y),
            size=mp.Vector3(mp.inf, sub_height, mp.inf),
            material=mp.Medium(index=n_sub),
        ),
        mp.Block(
            center=mp.Vector3(x1, 0.0),
            size=mp.Vector3(w1, thickness, mp.inf),
            material=mp.Medium(index=n_si),
        ),
        mp.Block(
            center=mp.Vector3(x2, 0.0),
            size=mp.Vector3(w2, thickness, mp.inf),
            material=mp.Medium(index=n_si),
        ),
    ]

    sim = mp.Simulation(
        cell_size=cell_size,
        boundary_layers=pml_layers,
        geometry=geometry,
        sources=sources,
        resolution=resolution,
        k_point=k_point,
        ensure_periodicity=False,
    )
    refl_mon = sim.add_flux(fcen, df, nfreq, refl_fr)
    tran_mon = sim.add_flux(fcen, df, nfreq, tran_fr)
    sim.load_minus_flux_data(refl_mon, refl_data)

    # Stop when fields in the grating/near-field decay, capped at max_until_after_sources
    probe_pt = mp.Vector3(0.15 * period_x, 0.0)
    decay_cond = mp.stop_when_fields_decayed(50, mp.Ez, probe_pt, decay_threshold)
    sim.run(until_after_sources=[decay_cond, max_until_after_sources])

    refl_flux = np.asarray(mp.get_fluxes(refl_mon), dtype=np.float64)
    tran_flux = np.asarray(mp.get_fluxes(tran_mon), dtype=np.float64)

    R = -refl_flux / inc_flux
    T = tran_flux / inc_flux
    wavelengths = 1.0 / freqs

    # Sort ascending by wavelength
    order = np.argsort(wavelengths)
    elapsed = time.perf_counter() - t_start

    return {
        "wavelengths": wavelengths[order].tolist(),
        "R": R[order].tolist(),
        "T": T[order].tolist(),
        "resolution": int(resolution),
        "w1": float(w1),
        "w2": float(w2),
        "elapsed_s": float(elapsed),
        "meep_time": float(sim.meep_time()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Meep 2D q-BIC grating benchmark.")
    parser.add_argument("--period", type=float, default=0.90)
    parser.add_argument("--thickness", type=float, default=0.25)
    parser.add_argument("--w1", type=float, default=0.30)
    parser.add_argument("--w2", type=float, default=0.24)
    parser.add_argument("--n-si", type=float, default=3.48)
    parser.add_argument("--n-sub", type=float, default=1.45)
    parser.add_argument("--wl-min", type=float, required=True)
    parser.add_argument("--wl-max", type=float, required=True)
    parser.add_argument("--nfreq", type=int, default=201)
    parser.add_argument("--resolution", type=int, default=80)
    parser.add_argument("--max-until", type=float, default=2000.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    mp.verbosity(0)
    res = run_meep_grating(
        period_x=args.period,
        thickness=args.thickness,
        w1=args.w1,
        w2=args.w2,
        n_si=args.n_si,
        n_sub=args.n_sub,
        wl_min=args.wl_min,
        wl_max=args.wl_max,
        nfreq=args.nfreq,
        resolution=args.resolution,
        max_until_after_sources=args.max_until,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"Meep done (w1={args.w1}, w2={args.w2}, res={args.resolution}) in {res['elapsed_s']:.2f}s "
        f"(meep_t={res['meep_time']:.1f}), max|R+T-1|={np.max(np.abs(np.array(res['R'])+np.array(res['T'])-1)):.4e}"
    )


if __name__ == "__main__":
    main()
