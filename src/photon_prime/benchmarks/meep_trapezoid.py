"""Independent 2D FDTD verification using continuous Meep Prism trapezoids."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import meep as mp
import numpy as np


def _make_trapezoid_prism(
    x_center: float,
    w_top: float,
    w_bot: float,
    y_slab_min: float,
    y_slab_max: float,
    n_si: float,
) -> mp.Prism:
    """Create a 2D-extruded Meep Prism for one slanted trapezoid centered at ``x_center``.

    Note coordinate convention: incident light comes from air (``-y``), enters top face
    at ``y_slab_min = -h/2``, and reaches the SiO2 substrate bottom face at ``y_slab_max = +h/2``.
    """
    # Straddle z=0 symmetrically (z in [-1, +1]) so Meep 2D subpixel smoothing
    # does not see the prism bottom cap sitting on the z=0 simulation plane.
    vertices = [
        mp.Vector3(x_center - 0.5 * w_top, y_slab_min, -1.0),
        mp.Vector3(x_center + 0.5 * w_top, y_slab_min, -1.0),
        mp.Vector3(x_center + 0.5 * w_bot, y_slab_max, -1.0),
        mp.Vector3(x_center - 0.5 * w_bot, y_slab_max, -1.0),
    ]
    return mp.Prism(
        vertices=vertices,
        height=2.0,
        axis=mp.Vector3(0.0, 0.0, 1.0),
        material=mp.Medium(index=n_si),
    )


def run_meep_trapezoid_grating(
    period_x: float,
    thickness: float,
    bars_top_bot: Sequence[tuple[float, float, float]],
    n_si: float,
    n_sub: float,
    wl_min: float,
    wl_max: float,
    nfreq: int,
    resolution: int,
    decay_threshold: float = 1e-7,
    max_until_after_sources: float = 2000.0,
) -> dict:
    """Run periodic 2D (x-y) TE (Ez) FDTD simulation for continuous slanted Si trapezoids.

    ``bars_top_bot`` specifies ``(x_center_in_0_to_Px, w_top, w_bot)`` per bar.
    Prisms are tiled at ``dx in (-period_x, 0, +period_x)`` with ``ensure_periodicity=False``
    so bars crossing unit-cell boundaries wrap seamlessly without Meep wrap artifacts.
    """
    t_start = time.perf_counter()

    dpml = 2.5
    pad_air = 2.5
    pad_sub = 2.5
    sy = dpml + pad_air + thickness + pad_sub + dpml
    cell_size = mp.Vector3(period_x, sy, 0.0)

    y_slab_min = -0.5 * thickness
    y_slab_max = 0.5 * thickness
    y_top = 0.5 * sy

    y_src = y_slab_min - 1.5
    y_refl = y_slab_min - 0.8
    y_tran = y_slab_max + 1.0

    f_min = 1.0 / wl_max
    f_max = 1.0 / wl_min
    fcen = 0.5 * (f_min + f_max)
    df = f_max - f_min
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

    # 1. Reference empty-air run
    sim_ref = mp.Simulation(
        cell_size=cell_size,
        boundary_layers=pml_layers,
        geometry=[],
        sources=sources,
        resolution=resolution,
        k_point=k_point,
        ensure_periodicity=False,
    )
    refl_fr = mp.FluxRegion(center=mp.Vector3(0.0, y_refl), size=mp.Vector3(period_x, 0.0))
    tran_fr = mp.FluxRegion(center=mp.Vector3(0.0, y_tran), size=mp.Vector3(period_x, 0.0))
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

    # 2. Substrate + replicated continuous trapezoids
    sub_height = y_top - y_slab_max
    sub_center_y = y_slab_max + 0.5 * sub_height
    geometry: list[mp.GeometricObject] = [
        mp.Block(
            center=mp.Vector3(0.0, sub_center_y),
            size=mp.Vector3(mp.inf, sub_height, mp.inf),
            material=mp.Medium(index=n_sub),
        )
    ]

    for xc_01, w_top, w_bot in bars_top_bot:
        if w_top <= 0.0 and w_bot <= 0.0:
            continue
        xc_centered = (xc_01 % period_x) - 0.5 * period_x
        for shift in (-period_x, 0.0, period_x):
            geometry.append(
                _make_trapezoid_prism(
                    x_center=xc_centered + shift,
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
        k_point=k_point,
        ensure_periodicity=False,
    )
    refl = sim.add_flux(fcen, df, nfreq, refl_fr)
    tran = sim.add_flux(fcen, df, nfreq, tran_fr)
    sim.load_minus_flux_data(refl, refl_data)

    probe_pt = mp.Vector3(0.25 * period_x, y_slab_max - 0.25 * thickness)
    sim.run(
        until_after_sources=mp.stop_when_fields_decayed(
            25, mp.Ez, probe_pt, decay_threshold
        )
    )
    if sim.meep_time() > max_until_after_sources:
        pass

    refl_flux = np.asarray(mp.get_fluxes(refl), dtype=np.float64)
    tran_flux = np.asarray(mp.get_fluxes(tran), dtype=np.float64)

    R = -refl_flux / inc_flux
    T = tran_flux / inc_flux
    wls = 1.0 / freqs

    order = np.argsort(wls)
    wls = wls[order]
    R = R[order]
    T = T[order]
    energy_error = float(np.max(np.abs(R + T - 1.0)))

    return {
        "wavelengths_um": wls.tolist(),
        "R": R.tolist(),
        "T": T.tolist(),
        "energy_error": energy_error,
        "runtime_sec": float(time.perf_counter() - t_start),
        "meep_time": float(sim.meep_time()),
        "resolution": int(resolution),
        "bars_top_bot": [list(map(float, b)) for b in bars_top_bot],
    }


def _compute_top_bot_widths(
    bars_nom: Sequence[tuple[float, float]],
    thickness: float,
    theta_sw_deg: float,
    cd_bias_um: float,
    anchor: str,
) -> list[tuple[float, float, float]]:
    cot_theta = (
        0.0
        if abs(theta_sw_deg - 90.0) < 1e-12
        else 1.0 / math.tan(math.radians(theta_sw_deg))
    )
    out: list[tuple[float, float, float]] = []
    for xc, w_nom in bars_nom:
        if anchor == "top":
            w_top = w_nom + cd_bias_um
            w_bot = w_top + 2.0 * thickness * cot_theta
        elif anchor == "mid":
            w_mid = w_nom + cd_bias_um
            w_top = w_mid - thickness * cot_theta
            w_bot = w_mid + thickness * cot_theta
        else:
            raise ValueError(f"Unsupported anchor={anchor!r}")
        out.append((float(xc), float(w_top), float(w_bot)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Meep Prism continuous trapezoid FDTD.")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--bars-json", type=Path, default=None, help="JSON list of [x_c, w_top, w_bot] or {bars: [[x_c, w_nom]]}")
    parser.add_argument("--period-x", type=float, default=0.90)
    parser.add_argument("--thickness", type=float, default=0.25)
    parser.add_argument("--w1", type=float, default=0.30)
    parser.add_argument("--w2", type=float, default=0.24)
    parser.add_argument("--theta-sw", type=float, default=80.0)
    parser.add_argument("--cd-bias", type=float, default=0.0)
    parser.add_argument("--anchor", type=str, default="top", choices=["top", "mid"])
    parser.add_argument("--n-si", type=float, default=3.48)
    parser.add_argument("--n-sub", type=float, default=1.45)
    parser.add_argument("--wl-min", type=float, default=1.29)
    parser.add_argument("--wl-max", type=float, default=1.36)
    parser.add_argument("--nfreq", type=int, default=141)
    parser.add_argument("--resolution", type=int, default=80)
    parser.add_argument("--decay-threshold", type=float, default=1e-7)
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
            bars_tb = [(float(item[0]), float(item[1]), float(item[2])) for item in raw]
    else:
        bars_nom = [(0.25 * args.period_x, args.w1), (0.75 * args.period_x, args.w2)]
        bars_tb = _compute_top_bot_widths(
            bars_nom, args.thickness, args.theta_sw, args.cd_bias, args.anchor
        )

    res = run_meep_trapezoid_grating(
        period_x=args.period_x,
        thickness=args.thickness,
        bars_top_bot=bars_tb,
        n_si=args.n_si,
        n_sub=args.n_sub,
        wl_min=args.wl_min,
        wl_max=args.wl_max,
        nfreq=args.nfreq,
        resolution=args.resolution,
        decay_threshold=args.decay_threshold,
    )
    res["theta_sw_deg"] = float(args.theta_sw)
    res["cd_bias_um"] = float(args.cd_bias)
    res["anchor"] = args.anchor
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2))
    print(
        f"Saved Meep trapezoid FDTD -> {args.out_json} | energy_err={res['energy_error']:.2e} | "
        f"runtime={res['runtime_sec']:.2f}s"
    )


if __name__ == "__main__":
    main()
