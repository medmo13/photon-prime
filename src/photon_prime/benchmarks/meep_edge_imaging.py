"""Independent 2D finite-aperture FDTD simulator for real-space optical edge detection."""

from __future__ import annotations

import argparse
import cmath
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    import meep as mp

ObjectType = Literal["amplitude_bar", "phase_cell"]
SimMode = Literal["air_ref", "sub_ref", "device"]


def _make_object_amp_func(
    object_type: ObjectType,
    half_w_um: float,
    edge_w_um: float,
    beam_w_um: float,
    phase_step_rad: float,
):
    """Return complex 2D Meep ``amp_func(Vector3)`` representing a real physical object."""

    def _amp_func(p: Any) -> complex:
        profile = 0.5 * (math.tanh((half_w_um - abs(p.x)) / edge_w_um) + 1.0)
        if object_type == "amplitude_bar":
            return complex(profile, 0.0)
        if object_type == "phase_cell":
            env = math.exp(-((p.x / beam_w_um) ** 6))
            return env * cmath.exp(1j * phase_step_rad * profile)
        raise ValueError(f"Unsupported object_type={object_type!r}")

    return _amp_func


def run_meep_edge_imaging(
    mode: SimMode = "device",
    object_type: ObjectType = "amplitude_bar",
    n_cells: int = 80,
    period_x: float = 0.965,
    thickness: float = 0.220,
    bars_top_bot: Sequence[tuple[float, float, float]] = ((0.4825, 0.272, 0.272),),
    n_si: float = 3.476,
    n_sub: float = 1.444,
    wl0_um: float = 1.550,
    resolution: int = 32,
    half_w_um: float = 18.0,
    edge_w_um: float = 0.8,
    beam_w_um: float = 28.0,
    phase_step_rad: float = 0.5 * math.pi,
    decay_threshold: float = 1e-6,
    max_until_after_sources: float = 500.0,
    fwidth_rel: float = 0.16,
    air_ref_npz: Path | None = None,
    save_nearfield: bool = False,
    out_npz: Path | None = None,
) -> dict[str, Any]:
    """Run narrowband finite-aperture 2D TE FDTD real-space imaging through a slanted metasurface."""
    import meep as mp

    from photon_prime.benchmarks.meep_trapezoid import _make_trapezoid_prism

    mp.verbosity(0)
    t_start = time.perf_counter()

    l_array = float(n_cells) * float(period_x)
    dpml = 1.8
    pad_x = 4.0
    pad_air = 2.4
    pad_sub = 2.4

    sx = l_array + 2.0 * (pad_x + dpml)
    sy = 2.0 * dpml + pad_air + thickness + pad_sub

    y_slab_min = -0.5 * thickness
    y_slab_max = 0.5 * thickness
    y_top = 0.5 * sy

    d_air = 1.5
    d_sub = 1.0
    y_src = y_slab_min - d_air
    y_refl = y_slab_min - 0.8
    y_tran = y_slab_max + d_sub
    x_mon = 0.5 * l_array + 2.0

    fcen = 1.0 / float(wl0_um)
    src_df = float(fwidth_rel) * fcen
    src_width = sx - 2.0 * dpml - 0.8

    amp_fn = _make_object_amp_func(
        object_type=object_type,
        half_w_um=float(half_w_um),
        edge_w_um=float(edge_w_um),
        beam_w_um=float(beam_w_um),
        phase_step_rad=float(phase_step_rad),
    )

    sources = [
        mp.Source(
            mp.GaussianSource(frequency=fcen, fwidth=src_df),
            component=mp.Ez,
            center=mp.Vector3(0.0, y_src),
            size=mp.Vector3(src_width, 0.0),
            amp_func=amp_fn,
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
    line_vol = mp.Volume(center=mp.Vector3(0.0, y_tran), size=mp.Vector3(2.0 * x_mon, 0.0))

    if mode != "air_ref" and air_ref_npz is not None:
        ref_d = np.load(air_ref_npz)
        inc_flux = float(ref_d["inc_flux"])
        refl_data = mp.simulation.FluxData(E=ref_d["refl_E"], H=ref_d["refl_H"])
    else:
        # 1. Empty-air closed-box reference run (also returns directly when mode == "air_ref")
        sim_ref = mp.Simulation(
            cell_size=cell_size,
            boundary_layers=pml_layers,
            geometry=[],
            sources=sources,
            resolution=resolution,
            ensure_periodicity=False,
        )
        refl_ref = sim_ref.add_flux(fcen, 0.0, 1, refl_fr)
        tran_ref = sim_ref.add_flux(fcen, 0.0, 1, tran_fr)
        left_ref = sim_ref.add_flux(fcen, 0.0, 1, left_fr)
        right_ref = sim_ref.add_flux(fcen, 0.0, 1, right_fr)
        dft_line_ref = sim_ref.add_dft_fields([mp.Ez], fcen, 0.0, 1, where=line_vol)

        sim_ref.run(
            until_after_sources=mp.stop_when_fields_decayed(
                20, mp.Ez, mp.Vector3(0.0, y_tran), 1e-6, sampling_interval=4
            )
        )
        inc_flux = float(
            mp.get_fluxes(tran_ref)[0]
            + mp.get_fluxes(left_ref)[0]
            + mp.get_fluxes(right_ref)[0]
        )
        refl_data = sim_ref.get_flux_data(refl_ref)

        if mode == "air_ref":
            ez_arr = np.asarray(sim_ref.get_dft_array(dft_line_ref, mp.Ez, 0))
            x_um = np.linspace(-x_mon, x_mon, len(ez_arr), dtype=np.float64)
            payload = {
                "mode": mode,
                "object_type": object_type,
                "n_cells": int(n_cells),
                "period_x_um": float(period_x),
                "thickness_um": float(thickness),
                "n_si": float(n_si),
                "n_sub": float(n_sub),
                "wl0_um": float(wl0_um),
                "resolution": int(resolution),
                "fwidth_rel": float(fwidth_rel),
                "prism_z_straddle": True,
                "half_w_um": float(half_w_um),
                "edge_w_um": float(edge_w_um),
                "beam_w_um": float(beam_w_um),
                "phase_step_rad": float(phase_step_rad),
                "d_air_um": float(d_air),
                "d_sub_um": float(d_sub),
                "d_tot_air_um": float(y_tran - y_src),
                "R": 0.0,
                "T": 1.0,
                "S_side": float((mp.get_fluxes(left_ref)[0] + mp.get_fluxes(right_ref)[0]) / inc_flux),
                "energy_error": 0.0,
                "inc_flux": inc_flux,
                "runtime_sec": float(time.perf_counter() - t_start),
                "meep_time": float(sim_ref.meep_time()),
            }
            if out_npz is not None:
                out_npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out_npz,
                    ez_real=np.real(ez_arr).astype(np.float64),
                    ez_imag=np.imag(ez_arr).astype(np.float64),
                    x_um=x_um,
                    d_air=np.float64(d_air),
                    d_sub=np.float64(d_sub),
                    d_tot_air=np.float64(y_tran - y_src),
                    thickness=np.float64(thickness),
                    n_sub=np.float64(n_sub),
                    wl0=np.float64(wl0_um),
                    half_w=np.float64(half_w_um),
                    edge_w=np.float64(edge_w_um),
                    beam_w=np.float64(beam_w_um),
                    phase_step=np.float64(phase_step_rad),
                    refl_E=refl_data.E,
                    refl_H=refl_data.H,
                    inc_flux=np.float64(inc_flux),
                )
                payload["npz_path"] = str(out_npz)
            return payload

    # 2. Semi-infinite SiO2 substrate (+ finite slanted-trapezoid Si array when mode == "device")
    sub_height = y_top - y_slab_max
    sub_center_y = y_slab_max + 0.5 * sub_height
    geometry: list[mp.GeometricObject] = [
        mp.Block(
            center=mp.Vector3(0.0, sub_center_y),
            size=mp.Vector3(mp.inf, sub_height, mp.inf),
            material=mp.Medium(index=n_sub),
        )
    ]

    if mode == "device":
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
    refl = sim.add_flux(fcen, 0.0, 1, refl_fr)
    tran = sim.add_flux(fcen, 0.0, 1, tran_fr)
    left = sim.add_flux(fcen, 0.0, 1, left_fr)
    right = sim.add_flux(fcen, 0.0, 1, right_fr)
    sim.load_minus_flux_data(refl, refl_data)

    dft_line = sim.add_dft_fields([mp.Ez], fcen, 0.0, 1, where=line_vol)
    nf_vol = None
    dft_nf = None
    if save_nearfield:
        nf_w = min(48.0, l_array)
        nf_vol = mp.Volume(center=mp.Vector3(0.0, 0.0), size=mp.Vector3(nf_w, 2.6))
        dft_nf = sim.add_dft_fields([mp.Ez], fcen, 0.0, 1, where=nf_vol)

    decayed_c = mp.stop_when_fields_decayed(
        20, mp.Ez, mp.Vector3(0.0, y_tran), decay_threshold, sampling_interval=4
    )
    decayed_e = mp.stop_when_fields_decayed(
        20, mp.Ez, mp.Vector3(float(half_w_um), 0.0), decay_threshold, sampling_interval=4
    )
    t_src_end = 10.0 / src_df  # Meep GaussianSource default cutoff=5.0 => duration = 2*cutoff/fwidth
    t_cap = t_src_end + float(max_until_after_sources)

    def _stop(s: mp.Simulation) -> bool:
        c_ok = bool(decayed_c(s))
        e_ok = bool(decayed_e(s))
        return bool((c_ok and e_ok) or float(s.meep_time()) >= t_cap)

    sim.run(until_after_sources=_stop)

    R = float(-mp.get_fluxes(refl)[0] / inc_flux)
    T = float(mp.get_fluxes(tran)[0] / inc_flux)
    S_side = float((mp.get_fluxes(left)[0] + mp.get_fluxes(right)[0]) / inc_flux)
    energy_error = float(abs(R + T + S_side - 1.0))

    ez_arr = np.asarray(sim.get_dft_array(dft_line, mp.Ez, 0))
    x_um = np.linspace(-x_mon, x_mon, len(ez_arr), dtype=np.float64)

    extra_arrays: dict[str, Any] = {}
    if dft_nf is not None and nf_vol is not None:
        nf_ez = np.asarray(sim.get_dft_array(dft_nf, mp.Ez, 0))
        nf_eps = np.asarray(sim.get_array(vol=nf_vol, component=mp.Dielectric), dtype=np.float32)
        extra_arrays["nf_ez_abs"] = np.abs(nf_ez).astype(np.float32)
        extra_arrays["nf_eps"] = nf_eps
        extra_arrays["nf_x_extent"] = np.array([-0.5 * nf_vol.size.x, 0.5 * nf_vol.size.x], dtype=np.float32)
        extra_arrays["nf_y_extent"] = np.array([-0.5 * nf_vol.size.y, 0.5 * nf_vol.size.y], dtype=np.float32)

    if out_npz is not None:
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_npz,
            ez_real=np.real(ez_arr).astype(np.float64),
            ez_imag=np.imag(ez_arr).astype(np.float64),
            x_um=x_um,
            d_air=np.float64(d_air),
            d_sub=np.float64(d_sub),
            d_tot_air=np.float64(y_tran - y_src),
            thickness=np.float64(thickness),
            n_sub=np.float64(n_sub),
            wl0=np.float64(wl0_um),
            half_w=np.float64(half_w_um),
            edge_w=np.float64(edge_w_um),
            beam_w=np.float64(beam_w_um),
            phase_step=np.float64(phase_step_rad),
            is_sub_ref=np.bool_(mode == "sub_ref"),
            **extra_arrays,
        )

    payload = {
        "mode": mode,
        "object_type": object_type,
        "n_cells": int(n_cells),
        "aperture_um": l_array,
        "period_x_um": float(period_x),
        "thickness_um": float(thickness),
        "n_si": float(n_si),
        "n_sub": float(n_sub),
        "wl0_um": float(wl0_um),
        "resolution": int(resolution),
        "fwidth_rel": float(fwidth_rel),
        "prism_z_straddle": True,
        "half_w_um": float(half_w_um),
        "edge_w_um": float(edge_w_um),
        "beam_w_um": float(beam_w_um),
        "phase_step_rad": float(phase_step_rad),
        "d_air_um": float(d_air),
        "d_sub_um": float(d_sub),
        "d_tot_air_um": float(y_tran - y_src),
        "R": R,
        "T": T,
        "S_side": S_side,
        "energy_error": energy_error,
        "inc_flux": inc_flux,
        "runtime_sec": float(time.perf_counter() - t_start),
        "meep_time": float(sim.meep_time()),
        "bars_top_bot": [list(map(float, b)) for b in bars_top_bot] if mode == "device" else [],
    }
    if out_npz is not None:
        payload["npz_path"] = str(out_npz)
    return payload


def reconstruct_fdtd_image(
    dev_npz_path: Path,
    air_npz_path: Path,
    na_max: float = 0.140,
    n_air: float = 1.000,
    norm_half_width_um: float = 6.0,
) -> dict[str, Any]:
    """Refocus DFT line monitors back to object plane, enforce NA pupil, and power-normalize."""
    dev = np.load(dev_npz_path)
    air = np.load(air_npz_path)

    x_um = np.asarray(dev["x_um"], dtype=np.float64)
    ez_dev = np.asarray(dev["ez_real"], dtype=np.float64) + 1j * np.asarray(dev["ez_imag"], dtype=np.float64)
    ez_air = np.asarray(air["ez_real"], dtype=np.float64) + 1j * np.asarray(air["ez_imag"], dtype=np.float64)
    if ez_dev.shape != ez_air.shape:
        raise ValueError(f"Mismatched monitor shapes: dev={ez_dev.shape}, air={ez_air.shape}")

    dx = float(x_um[1] - x_um[0])
    wl0 = float(dev["wl0"])
    n_sub = float(dev["n_sub"])
    d_air = float(dev["d_air"])
    d_sub = float(dev["d_sub"])
    # sub_ref has SiO2 starting at y_slab_max = +h/2 (thickness extra in air); device has SiO2 after slab
    is_sub_ref = bool(dev["is_sub_ref"]) if "is_sub_ref" in dev.files else False
    d_air_eff = d_air + (float(dev["thickness"]) if is_sub_ref else 0.0)
    d_tot_air = float(air["d_tot_air"])

    k0 = (2.0 * math.pi) / wl0
    kx = 2.0 * math.pi * np.fft.fftfreq(len(x_um), d=dx)
    na_x = kx / k0
    pupil = np.abs(na_x) <= float(na_max)

    ky_air = np.sqrt(np.maximum((k0 * n_air) ** 2 - kx**2, 0.0))
    ky_sub = np.sqrt(np.maximum((k0 * n_sub) ** 2 - kx**2, 0.0))

    # Verified Meep DFT convention (sgn = -1): forward +y wave has exp(+1j*ky*d), backprop uses exp(-1j*ky*d)
    f_air = np.fft.fft(ez_air)
    e_in_rec = np.fft.ifft(f_air * np.exp(-1j * ky_air * d_tot_air) * pupil)

    norm_mask = np.abs(x_um) <= float(norm_half_width_um)
    e0 = float(np.sqrt(np.mean(np.abs(e_in_rec[norm_mask]) ** 2)))

    f_dev = np.fft.fft(ez_dev)
    imp = np.sqrt(ky_sub / np.maximum(ky_air, 1e-12))
    e_out_rec = np.fft.ifft(
        f_dev * np.exp(-1j * (ky_air * d_air_eff + ky_sub * d_sub)) * imp * pupil
    )
    i_fdtd = (np.abs(e_out_rec) ** 2) / max(e0**2, 1e-24)

    return {
        "x_um": x_um,
        "na_x": na_x,
        "pupil": pupil,
        "e_in_rec": e_in_rec / max(e0, 1e-12),
        "e_out_rec": e_out_rec / max(e0, 1e-12),
        "i_fdtd": i_fdtd,
        "e0": e0,
        "wl0_um": wl0,
        "na_max": float(na_max),
    }


def apply_bloch_rcwa_to_field(
    x_um: np.ndarray,
    e_in: np.ndarray,
    sin_thetas: np.ndarray,
    t0_complex: np.ndarray,
    wl0_um: float = 1.550,
    na_max: float = 0.140,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate reconstructed incident field through Bloch-RCWA transfer function ``t0(|NA|)``."""
    dx = float(x_um[1] - x_um[0])
    na_x = (wl0_um) * np.fft.fftfreq(len(x_um), d=dx)
    abs_na = np.abs(na_x)
    h_re = np.interp(np.minimum(abs_na, sin_thetas[-1]), sin_thetas, np.real(t0_complex))
    h_im = np.interp(np.minimum(abs_na, sin_thetas[-1]), sin_thetas, np.imag(t0_complex))
    h_full = np.where(abs_na <= na_max, h_re + 1j * h_im, 0.0 + 0.0j)
    e_rcwa = np.fft.ifft(np.fft.fft(e_in) * h_full)
    return e_rcwa, np.abs(e_rcwa) ** 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2D finite-aperture Meep optical edge-detection FDTD.")
    parser.add_argument("--mode", type=str, default="device", choices=["air_ref", "sub_ref", "device"])
    parser.add_argument("--object-type", type=str, default="amplitude_bar", choices=["amplitude_bar", "phase_cell"])
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--n-cells", type=int, default=80)
    parser.add_argument("--period-x", type=float, default=0.965)
    parser.add_argument("--thickness", type=float, default=0.220)
    parser.add_argument("--bars-json", type=Path, default=None)
    parser.add_argument("--theta-sw", type=float, default=90.0)
    parser.add_argument("--cd-bias", type=float, default=0.0)
    parser.add_argument("--anchor", type=str, default="top", choices=["top", "mid"])
    parser.add_argument("--n-si", type=float, default=3.476)
    parser.add_argument("--n-sub", type=float, default=1.444)
    parser.add_argument("--wl0", type=float, default=1.550)
    parser.add_argument("--resolution", type=int, default=32)
    parser.add_argument("--half-w", type=float, default=18.0)
    parser.add_argument("--edge-w", type=float, default=0.8)
    parser.add_argument("--beam-w", type=float, default=28.0)
    parser.add_argument("--phase-step", type=float, default=0.5 * math.pi)
    parser.add_argument("--decay-threshold", type=float, default=1e-6)
    parser.add_argument("--max-after", type=float, default=500.0)
    parser.add_argument("--fwidth-rel", type=float, default=0.16)
    parser.add_argument("--air-ref-npz", type=Path, default=None)
    parser.add_argument("--save-nearfield", action="store_true")
    args = parser.parse_args()

    bars_tb: list[tuple[float, float, float]] = []
    if args.mode == "device":
        from photon_prime.benchmarks.meep_trapezoid import _compute_top_bot_widths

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
                bars_nom = [(float(item[0]), float(item[1])) for item in raw]
                bars_tb = _compute_top_bot_widths(
                    bars_nom, args.thickness, args.theta_sw, args.cd_bias, args.anchor
                )
        else:
            bars_nom = [(0.5 * args.period_x, 0.272)]
            bars_tb = _compute_top_bot_widths(
                bars_nom, args.thickness, args.theta_sw, args.cd_bias, args.anchor
            )

    res = run_meep_edge_imaging(
        mode=args.mode,  # type: ignore[arg-type]
        object_type=args.object_type,  # type: ignore[arg-type]
        n_cells=args.n_cells,
        period_x=args.period_x,
        thickness=args.thickness,
        bars_top_bot=bars_tb,
        n_si=args.n_si,
        n_sub=args.n_sub,
        wl0_um=args.wl0,
        resolution=args.resolution,
        half_w_um=args.half_w,
        edge_w_um=args.edge_w,
        beam_w_um=args.beam_w,
        phase_step_rad=args.phase_step,
        decay_threshold=args.decay_threshold,
        max_until_after_sources=args.max_after,
        fwidth_rel=args.fwidth_rel,
        air_ref_npz=args.air_ref_npz,
        save_nearfield=args.save_nearfield,
        out_npz=args.out_npz,
    )

    res["theta_sw_deg"] = float(args.theta_sw)
    res["cd_bias_um"] = float(args.cd_bias)
    res["anchor"] = args.anchor
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2))
    print(
        f"Saved edge FDTD ({args.mode}, {args.object_type}, N={args.n_cells}, sw={args.theta_sw:.1f}deg) "
        f"-> {args.out_json.name} | R={res['R']:.4f} T={res['T']:.4f} E_err={res['energy_error']:.2e} | "
        f"t={res['runtime_sec']:.1f}s"
    )


if __name__ == "__main__":
    main()
