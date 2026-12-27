"""Foundry GDSII export and automated DRC verification using gdstk."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import gdstk


def _sanitize_cell_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name).upper()


def _snap_val(val: float, grid_um: float) -> float:
    return round(float(val) / grid_um) * grid_um


def _make_l_fiducial(cx: float, cy: float, sx: float, sy: float, arm: float = 6.0, width: float = 1.5, layer: int = 10) -> list[gdstk.Polygon]:
    """Create an L-shaped alignment mark pointing in signs ``(sx, sy)``."""
    x_a, x_b = (cx, cx + sx * arm)
    y_a, y_b = (cy, cy + sy * arm)
    p1 = gdstk.rectangle(
        (min(x_a, x_b) - (0.5 * width if sx < 0 else 0.0), cy - 0.5 * width),
        (max(x_a, x_b) + (0.5 * width if sx > 0 else 0.0), cy + 0.5 * width),
        layer=layer,
        datatype=0,
    )
    p2 = gdstk.rectangle(
        (cx - 0.5 * width, min(y_a, y_b) - (0.5 * width if sy < 0 else 0.0)),
        (cx + 0.5 * width, max(y_a, y_b) + (0.5 * width if sy > 0 else 0.0)),
        layer=layer,
        datatype=0,
    )
    return [p1, p2]


def export_metasurface_gds(
    designs: dict[str, dict[str, Any]],
    out_gds: Path,
    out_report_json: Path,
    n_cells: int = 50,
    ridge_length_um: float = 45.0,
    period_x: float = 0.90,
    min_feature_nm: float = 60.0,
    grid_nm: float = 1.0,
) -> dict[str, Any]:
    """Export multi-design GDSII layout with 50-cell arrays, fiducials, and read-back DRC."""
    grid_um = float(grid_nm) * 1e-3
    l_array = float(n_cells) * float(period_x)
    half_len = 0.5 * float(ridge_length_um)
    half_arr = 0.5 * l_array

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    die_cell = lib.new_cell("DIE_PHOTON_PRIME")

    nominal_edges: dict[str, list[tuple[float, float]]] = {}
    snapped_bars_map: dict[str, list[tuple[float, float]]] = {}
    cell_to_design: dict[str, str] = {}

    design_names = list(designs.keys())
    pitch_die = 120.0
    x_offsets = [
        (i - 0.5 * (len(design_names) - 1)) * pitch_die for i in range(len(design_names))
    ]

    for idx_d, name in enumerate(design_names):
        spec_d = designs[name]
        bars_raw = spec_d["bars"]
        safe_name = _sanitize_cell_name(name)
        unit_name = f"UNIT_{safe_name}"
        arr_name = f"ARRAY_{n_cells}CELL_{safe_name}"
        cell_to_design[arr_name] = name

        unit_cell = lib.new_cell(unit_name)
        edges_nom: list[tuple[float, float]] = []
        bars_snap: list[tuple[float, float]] = []

        for xc, w in bars_raw:
            x0_nom = float(xc) - 0.5 * float(w)
            x1_nom = float(xc) + 0.5 * float(w)
            edges_nom.append((x0_nom, x1_nom))
            x0_s = _snap_val(x0_nom, grid_um)
            x1_s = _snap_val(x1_nom, grid_um)
            bars_snap.append((0.5 * (x0_s + x1_s), x1_s - x0_s))
            unit_cell.add(
                gdstk.rectangle(
                    (x0_s, -half_len),
                    (x1_s, half_len),
                    layer=1,
                    datatype=0,
                )
            )

        edges_nom.sort(key=lambda e: e[0])
        bars_snap.sort(key=lambda b: b[0])
        # Unit cell bounding box marker on layer 2/0
        unit_cell.add(
            gdstk.rectangle((0.0, -half_len), (period_x, half_len), layer=2, datatype=0)
        )
        nominal_edges[name] = edges_nom
        snapped_bars_map[name] = bars_snap

        arr_cell = lib.new_cell(arr_name)
        ref = gdstk.Reference(
            unit_cell,
            origin=(-half_arr, 0.0),
            columns=n_cells,
            rows=1,
            spacing=(period_x, 0.0),
        )
        arr_cell.add(ref)

        # Active aperture outline on layer 2/0 (45 x 45 um)
        frame_pad = 0.5
        arr_cell.add(
            gdstk.FlexPath(
                [
                    (-half_arr - frame_pad, -half_len - frame_pad),
                    (half_arr + frame_pad, -half_len - frame_pad),
                    (half_arr + frame_pad, half_len + frame_pad),
                    (-half_arr - frame_pad, half_len + frame_pad),
                ],
                0.3,
                layer=2,
                datatype=0,
            )
        )

        # 10 um guard frame + alignment fiducials on layer 10/0
        g_half = max(half_arr, half_len) + 10.0
        g_w = 1.5
        arr_cell.add(gdstk.rectangle((-g_half - g_w, -g_half - g_w), (g_half + g_w, -g_half), layer=10, datatype=0))
        arr_cell.add(gdstk.rectangle((-g_half - g_w, g_half), (g_half + g_w, g_half + g_w), layer=10, datatype=0))
        arr_cell.add(gdstk.rectangle((-g_half - g_w, -g_half), (-g_half, g_half), layer=10, datatype=0))
        arr_cell.add(gdstk.rectangle((g_half, -g_half), (g_half + g_w, g_half), layer=10, datatype=0))

        fid_off = g_half + 5.5
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for poly in _make_l_fiducial(sx * fid_off, sy * fid_off, -sx, -sy, arm=6.0, width=1.5, layer=10):
                    arr_cell.add(poly)

        # Label on layer 20/0
        for poly in gdstk.text(f"PP_{safe_name}", 3.0, (-half_arr, half_len + 3.0), layer=20, datatype=0):
            arr_cell.add(poly)

        die_cell.add(gdstk.Reference(arr_cell, origin=(x_offsets[idx_d], 0.0)))

    # Die frame label
    for poly in gdstk.text("PHOTON_PRIME_DIE", 5.0, (-45.0, 48.0), layer=20, datatype=0):
        die_cell.add(poly)

    out_gds.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(out_gds))

    report = verify_gds_drc(
        gds_path=out_gds,
        expected_n_cells=n_cells,
        min_feature_nm=min_feature_nm,
        period_x=period_x,
        nominal_edges=nominal_edges,
        snapped_bars_map=snapped_bars_map,
        cell_to_design=cell_to_design,
    )
    report["gds_path"] = str(out_gds)
    report["gds_size_bytes"] = int(out_gds.stat().st_size)
    report["die_cell"] = "DIE_PHOTON_PRIME"
    report["die_pitch_um"] = pitch_die

    out_report_json.parent.mkdir(parents=True, exist_ok=True)
    out_report_json.write_text(json.dumps(report, indent=2))
    return report


def verify_gds_drc(
    gds_path: Path,
    expected_n_cells: int,
    min_feature_nm: float = 60.0,
    period_x: float = 0.90,
    nominal_edges: dict[str, list[tuple[float, float]]] | None = None,
    snapped_bars_map: dict[str, list[tuple[float, float]]] | None = None,
    cell_to_design: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Read back a GDSII file with gdstk and execute automated geometric DRC checks."""
    lib_in = gdstk.read_gds(str(gds_path))
    cells_by_name = {c.name: c for c in lib_in.cells}
    arr_cells = sorted([name for name in cells_by_name if name.startswith(f"ARRAY_{expected_n_cells}CELL_")])

    per_design: dict[str, Any] = {}
    all_pass = len(arr_cells) > 0

    for cname in arr_cells:
        cell = cells_by_name[cname]
        polys = cell.get_polygons(apply_repetitions=True, include_paths=True, layer=1, datatype=0)
        poly_count = len(polys)
        sum_area = float(sum(p.area() for p in polys))
        merged = gdstk.boolean(polys, [], "or", precision=1e-4, layer=1, datatype=0)
        union_area = float(sum(p.area() for p in merged))
        overlap_area = abs(sum_area - union_area)

        intervals: list[tuple[float, float]] = []
        y_bounds: list[tuple[float, float]] = []
        for p in polys:
            bb = p.bounding_box()
            intervals.append((float(bb[0][0]), float(bb[1][0])))
            y_bounds.append((float(bb[0][1]), float(bb[1][1])))
        intervals.sort(key=lambda iv: iv[0])

        widths_nm = [(hi - lo) * 1e3 for lo, hi in intervals]
        gaps_nm = [(intervals[i + 1][0] - intervals[i][1]) * 1e3 for i in range(len(intervals) - 1)]
        min_bar_nm = float(min(widths_nm)) if widths_nm else 0.0
        min_gap_nm = float(min(gaps_nm)) if gaps_nm else 0.0

        dname = cell_to_design.get(cname, cname) if cell_to_design else cname
        max_snap_err_nm = 0.0
        if nominal_edges and dname in nominal_edges:
            edges_sorted = sorted(nominal_edges[dname], key=lambda e: e[0])
            n_bars_cell = len(edges_sorted)
            l_array = expected_n_cells * period_x
            expected_count = expected_n_cells * n_bars_cell
            errs: list[float] = []
            for m in range(expected_n_cells):
                x0 = -0.5 * l_array + m * period_x
                for j, (el, er) in enumerate(edges_sorted):
                    idx = m * n_bars_cell + j
                    if idx < len(intervals):
                        sl, sr = intervals[idx]
                        errs.append(abs(sl - (x0 + el)) * 1e3)
                        errs.append(abs(sr - (x0 + er)) * 1e3)
            max_snap_err_nm = float(max(errs)) if errs else 0.0
        else:
            expected_count = 2 * expected_n_cells

        passed = (
            poly_count == expected_count
            and overlap_area < 1e-6
            and min_bar_nm >= min_feature_nm
            and min_gap_nm >= min_feature_nm
            and max_snap_err_nm <= 0.5001
        )
        all_pass = all_pass and passed

        # Extract central 4 periods and guard/fiducial boxes for plotting
        center_iv = [(lo, hi) for lo, hi in intervals if abs(0.5 * (lo + hi)) <= 2.0 * period_x]
        guard_polys = cell.get_polygons(apply_repetitions=True, include_paths=True, layer=10, datatype=0)
        guard_boxes = [[float(p.bounding_box()[0][0]), float(p.bounding_box()[0][1]),
                        float(p.bounding_box()[1][0]), float(p.bounding_box()[1][1])] for p in guard_polys]

        x_lo_all = min(iv[0] for iv in intervals) if intervals else 0.0
        x_hi_all = max(iv[1] for iv in intervals) if intervals else 0.0
        y_lo_all = min(yb[0] for yb in y_bounds) if y_bounds else 0.0
        y_hi_all = max(yb[1] for yb in y_bounds) if y_bounds else 0.0

        assert dname is not None
        per_design[dname] = {
            "cell_name": cname,
            "polygon_count": int(poly_count),
            "expected_polygon_count": int(expected_count),
            "sum_area_um2": sum_area,
            "union_area_um2": union_area,
            "overlap_area_um2": overlap_area,
            "min_bar_nm": min_bar_nm,
            "min_gap_nm": min_gap_nm,
            "max_snap_err_nm": max_snap_err_nm,
            "active_bbox_um": [x_lo_all, y_lo_all, x_hi_all, y_hi_all],
            "drc_pass": bool(passed),
            "snapped_bars": [list(map(float, b)) for b in snapped_bars_map[dname]] if snapped_bars_map and dname in snapped_bars_map else [],
            "center_4period_intervals": [list(iv) for iv in center_iv],
            "all_intervals_um": [list(iv) for iv in intervals],
            "guard_and_fiducials_um": guard_boxes,
        }

    return {
        "drc_pass": bool(all_pass),
        "expected_n_cells": int(expected_n_cells),
        "min_feature_rule_nm": float(min_feature_nm),
        "designs": per_design,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export foundry GDSII chip layout and run DRC.")
    parser.add_argument("--designs-json", type=Path, required=True)
    parser.add_argument("--out-gds", type=Path, required=True)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--n-cells", type=int, default=50)
    parser.add_argument("--ridge-length-um", type=float, default=45.0)
    parser.add_argument("--period-x", type=float, default=0.90)
    parser.add_argument("--min-feature-nm", type=float, default=60.0)
    args = parser.parse_args()

    designs = json.loads(args.designs_json.read_text())
    report = export_metasurface_gds(
        designs=designs,
        out_gds=args.out_gds,
        out_report_json=args.out_report,
        n_cells=args.n_cells,
        ridge_length_um=args.ridge_length_um,
        period_x=args.period_x,
        min_feature_nm=args.min_feature_nm,
    )
    print(
        f"Exported GDSII -> {args.out_gds} ({report['gds_size_bytes']} bytes) | "
        f"DRC PASS={report['drc_pass']}"
    )


if __name__ == "__main__":
    main()
