"""Experiment 02: Empirical benchmark of Triton Tensor-Core Ozaki & Mode-Free RCWA on RTX A500."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Callable, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from photon_prime.gpu.rcwa_torch_gpu import (
    PrecisionMode,
    make_synthetic_2d_rcwa_inputs,
    solve_eig_baseline,
    solve_rcwa_synthetic_2d_scale,
    solve_spectrum_torch_dimer,
    transmittance_torch_dimer,
)
from photon_prime.gpu.triton_ozaki import ozaki_cmatmul


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _sync_bench(fn: Callable[[], object], use_cuda: bool, warmup: int = 1, reps: int = 3) -> float:
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def run_panel_a_zgemm() -> Dict[str, object]:
    print("\n[Panel A] Batched ZGEMM Throughput (B=16, N=64..512)")
    B = 16
    dims = [64, 128, 256, 384, 512]
    variants = [
        "cpu_f64",
        "gpu_f64",
        "gpu_f32",
        "ozaki_int8_S7",
        "ozaki_int8_S8",
        "ozaki_fp16_S7",
        "ozaki_fp16_S8",
    ]
    out: Dict[str, object] = {"B": B, "N": dims, "results": {v: [] for v in variants}}

    torch.manual_seed(10)
    for N in dims:
        reps = 5 if N <= 256 else 3
        flops = 8.0 * B * (N**3)
        a_cpu = torch.randn((B, N, N), dtype=torch.float64) + 1j * torch.randn((B, N, N), dtype=torch.float64)
        b_cpu = torch.randn((B, N, N), dtype=torch.float64) + 1j * torch.randn((B, N, N), dtype=torch.float64)
        a_gpu = a_cpu.cuda()
        b_gpu = b_cpu.cuda()
        a_g32 = a_gpu.to(torch.complex64)
        b_g32 = b_gpu.to(torch.complex64)

        timings = {
            "cpu_f64": _sync_bench(lambda: torch.matmul(a_cpu, b_cpu), use_cuda=False, reps=reps),
            "gpu_f64": _sync_bench(lambda: torch.matmul(a_gpu, b_gpu), use_cuda=True, reps=reps),
            "gpu_f32": _sync_bench(lambda: torch.matmul(a_g32, b_g32), use_cuda=True, reps=reps),
            "ozaki_int8_S7": _sync_bench(
                lambda: ozaki_cmatmul(a_gpu, b_gpu, num_slices=7, slice_dtype="int8"),
                use_cuda=True,
                reps=reps,
            ),
            "ozaki_int8_S8": _sync_bench(
                lambda: ozaki_cmatmul(a_gpu, b_gpu, num_slices=8, slice_dtype="int8"),
                use_cuda=True,
                reps=reps,
            ),
            "ozaki_fp16_S7": _sync_bench(
                lambda: ozaki_cmatmul(a_gpu, b_gpu, num_slices=7, slice_dtype="fp16"),
                use_cuda=True,
                reps=reps,
            ),
            "ozaki_fp16_S8": _sync_bench(
                lambda: ozaki_cmatmul(a_gpu, b_gpu, num_slices=8, slice_dtype="fp16"),
                use_cuda=True,
                reps=reps,
            ),
        }
        line = f"  N={N:3d}: "
        for v in variants:
            dt = timings[v]
            tflops = (flops / dt) / 1e12
            out["results"][v].append({"ms": dt * 1e3, "tflops": tflops})
            line += f"{v}={tflops:.3f} TF/s ({dt*1e3:.1f}ms) | "
        print(line.rstrip(" | "))
        del a_cpu, b_cpu, a_gpu, b_gpu, a_g32, b_g32
        _clear_cuda()
    return out


def run_panel_b_qbic_accuracy() -> Dict[str, object]:
    print("\n[Panel B] High-Q q-BIC Accuracy & Wirtinger Gradients (Q = 334 -> 48,196)")
    exp01_path = RESULTS_DIR / "exp01_metrics.json"
    exp01 = json.loads(exp01_path.read_text())
    regimes = exp01["q_scaling"]

    configs = [
        ("gpu_f32", "gpu_f32", 8),
        ("ozaki_int8_S7", "gpu_ozaki_int8", 7),
        ("ozaki_int8_S8", "gpu_ozaki_int8", 8),
        ("ozaki_fp16_S8", "gpu_ozaki_fp16", 8),
        ("gpu_f64", "gpu_f64", 8),
    ]
    out: Dict[str, object] = {"regimes": [], "configs": [c[0] for c in configs]}

    for reg in regimes:
        delta = float(reg["delta_um"])
        w1 = 0.27 + 0.5 * delta
        w2 = 0.27 - 0.5 * delta
        lam0 = float(reg["lambda0_um"])
        fwhm = float(reg["fwhm_um"])
        Q_val = float(reg["Q"])
        span = 5.0 * fwhm
        wls = np.linspace(lam0 - 0.5 * span, lam0 + 0.5 * span, 25)

        w1c = torch.tensor(w1, dtype=torch.float64, requires_grad=True)
        w2c = torch.tensor(w2, dtype=torch.float64, requires_grad=True)
        _, Tc = transmittance_torch_dimer(wls, w1c, w2c, mode="cpu_f64", max_order=24)
        Tc.mean().backward()
        T_ref = Tc.detach().numpy()
        g_ref = np.array([w1c.grad.item(), w2c.grad.item()], dtype=np.float64)

        reg_entry: Dict[str, object] = {
            "delta_um": delta,
            "Q": Q_val,
            "lambda0_um": lam0,
            "metrics": {},
        }
        line = f"  Q={Q_val:8.1f} (d={delta*1e3:4.1f}nm): "
        for label, mode, S in configs:
            dtype = torch.float32 if mode == "gpu_f32" else torch.float64
            w1g = torch.tensor(w1, dtype=dtype, device="cuda", requires_grad=True)
            w2g = torch.tensor(w2, dtype=dtype, device="cuda", requires_grad=True)
            _, Tg = transmittance_torch_dimer(
                wls, w1g, w2g, mode=mode, max_order=24, num_slices=S
            )
            Tg.mean().backward()
            T_m = Tg.detach().cpu().numpy()
            g_m = np.array([float(w1g.grad.item()), float(w2g.grad.item())], dtype=np.float64)

            fwd_err = float(np.max(np.abs(T_m - T_ref)))
            grad_rel = float(np.linalg.norm(g_m - g_ref) / max(np.linalg.norm(g_ref), 1e-30))
            reg_entry["metrics"][label] = {"fwd_max_abs": fwd_err, "grad_rel": grad_rel}
            line += f"{label}:({fwd_err:.1e},{grad_rel:.1e}) "
        print(line)
        out["regimes"].append(reg_entry)
        _clear_cuda()
    return out


def run_panel_c_end_to_end_rcwa() -> Dict[str, object]:
    print("\n[Panel C] End-to-End Batched Mode-Free RCWA vs Eigensolvers (B=16, N=49..384)")
    B = 16
    dims = [49, 128, 256, 384]
    mf_configs: List[tuple[str, PrecisionMode, int]] = [
        ("cpu_f64", "cpu_f64", 8),
        ("gpu_f64", "gpu_f64", 8),
        ("gpu_f32", "gpu_f32", 8),
        ("ozaki_int8_S7", "gpu_ozaki_int8", 7),
        ("ozaki_int8_S8", "gpu_ozaki_int8", 8),
        ("ozaki_fp16_S8", "gpu_ozaki_fp16", 8),
    ]
    eig_configs = ["cpu_f64_eig", "gpu_f64_eig", "gpu_f64_eigh"]
    out: Dict[str, object] = {
        "B": B,
        "N": dims,
        "results": {name: [] for name, _, _ in mf_configs},
    }
    for ec in eig_configs:
        out["results"][ec] = []

    for N in dims:
        reps = 3 if N <= 256 else 1
        with torch.no_grad():
            print(f"  N={N:3d} (B={B}, 2^7=128 slices):")
            for label, mode, S in mf_configs:
                _clear_cuda()
                if mode == "cpu_f64":
                    dev, rdt, cdt = torch.device("cpu"), torch.float64, torch.complex128
                elif mode == "gpu_f32":
                    dev, rdt, cdt = torch.device("cuda"), torch.float32, torch.complex64
                else:
                    dev, rdt, cdt = torch.device("cuda"), torch.float64, torch.complex128
                A_in, kx_in, k0_in, n_dbl = make_synthetic_2d_rcwa_inputs(B, N, dev, rdt, cdt)
                dt = _sync_bench(
                    lambda: solve_rcwa_synthetic_2d_scale(
                        A_in, kx_in, k0_in, n_dbl, mode=mode, num_slices=S
                    ),
                    use_cuda=(mode != "cpu_f64"),
                    warmup=1,
                    reps=reps,
                )
                ms_per_wl = (dt * 1e3) / B
                out["results"][label].append({"total_ms": dt * 1e3, "ms_per_wl": ms_per_wl})
                print(f"    {label:16s}: {ms_per_wl:7.3f} ms/wl ({dt*1e3:7.1f} ms batch)")
                del A_in, kx_in, k0_in
                _clear_cuda()

            A_cpu, _, _, _ = make_synthetic_2d_rcwa_inputs(
                B, N, torch.device("cpu"), torch.float64, torch.complex128
            )
            dt_ceig = _sync_bench(
                lambda: solve_eig_baseline(A_cpu, hermitian=False), use_cuda=False, warmup=1, reps=reps
            )
            del A_cpu

            A_gpu64, _, _, _ = make_synthetic_2d_rcwa_inputs(
                B, N, torch.device("cuda"), torch.float64, torch.complex128
            )
            dt_geig = _sync_bench(
                lambda: solve_eig_baseline(A_gpu64, hermitian=False), use_cuda=True, warmup=1, reps=reps
            )
            dt_geigh = _sync_bench(
                lambda: solve_eig_baseline(A_gpu64, hermitian=True), use_cuda=True, warmup=1, reps=reps
            )
            del A_gpu64
            _clear_cuda()

            for ec, dt in [("cpu_f64_eig", dt_ceig), ("gpu_f64_eig", dt_geig), ("gpu_f64_eigh", dt_geigh)]:
                ms_per_wl = (dt * 1e3) / B
                out["results"][ec].append({"total_ms": dt * 1e3, "ms_per_wl": ms_per_wl})
                print(f"    {ec:16s}: {ms_per_wl:7.3f} ms/wl ({dt*1e3:7.1f} ms batch)")
    return out


def run_panel_d_batch_and_vram() -> Dict[str, object]:
    print("\n[Panel D] Batch Scaling & Peak VRAM (N=256, B=1..64)")
    N = 256
    batches = [1, 4, 16, 32, 64]
    configs: List[tuple[str, PrecisionMode, int]] = [
        ("cpu_f64", "cpu_f64", 8),
        ("gpu_f64", "gpu_f64", 8),
        ("ozaki_int8_S7", "gpu_ozaki_int8", 7),
        ("ozaki_int8_S8", "gpu_ozaki_int8", 8),
    ]
    out: Dict[str, object] = {
        "N": N,
        "B": batches,
        "vram_limit_mib": 3772.0,
        "results": {c[0]: [] for c in configs},
    }

    for B in batches:
        reps = 3 if B <= 16 else 1
        print(f"  B={B:2d} (N={N}):")
        for label, mode, S in configs:
            _clear_cuda()
            is_cuda = mode != "cpu_f64"
            dev = torch.device("cuda" if is_cuda else "cpu")
            with torch.no_grad():
                A, kx, k0, n_dbl = make_synthetic_2d_rcwa_inputs(
                    B, N, dev, torch.float64, torch.complex128
                )
                if is_cuda:
                    torch.cuda.reset_peak_memory_stats()
                dt = _sync_bench(
                    lambda: solve_rcwa_synthetic_2d_scale(
                        A, kx, k0, n_dbl, mode=mode, num_slices=S
                    ),
                    use_cuda=is_cuda,
                    warmup=1,
                    reps=reps,
                )
                peak_mib = (
                    float(torch.cuda.max_memory_allocated()) / (1024.0**2) if is_cuda else 0.0
                )
            ms_per_wl = (dt * 1e3) / B
            out["results"][label].append(
                {"total_ms": dt * 1e3, "ms_per_wl": ms_per_wl, "peak_vram_mib": peak_mib}
            )
            print(f"    {label:15s}: {ms_per_wl:7.3f} ms/wl | peak_vram={peak_mib:6.1f} MiB")
            del A, kx, k0
            _clear_cuda()
    return out


def plot_benchmark(metrics: Dict[str, object], save_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=200)
    colors = {
        "cpu_f64": "#2b2d42",
        "gpu_f64": "#d90429",
        "gpu_f32": "#8d99ae",
        "ozaki_int8_S7": "#0077b6",
        "ozaki_int8_S8": "#00b4d8",
        "ozaki_fp16_S7": "#fb8500",
        "ozaki_fp16_S8": "#ffb703",
        "cpu_f64_eig": "#5c677d",
        "gpu_f64_eig": "#9b2226",
        "gpu_f64_eigh": "#e07a5f",
    }
    cpu_threads = int(metrics.get("hardware", {}).get("cpu_threads", 14))
    labels = {
        "cpu_f64": f"CPU FP64 ({cpu_threads}T)",
        "gpu_f64": "GPU FP64 (native 1/64)",
        "gpu_f32": "GPU FP32 (inaccurate High-Q)",
        "ozaki_int8_S7": "GPU Ozaki INT8 (S=7, 47-bit)",
        "ozaki_int8_S8": "GPU Ozaki INT8 (S=8, 54-bit)",
        "ozaki_fp16_S7": "GPU Ozaki FP16 (S=7, 47-bit)",
        "ozaki_fp16_S8": "GPU Ozaki FP16 (S=8, 54-bit)",
        "cpu_f64_eig": f"CPU FP64 eig ({cpu_threads}T, 2D ref)",
        "gpu_f64_eig": "GPU FP64 eig (cuSOLVER)",
        "gpu_f64_eigh": "GPU FP64 eigh (1D Herm.)",
    }

    # Panel A: Batched ZGEMM throughput
    ax = axes[0, 0]
    pa = metrics["panel_a_zgemm"]
    Ns = pa["N"]
    for key in ["gpu_f32", "ozaki_int8_S7", "ozaki_int8_S8", "cpu_f64", "ozaki_fp16_S7", "ozaki_fp16_S8", "gpu_f64"]:
        ys = [d["tflops"] for d in pa["results"][key]]
        ls = "--" if key == "gpu_f32" else "-"
        marker = "s" if "int8" in key else ("^" if "fp16" in key else "o")
        ax.plot(Ns, ys, label=labels[key], color=colors[key], linestyle=ls, marker=marker, linewidth=2.0)
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.set_xlabel("Matrix Dimension $N$ (Batched $B=16$)")
    ax.set_ylabel("Effective ZGEMM Throughput (TFLOP/s)")
    ax.set_title("A. Batched Complex Matmul Throughput (RTX A500 vs CPU)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel B: High-Q q-BIC Accuracy
    ax = axes[0, 1]
    pb = metrics["panel_b_accuracy"]
    Qs = [r["Q"] for r in pb["regimes"]]
    for key, marker in [
        ("gpu_f32", "x"),
        ("ozaki_int8_S7", "s"),
        ("ozaki_int8_S8", "o"),
        ("ozaki_fp16_S8", "^"),
        ("gpu_f64", "D"),
    ]:
        fwd = [r["metrics"][key]["fwd_max_abs"] for r in pb["regimes"]]
        grad = [r["metrics"][key]["grad_rel"] for r in pb["regimes"]]
        ax.loglog(Qs, fwd, color=colors[key], marker=marker, linestyle="-", linewidth=1.8, label=f"{labels[key]} (fwd)")
        ax.loglog(Qs, grad, color=colors[key], marker=marker, linestyle=":", linewidth=1.4, alpha=0.8)
    ax.axhline(1e-9, color="#495057", linestyle="--", linewidth=1.0, label="Fwd / Grad targets (1e-9, 1e-8)")
    ax.axhline(1e-8, color="#495057", linestyle="-.", linewidth=1.0)
    ax.set_xlabel("Resonance Quality Factor $Q$")
    ax.set_ylabel("Error vs CPU FP64 (solid: fwd, dotted: grad)")
    ax.set_title("B. High-$Q$ q-BIC Forward & Gradient Parity")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="center left", frameon=True, framealpha=0.94, ncol=1, fontsize=7.6)

    # Panel C: End-to-End Mode-Free RCWA vs Eigensolvers
    ax = axes[1, 0]
    pc = metrics["panel_c_e2e"]
    Nsc = pc["N"]
    for key, marker, ls in [
        ("cpu_f64", "o", "-"),
        ("gpu_f64", "o", "-"),
        ("ozaki_int8_S7", "s", "-"),
        ("ozaki_int8_S8", "s", "--"),
        ("ozaki_fp16_S8", "^", "-"),
        ("gpu_f32", "x", "--"),
        ("cpu_f64_eig", "P", "-."),
        ("gpu_f64_eig", "v", "-."),
        ("gpu_f64_eigh", "*", "-."),
    ]:
        ys = [d["ms_per_wl"] for d in pc["results"][key]]
        ax.plot(Nsc, ys, color=colors[key], marker=marker, linestyle=ls, linewidth=1.8, label=labels[key])
    ax.set_yscale("log")
    ax.set_ylim(0.18, 2200.0)
    ax.set_xticks(Nsc)
    ax.set_xlabel("Harmonic Matrix Dimension $N$ ($B=16$, $2^7$ doublings)")
    ax.set_ylabel("Wall Time per Wavelength (ms / wl)")
    ax.set_title("C. End-to-End Mode-Free RCWA vs Eigensolvers")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2, ncol=2)

    # Panel D: Batch scaling & Peak VRAM at N=256
    ax = axes[1, 1]
    pd = metrics["panel_d_batch_vram"]
    Bs = pd["B"]
    for key in ["cpu_f64", "gpu_f64", "ozaki_int8_S7", "ozaki_int8_S8"]:
        ys = [d["ms_per_wl"] for d in pd["results"][key]]
        ax.plot(Bs, ys, color=colors[key], marker="o", linewidth=2.0, label=labels[key])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(115.0, 355.0)
    ax.set_xticks(Bs)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Wavelength Batch Size $B$ ($N=256$)")
    ax.set_ylabel("Latency per Wavelength (ms / wl)")
    ax.set_title("D. Batch Amortization & RTX A500 Peak VRAM ($N=256$)")
    ax.grid(True, which="both", alpha=0.25)

    ax_vram = ax.twinx()
    vram_s8 = [d["peak_vram_mib"] for d in pd["results"]["ozaki_int8_S8"]]
    vram_gf64 = [d["peak_vram_mib"] for d in pd["results"]["gpu_f64"]]
    ax_vram.plot(Bs, vram_s8, color="#2a9d8f", linestyle="--", marker="d", linewidth=1.6, label="Peak VRAM Ozaki S=8 (MiB)")
    ax_vram.plot(Bs, vram_gf64, color="#6c757d", linestyle=":", marker=".", linewidth=1.4, label="Peak VRAM GPU FP64 (MiB)")
    ax_vram.axhline(3772.75, color="#e63946", linestyle=":", linewidth=1.2, label="RTX A500 VRAM Limit (3,773 MiB)")
    ax_vram.set_ylabel("Peak Allocated VRAM (MiB)")
    ax_vram.set_ylim(0, 5100.0)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_vram.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2, ncol=2)

    fig.suptitle(
        f"RTX A500 (GA107, 16 SMs, 1/64 FP64, 3,773 MiB) vs {cpu_threads}-Thread CPU: Ozaki Tensor-Core Mode-Free RCWA",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    gpu_props = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu_name} | SMs={gpu_props.multi_processor_count} | VRAM={gpu_props.total_memory / (1024**2):.0f} MiB")

    panel_a = run_panel_a_zgemm()
    panel_b = run_panel_b_qbic_accuracy()
    panel_c = run_panel_c_end_to_end_rcwa()
    panel_d = run_panel_d_batch_and_vram()

    total_sec = time.perf_counter() - t_start
    metrics = {
        "hardware": {
            "gpu_name": gpu_name,
            "multi_processor_count": int(gpu_props.multi_processor_count),
            "vram_mib": float(gpu_props.total_memory / (1024**2)),
            "cpu_threads": int(torch.get_num_threads()),
        },
        "total_runtime_sec": total_sec,
        "panel_a_zgemm": panel_a,
        "panel_b_accuracy": panel_b,
        "panel_c_e2e": panel_c,
        "panel_d_batch_vram": panel_d,
    }

    metrics_path = RESULTS_DIR / "exp02_gpu_metrics.json"
    fig_path = RESULTS_DIR / "exp02_rtx_a500_gpu_benchmark.png"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    plot_benchmark(metrics, fig_path)
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved figure  -> {fig_path}")
    print(f"Total exp02 runtime: {total_sec:.2f} s")


if __name__ == "__main__":
    main()
