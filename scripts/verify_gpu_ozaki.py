"""Verification suite for Triton Tensor-Core Ozaki kernels and GPU Mode-Free RCWA."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from photon_prime.gpu.rcwa_torch_gpu import (
    solve_spectrum_torch_dimer,
    transmittance_torch_dimer,
)
from photon_prime.gpu.triton_ozaki import (
    _ozaki_slice_real,
    mixed_precision_csolve,
    ozaki_bmm_real,
    ozaki_cmatmul,
)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(torch.linalg.norm(b).item())
    return float(torch.linalg.norm(a - b).item()) / max(denom, 1e-30)


def verify_slicer_edge_cases() -> None:
    print("=== 0. Integer-Bit Slicer Edge-Case Verification ===")
    torch.manual_seed(7)
    for N in (49, 512):
        B = 2
        a = torch.randn((B, N, N), device="cuda", dtype=torch.float64)
        b = torch.randn((B, N, N), device="cuda", dtype=torch.float64)
        # Inject exact zero rows/cols, negative values, and wide dynamic scales (1e-12 to 1e+6)
        a[:, 0, :] = 0.0
        a[:, 1, :] = -a[:, 1, :].abs() * 1e6
        a[:, 2, :] *= 1e-12
        b[:, :, 0] = 0.0
        b[:, :, 1] = -b[:, :, 1].abs() * 1e-12
        b[:, :, 2] *= 1e6
        if N > 10:
            a[:, 3, 5] = 0.0
            a[:, 4, 7] = -1.999999999999 * 1e3

        ref = torch.matmul(a, b)
        for slice_dtype in ("int8", "fp16"):
            for S, tol in ((7, 1e-12), (8, 1e-14)):
                out = ozaki_bmm_real(a, b, num_slices=S, slice_dtype=slice_dtype)
                err = rel_err(out, ref)
                # Zero row/col must remain strictly 0.0
                zero_row_err = float(out[:, 0, :].abs().max().item())
                zero_col_err = float(out[:, :, 0].abs().max().item())
                print(
                    f"  edge N={N:3d} {slice_dtype:4s} S={S}: rel_err={err:.3e} (tol {tol:.0e}), "
                    f"zero_rc=({zero_row_err:.1e},{zero_col_err:.1e})"
                )
                assert err < tol, f"Edge slicer failed N={N} {slice_dtype} S={S}: {err}"
                assert zero_row_err == 0.0 and zero_col_err == 0.0
    torch.cuda.empty_cache()


def verify_gemm_accuracy() -> None:
    print("\n=== 1. Ozaki ZGEMM Accuracy Verification ===")
    torch.manual_seed(0)
    for N in (49, 128, 256, 512):
        B = 4 if N < 512 else 2
        a = torch.randn((B, N, N), device="cuda", dtype=torch.float64) + 1j * torch.randn(
            (B, N, N), device="cuda", dtype=torch.float64
        )
        b = torch.randn((B, N, N), device="cuda", dtype=torch.float64) + 1j * torch.randn(
            (B, N, N), device="cuda", dtype=torch.float64
        )
        ref = torch.matmul(a, b)
        for slice_dtype in ("int8", "fp16"):
            for S, tol in ((7, 1e-12), (8, 1e-14)):
                out = ozaki_cmatmul(a, b, num_slices=S, slice_dtype=slice_dtype)
                err = rel_err(out, ref)
                print(f"  N={N:3d} B={B} {slice_dtype:4s} S={S}: rel_err = {err:.3e} (tol {tol:.0e})")
                assert err < tol, f"ZGEMM failed N={N} {slice_dtype} S={S}: {err}"
    torch.cuda.empty_cache()


def verify_autograd_primitives() -> None:
    print("\n=== 2. PyTorch Wirtinger Autograd & Solve Refinement ===")
    torch.manual_seed(1)
    B, N = 4, 64
    a0 = torch.randn((B, N, N), device="cuda", dtype=torch.float64) + 1j * torch.randn(
        (B, N, N), device="cuda", dtype=torch.float64
    )
    b0 = torch.randn((B, N, N), device="cuda", dtype=torch.float64) + 1j * torch.randn(
        (B, N, N), device="cuda", dtype=torch.float64
    )
    A0 = a0 + 8.0 * torch.eye(N, device="cuda", dtype=torch.complex128).unsqueeze(0)
    w_loss = torch.randn((B, N, N), device="cuda", dtype=torch.float64) + 1j * torch.randn(
        (B, N, N), device="cuda", dtype=torch.float64
    )

    ar = a0.clone().detach().requires_grad_(True)
    br = b0.clone().detach().requires_grad_(True)
    cr = torch.matmul(ar, br)
    loss_r = torch.real(torch.sum(cr * w_loss.conj())) + 0.5 * torch.sum(cr.abs() ** 2)
    loss_r.backward()

    for slice_dtype in ("int8", "fp16"):
        for S in (7, 8):
            ao = a0.clone().detach().requires_grad_(True)
            bo = b0.clone().detach().requires_grad_(True)
            co = ozaki_cmatmul(ao, bo, num_slices=S, slice_dtype=slice_dtype)
            loss_o = torch.real(torch.sum(co * w_loss.conj())) + 0.5 * torch.sum(co.abs() ** 2)
            loss_o.backward()
            e_ga = rel_err(ao.grad, ar.grad)
            e_gb = rel_err(bo.grad, br.grad)
            print(f"  ozaki_cmatmul ({slice_dtype:4s}, S={S}) grad err: dA={e_ga:.3e}, dB={e_gb:.3e}")
            assert e_ga < 1e-11 and e_gb < 1e-11

    As = A0.clone().detach().requires_grad_(True)
    Bs = b0.clone().detach().requires_grad_(True)
    Xs = torch.linalg.solve(As, Bs)
    loss_s = torch.real(torch.sum(Xs * w_loss.conj())) + 0.3 * torch.sum(Xs.abs() ** 2)
    loss_s.backward()

    for slice_dtype in ("int8", "fp16"):
        for S in (7, 8):
            Ao = A0.clone().detach().requires_grad_(True)
            Bo = b0.clone().detach().requires_grad_(True)
            Xo = mixed_precision_csolve(
                Ao, Bo, num_refine=3, num_slices=S, slice_dtype=slice_dtype
            )
            loss_so = torch.real(torch.sum(Xo * w_loss.conj())) + 0.3 * torch.sum(Xo.abs() ** 2)
            loss_so.backward()
            e_fwd = rel_err(Xo, Xs)
            e_ga = rel_err(Ao.grad, As.grad)
            e_gb = rel_err(Bo.grad, Bs.grad)
            print(
                f"  mixed_precision_csolve ({slice_dtype:4s}, S={S}, k=3) fwd={e_fwd:.3e}, "
                f"dA={e_ga:.3e}, dB={e_gb:.3e}"
            )
            assert e_fwd < 1e-11 and e_ga < 1e-11 and e_gb < 1e-11
    torch.cuda.empty_cache()


def verify_qbic_end_to_end() -> None:
    print("\n=== 3. End-to-End q-BIC Parity vs exp01 & cpu_f64 ===")
    metrics_path = Path(__file__).resolve().parents[1] / "results" / "exp01_metrics.json"
    exp01 = json.loads(metrics_path.read_text()) if metrics_path.exists() else None

    regimes = [
        ("Q~334 (delta=60nm)", 0.30, 0.24, 1.3232, 0.020),
        ("Q~48196 (delta=5nm)", 0.2725, 0.2675, 1.325378732394366, 0.0002),
    ]
    for label, w1, w2, lam0, span in regimes:
        wls = np.linspace(lam0 - 0.5 * span, lam0 + 0.5 * span, 25)
        ref = solve_spectrum_torch_dimer(wls, w1, w2, mode="cpu_f64", max_order=24)
        min_t_cpu = float(np.min(ref["T"]))
        lam_min_cpu = float(wls[int(np.argmin(ref["T"]))])
        print(
            f"  [{label}] cpu_f64: min(T)={min_t_cpu:.6e} at wl={lam_min_cpu:.8f} um, "
            f"E_err={ref['energy_error']:.2e}"
        )
        if exp01 is not None:
            idx = 0 if "334" in label else 3
            exp01_lam = exp01["q_scaling"][idx]["lambda0_um"]
            print(f"    exp01 lambda0={exp01_lam:.8f} um (diff={abs(lam_min_cpu - exp01_lam):.2e} um)")

        w1_cpu = torch.tensor(w1, dtype=torch.float64, requires_grad=True)
        w2_cpu = torch.tensor(w2, dtype=torch.float64, requires_grad=True)
        _, T_cpu = transmittance_torch_dimer(
            wls, w1_cpu, w2_cpu, mode="cpu_f64", max_order=24, smooth_beta=None
        )
        T_cpu.mean().backward()
        T_ref = T_cpu.detach().cpu().numpy()
        g_ref = np.array([w1_cpu.grad.item(), w2_cpu.grad.item()], dtype=np.float64)

        configs = [
            ("gpu_f64", 8),
            ("gpu_f32", 8),
            ("gpu_ozaki_int8", 7),
            ("gpu_ozaki_fp16", 7),
            ("gpu_ozaki_int8", 8),
            ("gpu_ozaki_fp16", 8),
        ]
        for mode, S in configs:
            res_m = solve_spectrum_torch_dimer(
                wls, w1, w2, mode=mode, max_order=24, smooth_beta=None, num_slices=S
            )
            fwd_err = float(np.max(np.abs(res_m["T"] - T_ref)))

            w1_g = torch.tensor(
                w1,
                dtype=torch.float32 if mode == "gpu_f32" else torch.float64,
                device="cuda",
                requires_grad=True,
            )
            w2_g = torch.tensor(
                w2,
                dtype=torch.float32 if mode == "gpu_f32" else torch.float64,
                device="cuda",
                requires_grad=True,
            )
            _, T_g = transmittance_torch_dimer(
                wls, w1_g, w2_g, mode=mode, max_order=24, smooth_beta=None, num_slices=S
            )
            T_g.mean().backward()
            g_m = np.array([float(w1_g.grad.item()), float(w2_g.grad.item())], dtype=np.float64)
            grad_rel = float(np.linalg.norm(g_m - g_ref) / max(np.linalg.norm(g_ref), 1e-30))
            tag = f"{mode}(S={S})" if "ozaki" in mode else mode
            print(
                f"    {tag:20s}: max|dT|={fwd_err:.3e}, grad_rel={grad_rel:.3e}, "
                f"E_err={res_m['energy_error']:.2e}"
            )
            if mode == "gpu_f64" or ("ozaki" in mode and S == 8):
                assert fwd_err < 1e-9, f"{label} {tag} fwd_err={fwd_err}"
                assert grad_rel < 1e-8, f"{label} {tag} grad_rel={grad_rel}"
            elif "ozaki" in mode and S == 7:
                if "334" in label:
                    assert fwd_err < 1e-9, f"{label} {tag} fwd_err={fwd_err}"
                    assert grad_rel < 1e-8, f"{label} {tag} grad_rel={grad_rel}"
                else:
                    assert fwd_err < 5e-8, f"{label} {tag} fwd_err={fwd_err}"
                    assert grad_rel < 5e-7, f"{label} {tag} grad_rel={grad_rel}"
    torch.cuda.empty_cache()


def verify_timing_and_tile_tune() -> None:
    print("\n=== 4. ZGEMM Slicing Overhead & BK Tile Readout (B=16, N=512) ===")
    torch.manual_seed(2)
    B, N = 16, 512
    a = torch.randn((B, N, N), device="cuda", dtype=torch.float64) + 1j * torch.randn(
        (B, N, N), device="cuda", dtype=torch.float64
    )
    b = torch.randn((B, N, N), device="cuda", dtype=torch.float64) + 1j * torch.randn(
        (B, N, N), device="cuda", dtype=torch.float64
    )
    a_cpu, b_cpu = a.cpu(), b.cpu()
    flops = 8 * B * (N**3)

    def bench(fn, reps=5, cuda=True):
        fn()
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        if cuda:
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps

    ar = a.real.contiguous()
    br = b.real.contiguous()
    t_slice = bench(
        lambda: (
            _ozaki_slice_real(ar, -1, 7, "int8"),
            _ozaki_slice_real(ar, -1, 7, "int8"),
            _ozaki_slice_real(br, -2, 7, "int8"),
            _ozaki_slice_real(br, -2, 7, "int8"),
        )
    )
    t_cpu = bench(lambda: torch.matmul(a_cpu, b_cpu), reps=3, cuda=False)
    t_gf64 = bench(lambda: torch.matmul(a, b), reps=3)
    t_i7 = bench(lambda: ozaki_cmatmul(a, b, num_slices=7, slice_dtype="int8"))
    t_i8 = bench(lambda: ozaki_cmatmul(a, b, num_slices=8, slice_dtype="int8"))
    t_f7 = bench(lambda: ozaki_cmatmul(a, b, num_slices=7, slice_dtype="fp16"))
    t_f8 = bench(lambda: ozaki_cmatmul(a, b, num_slices=8, slice_dtype="fp16"))
    t_bk32 = bench(lambda: ozaki_bmm_real(ar, br, num_slices=7, slice_dtype="int8", bk_override=32))
    t_bk64 = bench(lambda: ozaki_bmm_real(ar, br, num_slices=7, slice_dtype="int8", bk_override=64))

    print(f"  4-operand bit-slicing time (S=7): {t_slice*1e3:.2f} ms (was 93.46 ms!)")
    print(f"  real BMM BK=32: {t_bk32*1e3:.2f} ms | BK=64: {t_bk64*1e3:.2f} ms")
    for name, dt in [
        ("cpu_f64", t_cpu),
        ("gpu_f64", t_gf64),
        ("ozaki_int8_S7", t_i7),
        ("ozaki_int8_S8", t_i8),
        ("ozaki_fp16_S7", t_f7),
        ("ozaki_fp16_S8", t_f8),
    ]:
        print(f"  {name:15s}: {dt*1e3:7.2f} ms | {(flops/dt)/1e12:6.3f} eq-fp64 TFLOP/s")
    assert t_slice * 1e3 < 15.0, f"Slicing too slow: {t_slice*1e3:.2f} ms"
    torch.cuda.empty_cache()


if __name__ == "__main__":
    verify_slicer_edge_cases()
    verify_gemm_accuracy()
    verify_autograd_primitives()
    verify_qbic_end_to_end()
    verify_timing_and_tile_tune()
    print("\nALL VERIFICATION CHECKS PASSED.")
