"""Triton Tensor-Core Ozaki (FP64 emulation) and mixed-precision complex linear solver.

Implements the Ozaki scheme with 7-bit signed mantissa slicing mapped onto
Ampere Tensor Cores via Triton ``tl.dot``:
  * INT8 mode: ``int8 x int8 -> int32`` accumulation, exact before fp64 rescale.
  * FP16 mode: ``float16 x float16 -> float32`` accumulation before fp64 rescale.
  * Zero-FP64-ALU IEEE-754 integer-bit slicing kernels in Triton (single/two-pass
    register slicing from ``float64`` bitcasts without FP64 rounding loops).

Includes differentiable PyTorch ``autograd.Function`` wrappers for complex matrix
multiplication (``ozaki_cmatmul``) and complex batched linear solves
(``mixed_precision_csolve`` via ``complex64`` LU + Ozaki residual refinement)
following PyTorch's Wirtinger gradient convention (``g_A = g_C @ B^H``).
"""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl

OzakiSliceDtype = Literal["int8", "fp16"]


@triton.jit
def _ozaki_slice_rows_1pass_kernel(
    X_ptr,
    Slices_ptr,
    Scales_ptr,
    M,
    K,
    stride_xb,
    stride_xm,
    stride_xk,
    stride_sb,
    stride_ss,
    stride_sm,
    stride_sk,
    stride_scb,
    stride_scm,
    S: tl.constexpr,
    USE_INT8: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass IEEE-754 bit-manipulation row slicer (axis=-1) for K <= 1024."""
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    if pid_m >= M:
        return

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    x_offs = pid_b * stride_xb + pid_m * stride_xm + offs_k * stride_xk
    x = tl.load(X_ptr + x_offs, mask=mask_k, other=0.0).to(tl.float64)

    bits = tl.cast(x, tl.uint64, bitcast=True)
    u64_0 = tl.full((), 0, dtype=tl.uint64)
    u64_1 = tl.full((), 1, dtype=tl.uint64)
    mant_mask = tl.full((), 0x000FFFFFFFFFFFFF, dtype=tl.uint64)
    sign = bits >> 63
    exp = ((bits >> 52) & 0x7FF).to(tl.int32)
    mant = bits & mant_mask
    is_normal = exp > 0
    sig = tl.where(is_normal, (u64_1 << 52) | mant, u64_0)

    exp_masked = tl.where(mask_k & is_normal, exp, 0)
    e_max = tl.max(exp_masked, axis=0)

    scale_u64 = tl.where(e_max > 0, e_max.to(tl.uint64) << 52, u64_0)
    scale_f64 = tl.cast(scale_u64, tl.float64, bitcast=True)
    tl.store(Scales_ptr + pid_b * stride_scb + pid_m * stride_scm, scale_f64)

    F: tl.constexpr = 7 * S - 2
    d_exp = e_max - exp
    net_r = (52 - F) + d_exp
    lshift = tl.maximum(-net_r, 0).to(tl.uint64)
    rshift = tl.minimum(tl.maximum(net_r, 1), 62).to(tl.uint64)
    mag_l = sig << lshift
    mag_r = (sig + (u64_1 << (rshift - 1))) >> rshift
    mag_u64 = tl.where(
        (~is_normal) | (e_max <= 0),
        u64_0,
        tl.where(net_r <= 0, mag_l, tl.where(net_r < 55, mag_r, u64_0)),
    )
    rem = tl.where(sign != 0, -mag_u64.to(tl.int64), mag_u64.to(tl.int64))

    OUT_DTYPE: tl.constexpr = tl.int8 if USE_INT8 else tl.float16  # type: ignore[assignment]
    s_base = Slices_ptr + pid_b * stride_sb + pid_m * stride_sm + offs_k * stride_sk

    if S > 7:
        q7 = ((rem + 64) & 127) - 64
        rem = (rem - q7) >> 7
        tl.store(s_base + 7 * stride_ss, q7.to(OUT_DTYPE), mask=mask_k)
    if S > 6:
        q6 = ((rem + 64) & 127) - 64
        rem = (rem - q6) >> 7
        tl.store(s_base + 6 * stride_ss, q6.to(OUT_DTYPE), mask=mask_k)
    if S > 5:
        q5 = ((rem + 64) & 127) - 64
        rem = (rem - q5) >> 7
        tl.store(s_base + 5 * stride_ss, q5.to(OUT_DTYPE), mask=mask_k)
    if S > 4:
        q4 = ((rem + 64) & 127) - 64
        rem = (rem - q4) >> 7
        tl.store(s_base + 4 * stride_ss, q4.to(OUT_DTYPE), mask=mask_k)
    if S > 3:
        q3 = ((rem + 64) & 127) - 64
        rem = (rem - q3) >> 7
        tl.store(s_base + 3 * stride_ss, q3.to(OUT_DTYPE), mask=mask_k)
    if S > 2:
        q2 = ((rem + 64) & 127) - 64
        rem = (rem - q2) >> 7
        tl.store(s_base + 2 * stride_ss, q2.to(OUT_DTYPE), mask=mask_k)
    if S > 1:
        q1 = ((rem + 64) & 127) - 64
        rem = (rem - q1) >> 7
        tl.store(s_base + 1 * stride_ss, q1.to(OUT_DTYPE), mask=mask_k)
    tl.store(s_base + 0 * stride_ss, rem.to(OUT_DTYPE), mask=mask_k)


@triton.jit
def _ozaki_slice_rows_2pass_kernel(
    X_ptr,
    Slices_ptr,
    Scales_ptr,
    M,
    K,
    stride_xb,
    stride_xm,
    stride_xk,
    stride_sb,
    stride_ss,
    stride_sm,
    stride_sk,
    stride_scb,
    stride_scm,
    S: tl.constexpr,
    USE_INT8: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Two-pass IEEE-754 bit-manipulation row slicer fallback for K > 1024."""
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    if pid_m >= M:
        return

    e_max = tl.full((), 0, dtype=tl.int32)
    x_row_ptr = X_ptr + pid_b * stride_xb + pid_m * stride_xm
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_row_ptr + offs_k * stride_xk, mask=mask_k, other=0.0).to(tl.float64)
        bits = tl.cast(x, tl.uint64, bitcast=True)
        exp = ((bits >> 52) & 0x7FF).to(tl.int32)
        e_tile = tl.max(tl.where(mask_k & (exp > 0), exp, 0), axis=0)
        e_max = tl.maximum(e_max, e_tile)

    u64_0 = tl.full((), 0, dtype=tl.uint64)
    u64_1 = tl.full((), 1, dtype=tl.uint64)
    mant_mask = tl.full((), 0x000FFFFFFFFFFFFF, dtype=tl.uint64)
    scale_u64 = tl.where(e_max > 0, e_max.to(tl.uint64) << 52, u64_0)
    scale_f64 = tl.cast(scale_u64, tl.float64, bitcast=True)
    tl.store(Scales_ptr + pid_b * stride_scb + pid_m * stride_scm, scale_f64)

    F: tl.constexpr = 7 * S - 2
    OUT_DTYPE: tl.constexpr = tl.int8 if USE_INT8 else tl.float16  # type: ignore[assignment]
    s_row_ptr = Slices_ptr + pid_b * stride_sb + pid_m * stride_sm

    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_row_ptr + offs_k * stride_xk, mask=mask_k, other=0.0).to(tl.float64)
        bits = tl.cast(x, tl.uint64, bitcast=True)
        sign = bits >> 63
        exp = ((bits >> 52) & 0x7FF).to(tl.int32)
        mant = bits & mant_mask
        is_normal = exp > 0
        sig = tl.where(is_normal, (u64_1 << 52) | mant, u64_0)

        d_exp = e_max - exp
        net_r = (52 - F) + d_exp
        lshift = tl.maximum(-net_r, 0).to(tl.uint64)
        rshift = tl.minimum(tl.maximum(net_r, 1), 62).to(tl.uint64)
        mag_l = sig << lshift
        mag_r = (sig + (u64_1 << (rshift - 1))) >> rshift
        mag_u64 = tl.where(
            (~is_normal) | (e_max <= 0),
            u64_0,
            tl.where(net_r <= 0, mag_l, tl.where(net_r < 55, mag_r, u64_0)),
        )
        rem = tl.where(sign != 0, -mag_u64.to(tl.int64), mag_u64.to(tl.int64))
        s_offs = s_row_ptr + offs_k * stride_sk

        if S > 7:
            q7 = ((rem + 64) & 127) - 64
            rem = (rem - q7) >> 7
            tl.store(s_offs + 7 * stride_ss, q7.to(OUT_DTYPE), mask=mask_k)
        if S > 6:
            q6 = ((rem + 64) & 127) - 64
            rem = (rem - q6) >> 7
            tl.store(s_offs + 6 * stride_ss, q6.to(OUT_DTYPE), mask=mask_k)
        if S > 5:
            q5 = ((rem + 64) & 127) - 64
            rem = (rem - q5) >> 7
            tl.store(s_offs + 5 * stride_ss, q5.to(OUT_DTYPE), mask=mask_k)
        if S > 4:
            q4 = ((rem + 64) & 127) - 64
            rem = (rem - q4) >> 7
            tl.store(s_offs + 4 * stride_ss, q4.to(OUT_DTYPE), mask=mask_k)
        if S > 3:
            q3 = ((rem + 64) & 127) - 64
            rem = (rem - q3) >> 7
            tl.store(s_offs + 3 * stride_ss, q3.to(OUT_DTYPE), mask=mask_k)
        if S > 2:
            q2 = ((rem + 64) & 127) - 64
            rem = (rem - q2) >> 7
            tl.store(s_offs + 2 * stride_ss, q2.to(OUT_DTYPE), mask=mask_k)
        if S > 1:
            q1 = ((rem + 64) & 127) - 64
            rem = (rem - q1) >> 7
            tl.store(s_offs + 1 * stride_ss, q1.to(OUT_DTYPE), mask=mask_k)
        tl.store(s_offs + 0 * stride_ss, rem.to(OUT_DTYPE), mask=mask_k)


@triton.jit
def _ozaki_slice_cols_kernel(
    X_ptr,
    Slices_ptr,
    Scales_ptr,
    K,
    N,
    stride_xb,
    stride_xk,
    stride_xn,
    stride_sb,
    stride_ss,
    stride_sk,
    stride_sn,
    stride_scb,
    stride_scn,
    S: tl.constexpr,
    USE_INT8: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Two-pass coalesced IEEE-754 bit-manipulation column slicer (axis=-2)."""
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    e_max = tl.zeros((BLOCK_N,), dtype=tl.int32)
    x_col_base = X_ptr + pid_b * stride_xb + offs_n[None, :] * stride_xn

    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask = (offs_k[:, None] < K) & mask_n[None, :]
        x = tl.load(x_col_base + offs_k[:, None] * stride_xk, mask=mask, other=0.0).to(tl.float64)
        bits = tl.cast(x, tl.uint64, bitcast=True)
        exp = ((bits >> 52) & 0x7FF).to(tl.int32)
        e_tile = tl.max(tl.where(mask & (exp > 0), exp, 0), axis=0)
        e_max = tl.maximum(e_max, e_tile)

    u64_0 = tl.full((), 0, dtype=tl.uint64)
    u64_1 = tl.full((), 1, dtype=tl.uint64)
    mant_mask = tl.full((), 0x000FFFFFFFFFFFFF, dtype=tl.uint64)
    scale_u64 = tl.where(e_max > 0, e_max.to(tl.uint64) << 52, u64_0)
    scale_f64 = tl.cast(scale_u64, tl.float64, bitcast=True)
    tl.store(Scales_ptr + pid_b * stride_scb + offs_n * stride_scn, scale_f64, mask=mask_n)

    F: tl.constexpr = 7 * S - 2
    OUT_DTYPE: tl.constexpr = tl.int8 if USE_INT8 else tl.float16  # type: ignore[assignment]
    s_col_base = Slices_ptr + pid_b * stride_sb + offs_n[None, :] * stride_sn

    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask = (offs_k[:, None] < K) & mask_n[None, :]
        x = tl.load(x_col_base + offs_k[:, None] * stride_xk, mask=mask, other=0.0).to(tl.float64)
        bits = tl.cast(x, tl.uint64, bitcast=True)
        sign = bits >> 63
        exp = ((bits >> 52) & 0x7FF).to(tl.int32)
        mant = bits & mant_mask
        is_normal = exp > 0
        sig = tl.where(is_normal, (u64_1 << 52) | mant, u64_0)

        d_exp = e_max[None, :] - exp
        net_r = (52 - F) + d_exp
        lshift = tl.maximum(-net_r, 0).to(tl.uint64)
        rshift = tl.minimum(tl.maximum(net_r, 1), 62).to(tl.uint64)
        mag_l = sig << lshift
        mag_r = (sig + (u64_1 << (rshift - 1))) >> rshift
        mag_u64 = tl.where(
            (~is_normal) | (e_max[None, :] <= 0),
            u64_0,
            tl.where(net_r <= 0, mag_l, tl.where(net_r < 55, mag_r, u64_0)),
        )
        rem = tl.where(sign != 0, -mag_u64.to(tl.int64), mag_u64.to(tl.int64))
        s_offs = s_col_base + offs_k[:, None] * stride_sk

        if S > 7:
            q7 = ((rem + 64) & 127) - 64
            rem = (rem - q7) >> 7
            tl.store(s_offs + 7 * stride_ss, q7.to(OUT_DTYPE), mask=mask)
        if S > 6:
            q6 = ((rem + 64) & 127) - 64
            rem = (rem - q6) >> 7
            tl.store(s_offs + 6 * stride_ss, q6.to(OUT_DTYPE), mask=mask)
        if S > 5:
            q5 = ((rem + 64) & 127) - 64
            rem = (rem - q5) >> 7
            tl.store(s_offs + 5 * stride_ss, q5.to(OUT_DTYPE), mask=mask)
        if S > 4:
            q4 = ((rem + 64) & 127) - 64
            rem = (rem - q4) >> 7
            tl.store(s_offs + 4 * stride_ss, q4.to(OUT_DTYPE), mask=mask)
        if S > 3:
            q3 = ((rem + 64) & 127) - 64
            rem = (rem - q3) >> 7
            tl.store(s_offs + 3 * stride_ss, q3.to(OUT_DTYPE), mask=mask)
        if S > 2:
            q2 = ((rem + 64) & 127) - 64
            rem = (rem - q2) >> 7
            tl.store(s_offs + 2 * stride_ss, q2.to(OUT_DTYPE), mask=mask)
        if S > 1:
            q1 = ((rem + 64) & 127) - 64
            rem = (rem - q1) >> 7
            tl.store(s_offs + 1 * stride_ss, q1.to(OUT_DTYPE), mask=mask)
        tl.store(s_offs + 0 * stride_ss, rem.to(OUT_DTYPE), mask=mask)


def _ozaki_slice_real(
    mat: torch.Tensor,
    axis: int,
    num_slices: int = 8,
    slice_dtype: OzakiSliceDtype = "int8",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice a batched ``float64`` matrix ``(..., R, C)`` into signed 7-bit layers.

    Uses zero-FP64-arithmetic IEEE-754 integer-bit Triton kernels so each operand is
    read from DRAM only once (rows) or twice coherently (columns). Power-of-2
    row/column scales ``2^(e_max - 1023)`` match diagonal weights ``2^(-(10 + 7*d))``.
    """
    if not (1 <= num_slices <= 8):
        raise ValueError(f"num_slices must be in [1, 8], got {num_slices}")
    if mat.dtype != torch.float64:
        mat = mat.to(torch.float64)
    orig_shape = mat.shape
    rows, cols = orig_shape[-2], orig_shape[-1]
    mat_3d = mat.reshape(-1, rows, cols).contiguous()
    bsz = mat_3d.shape[0]

    out_dtype = torch.int8 if slice_dtype == "int8" else torch.float16
    slices = torch.empty((bsz, num_slices, rows, cols), dtype=out_dtype, device=mat.device)

    norm_axis = axis if axis >= 0 else 3 + axis
    if norm_axis == 2:  # row-wise (axis=-1), scales shape (B, R)
        scales = torch.empty((bsz, rows), dtype=torch.float64, device=mat.device)
        if bsz == 0 or rows == 0:
            return slices, scales
        if cols <= 1024:
            block_k = max(64, triton.next_power_of_2(cols))
            _ozaki_slice_rows_1pass_kernel[(rows, bsz)](  # type: ignore[index]
                mat_3d,
                slices,
                scales,
                rows,
                cols,
                mat_3d.stride(0),
                mat_3d.stride(1),
                mat_3d.stride(2),
                slices.stride(0),
                slices.stride(1),
                slices.stride(2),
                slices.stride(3),
                scales.stride(0),
                scales.stride(1),
                S=num_slices,
                USE_INT8=(slice_dtype == "int8"),
                BLOCK_K=block_k,
                num_warps=4 if block_k >= 256 else 2,  # type: ignore[call-arg]
            )
        else:
            _ozaki_slice_rows_2pass_kernel[(rows, bsz)](  # type: ignore[index]
                mat_3d,
                slices,
                scales,
                rows,
                cols,
                mat_3d.stride(0),
                mat_3d.stride(1),
                mat_3d.stride(2),
                slices.stride(0),
                slices.stride(1),
                slices.stride(2),
                slices.stride(3),
                scales.stride(0),
                scales.stride(1),
                S=num_slices,
                USE_INT8=(slice_dtype == "int8"),
                BLOCK_K=256,
                num_warps=4,  # type: ignore[call-arg]
            )
        return slices, scales

    if norm_axis == 1:  # col-wise (axis=-2), scales shape (B, C)
        scales = torch.empty((bsz, cols), dtype=torch.float64, device=mat.device)
        if bsz == 0 or cols == 0:
            return slices, scales
        block_n = 16 if cols <= 64 else 32
        block_k = 64
        _ozaki_slice_cols_kernel[(triton.cdiv(cols, block_n), bsz)](  # type: ignore[index]
            mat_3d,
            slices,
            scales,
            rows,
            cols,
            mat_3d.stride(0),
            mat_3d.stride(1),
            mat_3d.stride(2),
            slices.stride(0),
            slices.stride(1),
            slices.stride(2),
            slices.stride(3),
            scales.stride(0),
            scales.stride(1),
            S=num_slices,
            USE_INT8=(slice_dtype == "int8"),
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            num_warps=4,  # type: ignore[call-arg]
        )
        return slices, scales

    raise ValueError(f"axis must be -1 or -2, got {axis}")


@triton.jit
def _ozaki_bmm_kernel(
    A_ptr,
    B_ptr,
    SA_ptr,
    SB_ptr,
    C_ptr,
    M,
    N,
    K,
    stride_ab,
    stride_as,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bs,
    stride_bk,
    stride_bn,
    stride_sab,
    stride_sam,
    stride_sbb,
    stride_sbn,
    stride_cb,
    stride_cm,
    stride_cn,
    S: tl.constexpr,
    USE_INT8: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Fused Ozaki diagonal-grouped Tensor-Core BMM kernel."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    ACC_DTYPE: tl.constexpr = tl.int32 if USE_INT8 else tl.float32  # type: ignore[assignment]

    acc0 = tl.zeros((BM, BN), dtype=ACC_DTYPE)
    acc1 = tl.zeros((BM, BN), dtype=ACC_DTYPE)
    acc2 = tl.zeros((BM, BN), dtype=ACC_DTYPE)
    acc3 = tl.zeros((BM, BN), dtype=ACC_DTYPE)
    acc4 = tl.zeros((BM, BN), dtype=ACC_DTYPE)
    acc5 = tl.zeros((BM, BN), dtype=ACC_DTYPE)
    acc6 = tl.zeros((BM, BN), dtype=ACC_DTYPE)
    acc7 = tl.zeros((BM, BN), dtype=ACC_DTYPE)

    a_base = A_ptr + pid_b * stride_ab
    b_base = B_ptr + pid_b * stride_bb

    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        mask_a = mask_m[:, None] & mask_k[None, :]
        mask_b = mask_k[:, None] & mask_n[None, :]

        a_offs = offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_offs = offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        # Load A slices once per k-tile and reuse across B slices q = 0..S-1
        a0 = tl.load(a_base + 0 * stride_as + a_offs, mask=mask_a, other=0)
        if S > 1:
            a1 = tl.load(a_base + 1 * stride_as + a_offs, mask=mask_a, other=0)
        if S > 2:
            a2 = tl.load(a_base + 2 * stride_as + a_offs, mask=mask_a, other=0)
        if S > 3:
            a3 = tl.load(a_base + 3 * stride_as + a_offs, mask=mask_a, other=0)
        if S > 4:
            a4 = tl.load(a_base + 4 * stride_as + a_offs, mask=mask_a, other=0)
        if S > 5:
            a5 = tl.load(a_base + 5 * stride_as + a_offs, mask=mask_a, other=0)
        if S > 6:
            a6 = tl.load(a_base + 6 * stride_as + a_offs, mask=mask_a, other=0)
        if S > 7:
            a7 = tl.load(a_base + 7 * stride_as + a_offs, mask=mask_a, other=0)

        # q = 0
        b0 = tl.load(b_base + 0 * stride_bs + b_offs, mask=mask_b, other=0)
        acc0 = tl.dot(a0, b0, acc0, out_dtype=ACC_DTYPE)
        if S > 1:
            acc1 = tl.dot(a1, b0, acc1, out_dtype=ACC_DTYPE)
        if S > 2:
            acc2 = tl.dot(a2, b0, acc2, out_dtype=ACC_DTYPE)
        if S > 3:
            acc3 = tl.dot(a3, b0, acc3, out_dtype=ACC_DTYPE)
        if S > 4:
            acc4 = tl.dot(a4, b0, acc4, out_dtype=ACC_DTYPE)
        if S > 5:
            acc5 = tl.dot(a5, b0, acc5, out_dtype=ACC_DTYPE)
        if S > 6:
            acc6 = tl.dot(a6, b0, acc6, out_dtype=ACC_DTYPE)
        if S > 7:
            acc7 = tl.dot(a7, b0, acc7, out_dtype=ACC_DTYPE)

        # q = 1
        if S > 1:
            b1 = tl.load(b_base + 1 * stride_bs + b_offs, mask=mask_b, other=0)
            acc1 = tl.dot(a0, b1, acc1, out_dtype=ACC_DTYPE)
            if S > 2:
                acc2 = tl.dot(a1, b1, acc2, out_dtype=ACC_DTYPE)
            if S > 3:
                acc3 = tl.dot(a2, b1, acc3, out_dtype=ACC_DTYPE)
            if S > 4:
                acc4 = tl.dot(a3, b1, acc4, out_dtype=ACC_DTYPE)
            if S > 5:
                acc5 = tl.dot(a4, b1, acc5, out_dtype=ACC_DTYPE)
            if S > 6:
                acc6 = tl.dot(a5, b1, acc6, out_dtype=ACC_DTYPE)
            if S > 7:
                acc7 = tl.dot(a6, b1, acc7, out_dtype=ACC_DTYPE)

        # q = 2
        if S > 2:
            b2 = tl.load(b_base + 2 * stride_bs + b_offs, mask=mask_b, other=0)
            acc2 = tl.dot(a0, b2, acc2, out_dtype=ACC_DTYPE)
            if S > 3:
                acc3 = tl.dot(a1, b2, acc3, out_dtype=ACC_DTYPE)
            if S > 4:
                acc4 = tl.dot(a2, b2, acc4, out_dtype=ACC_DTYPE)
            if S > 5:
                acc5 = tl.dot(a3, b2, acc5, out_dtype=ACC_DTYPE)
            if S > 6:
                acc6 = tl.dot(a4, b2, acc6, out_dtype=ACC_DTYPE)
            if S > 7:
                acc7 = tl.dot(a5, b2, acc7, out_dtype=ACC_DTYPE)

        # q = 3
        if S > 3:
            b3 = tl.load(b_base + 3 * stride_bs + b_offs, mask=mask_b, other=0)
            acc3 = tl.dot(a0, b3, acc3, out_dtype=ACC_DTYPE)
            if S > 4:
                acc4 = tl.dot(a1, b3, acc4, out_dtype=ACC_DTYPE)
            if S > 5:
                acc5 = tl.dot(a2, b3, acc5, out_dtype=ACC_DTYPE)
            if S > 6:
                acc6 = tl.dot(a3, b3, acc6, out_dtype=ACC_DTYPE)
            if S > 7:
                acc7 = tl.dot(a4, b3, acc7, out_dtype=ACC_DTYPE)

        # q = 4
        if S > 4:
            b4 = tl.load(b_base + 4 * stride_bs + b_offs, mask=mask_b, other=0)
            acc4 = tl.dot(a0, b4, acc4, out_dtype=ACC_DTYPE)
            if S > 5:
                acc5 = tl.dot(a1, b4, acc5, out_dtype=ACC_DTYPE)
            if S > 6:
                acc6 = tl.dot(a2, b4, acc6, out_dtype=ACC_DTYPE)
            if S > 7:
                acc7 = tl.dot(a3, b4, acc7, out_dtype=ACC_DTYPE)

        # q = 5
        if S > 5:
            b5 = tl.load(b_base + 5 * stride_bs + b_offs, mask=mask_b, other=0)
            acc5 = tl.dot(a0, b5, acc5, out_dtype=ACC_DTYPE)
            if S > 6:
                acc6 = tl.dot(a1, b5, acc6, out_dtype=ACC_DTYPE)
            if S > 7:
                acc7 = tl.dot(a2, b5, acc7, out_dtype=ACC_DTYPE)

        # q = 6
        if S > 6:
            b6 = tl.load(b_base + 6 * stride_bs + b_offs, mask=mask_b, other=0)
            acc6 = tl.dot(a0, b6, acc6, out_dtype=ACC_DTYPE)
            if S > 7:
                acc7 = tl.dot(a1, b6, acc7, out_dtype=ACC_DTYPE)

        # q = 7
        if S > 7:
            b7 = tl.load(b_base + 7 * stride_bs + b_offs, mask=mask_b, other=0)
            acc7 = tl.dot(a0, b7, acc7, out_dtype=ACC_DTYPE)

    # Combine diagonals in float64 using weights 2^(-(10 + 7*d)) matching bit-sliced operands
    out_f64 = tl.zeros((BM, BN), dtype=tl.float64)
    if S > 7:
        out_f64 += acc7.to(tl.float64) * (2.0 ** (-59))
    if S > 6:
        out_f64 += acc6.to(tl.float64) * (2.0 ** (-52))
    if S > 5:
        out_f64 += acc5.to(tl.float64) * (2.0 ** (-45))
    if S > 4:
        out_f64 += acc4.to(tl.float64) * (2.0 ** (-38))
    if S > 3:
        out_f64 += acc3.to(tl.float64) * (2.0 ** (-31))
    if S > 2:
        out_f64 += acc2.to(tl.float64) * (2.0 ** (-24))
    if S > 1:
        out_f64 += acc1.to(tl.float64) * (2.0 ** (-17))
    out_f64 += acc0.to(tl.float64) * (2.0 ** (-10))

    sa = tl.load(SA_ptr + pid_b * stride_sab + offs_m * stride_sam, mask=mask_m, other=0.0)
    sb = tl.load(SB_ptr + pid_b * stride_sbb + offs_n * stride_sbn, mask=mask_n, other=0.0)
    out_f64 = out_f64 * (sa[:, None] * sb[None, :])

    c_offs = pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(C_ptr + c_offs, out_f64, mask=mask_m[:, None] & mask_n[None, :])


def _launch_ozaki_bmm_slices(
    a_slices: torch.Tensor,
    a_scales: torch.Tensor,
    b_slices: torch.Tensor,
    b_scales: torch.Tensor,
    num_slices: int,
    slice_dtype: OzakiSliceDtype,
    out_shape: tuple[int, ...],
    bk_override: int | None = None,
) -> torch.Tensor:
    """Launch fused Triton Ozaki kernel on pre-sliced operand tensors."""
    if not (1 <= num_slices <= 8):
        raise ValueError(f"num_slices must be in [1, 8], got {num_slices}")
    bsz, _, M, K = a_slices.shape
    _, _, _, N = b_slices.shape
    if bsz == 0:
        return torch.empty(out_shape, dtype=torch.float64, device=a_slices.device)

    out_3d = torch.empty((bsz, M, N), dtype=torch.float64, device=a_slices.device)

    BM = 32
    BN = 32
    BK = bk_override if bk_override is not None else (64 if K >= 64 else 32)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), bsz)
    _ozaki_bmm_kernel[grid](  # type: ignore[index]
        a_slices,
        b_slices,
        a_scales,
        b_scales,
        out_3d,
        M,
        N,
        K,
        a_slices.stride(0),
        a_slices.stride(1),
        a_slices.stride(2),
        a_slices.stride(3),
        b_slices.stride(0),
        b_slices.stride(1),
        b_slices.stride(2),
        b_slices.stride(3),
        a_scales.stride(0),
        a_scales.stride(1),
        b_scales.stride(0),
        b_scales.stride(1),
        out_3d.stride(0),
        out_3d.stride(1),
        out_3d.stride(2),
        S=num_slices,
        USE_INT8=(slice_dtype == "int8"),
        BM=BM,
        BN=BN,
        BK=BK,
        num_warps=4,  # type: ignore[call-arg]
        num_stages=2,  # type: ignore[call-arg]
    )
    return out_3d.reshape(out_shape)


def ozaki_bmm_real(
    a: torch.Tensor,
    b: torch.Tensor,
    num_slices: int = 8,
    slice_dtype: OzakiSliceDtype = "int8",
    bk_override: int | None = None,
) -> torch.Tensor:
    """Emulate batched ``float64`` matrix multiply ``a @ b`` on CUDA Tensor Cores.

    Supports arbitrary leading batch dimensions (broadcasting identical to ``torch.matmul``).
    """
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError("ozaki_bmm_real expects at least 2D tensors")
    batch_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a_exp = a.expand(*batch_shape, a.shape[-2], a.shape[-1]).contiguous()
    b_exp = b.expand(*batch_shape, b.shape[-2], b.shape[-1]).contiguous()

    a_slices, a_scales = _ozaki_slice_real(
        a_exp, axis=-1, num_slices=num_slices, slice_dtype=slice_dtype
    )
    b_slices, b_scales = _ozaki_slice_real(
        b_exp, axis=-2, num_slices=num_slices, slice_dtype=slice_dtype
    )
    out_shape = (*batch_shape, a.shape[-2], b.shape[-1])
    return _launch_ozaki_bmm_slices(
        a_slices,
        a_scales,
        b_slices,
        b_scales,
        num_slices,
        slice_dtype,
        out_shape,
        bk_override=bk_override,
    )


def _ozaki_cmatmul_raw(
    a: torch.Tensor,
    b: torch.Tensor,
    num_slices: int = 8,
    slice_dtype: OzakiSliceDtype = "int8",
    bk_override: int | None = None,
) -> torch.Tensor:
    """Forward-only complex Ozaki matmul reusing real/imag slices across 4 products."""
    batch_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a_exp = a.expand(*batch_shape, a.shape[-2], a.shape[-1])
    b_exp = b.expand(*batch_shape, b.shape[-2], b.shape[-1])
    out_shape = (*batch_shape, a.shape[-2], b.shape[-1])

    ar = a_exp.real.contiguous()
    ar_sl, ar_sc = _ozaki_slice_real(ar, axis=-1, num_slices=num_slices, slice_dtype=slice_dtype)
    del ar
    ai = a_exp.imag.contiguous()
    ai_sl, ai_sc = _ozaki_slice_real(ai, axis=-1, num_slices=num_slices, slice_dtype=slice_dtype)
    del ai
    br = b_exp.real.contiguous()
    br_sl, br_sc = _ozaki_slice_real(br, axis=-2, num_slices=num_slices, slice_dtype=slice_dtype)
    del br
    bi = b_exp.imag.contiguous()
    bi_sl, bi_sc = _ozaki_slice_real(bi, axis=-2, num_slices=num_slices, slice_dtype=slice_dtype)
    del bi

    rr = _launch_ozaki_bmm_slices(
        ar_sl, ar_sc, br_sl, br_sc, num_slices, slice_dtype, out_shape, bk_override=bk_override
    )
    ii = _launch_ozaki_bmm_slices(
        ai_sl, ai_sc, bi_sl, bi_sc, num_slices, slice_dtype, out_shape, bk_override=bk_override
    )
    out_r = rr - ii
    del rr, ii

    ri = _launch_ozaki_bmm_slices(
        ar_sl, ar_sc, bi_sl, bi_sc, num_slices, slice_dtype, out_shape, bk_override=bk_override
    )
    ir = _launch_ozaki_bmm_slices(
        ai_sl, ai_sc, br_sl, br_sc, num_slices, slice_dtype, out_shape, bk_override=bk_override
    )
    del ar_sl, ar_sc, ai_sl, ai_sc, br_sl, br_sc, bi_sl, bi_sc
    out_i = ri + ir
    del ri, ir

    return torch.complex(out_r, out_i)


def _reduce_broadcast_grad(grad: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    """Sum over dimensions that were broadcast up to match output batch shape."""
    while grad.ndim > len(target_shape):
        grad = grad.sum(dim=0)
    for dim, size in enumerate(target_shape):
        if size == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim=dim, keepdim=True)
    return grad


class _OzakiCMatmulFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        num_slices: int,
        slice_dtype: OzakiSliceDtype,
    ) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        ctx.num_slices = num_slices
        ctx.slice_dtype = slice_dtype
        return _ozaki_cmatmul_raw(a, b, num_slices=num_slices, slice_dtype=slice_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b = ctx.saved_tensors
        num_slices = ctx.num_slices
        slice_dtype = ctx.slice_dtype

        grad_a = grad_b = None
        if ctx.needs_input_grad[0]:
            b_h = b.conj().transpose(-2, -1)
            grad_a_full = _ozaki_cmatmul_raw(
                grad_out, b_h, num_slices=num_slices, slice_dtype=slice_dtype
            )
            grad_a = _reduce_broadcast_grad(grad_a_full, a.shape)
        if ctx.needs_input_grad[1]:
            a_h = a.conj().transpose(-2, -1)
            grad_b_full = _ozaki_cmatmul_raw(
                a_h, grad_out, num_slices=num_slices, slice_dtype=slice_dtype
            )
            grad_b = _reduce_broadcast_grad(grad_b_full, b.shape)
        return grad_a, grad_b, None, None


def ozaki_cmatmul(
    a: torch.Tensor,
    b: torch.Tensor,
    num_slices: int = 8,
    slice_dtype: OzakiSliceDtype = "int8",
) -> torch.Tensor:
    """Differentiable complex ``complex128`` matmul via Triton Tensor-Core Ozaki."""
    if a.dtype != torch.complex128:
        a = a.to(torch.complex128)
    if b.dtype != torch.complex128:
        b = b.to(torch.complex128)
    if not torch.is_grad_enabled() or (not a.requires_grad and not b.requires_grad):
        return _ozaki_cmatmul_raw(a, b, num_slices=num_slices, slice_dtype=slice_dtype)
    return _OzakiCMatmulFn.apply(a, b, num_slices, slice_dtype)


def _csolve_refine_with_lu(
    a_f64: torch.Tensor,
    lu: torch.Tensor,
    pivots: torch.Tensor,
    rhs: torch.Tensor,
    num_refine: int,
    num_slices: int,
    slice_dtype: OzakiSliceDtype,
    adjoint: bool = False,
) -> torch.Tensor:
    """Solve ``A @ X = rhs`` (or ``A^H @ X = rhs``) using cached fp32 LU + Ozaki polish."""
    x = torch.linalg.lu_solve(lu, pivots, rhs.to(torch.complex64), adjoint=adjoint).to(
        torch.complex128
    )
    a_eff = a_f64.conj().transpose(-2, -1) if adjoint else a_f64
    for _ in range(num_refine):
        res = rhs - _ozaki_cmatmul_raw(a_eff, x, num_slices=num_slices, slice_dtype=slice_dtype)
        dx = torch.linalg.lu_solve(lu, pivots, res.to(torch.complex64), adjoint=adjoint).to(
            torch.complex128
        )
        x = x + dx
    return x


class _MixedPrecisionCSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        num_refine: int,
        num_slices: int,
        slice_dtype: OzakiSliceDtype,
    ) -> torch.Tensor:
        lu, pivots = torch.linalg.lu_factor(a.to(torch.complex64))
        x = _csolve_refine_with_lu(
            a,
            lu,
            pivots,
            b,
            num_refine=num_refine,
            num_slices=num_slices,
            slice_dtype=slice_dtype,
            adjoint=False,
        )
        ctx.save_for_backward(a, lu, pivots, x)
        ctx.num_refine = num_refine
        ctx.num_slices = num_slices
        ctx.slice_dtype = slice_dtype
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, lu, pivots, x = ctx.saved_tensors
        num_refine = ctx.num_refine
        num_slices = ctx.num_slices
        slice_dtype = ctx.slice_dtype

        grad_b = _csolve_refine_with_lu(
            a,
            lu,
            pivots,
            grad_out,
            num_refine=num_refine,
            num_slices=num_slices,
            slice_dtype=slice_dtype,
            adjoint=True,
        )
        grad_a = None
        if ctx.needs_input_grad[0]:
            x_h = x.conj().transpose(-2, -1)
            grad_a = -_ozaki_cmatmul_raw(
                grad_b, x_h, num_slices=num_slices, slice_dtype=slice_dtype
            )
        if not ctx.needs_input_grad[1]:
            grad_b = None
        return grad_a, grad_b, None, None, None


def mixed_precision_csolve(
    a: torch.Tensor,
    b: torch.Tensor,
    num_refine: int = 3,
    num_slices: int = 8,
    slice_dtype: OzakiSliceDtype = "int8",
) -> torch.Tensor:
    """Solve ``A @ X = B`` in ``complex128`` via ``complex64`` LU + Ozaki refinement."""
    if a.dtype != torch.complex128:
        a = a.to(torch.complex128)
    if b.dtype != torch.complex128:
        b = b.to(torch.complex128)
    if not torch.is_grad_enabled() or (not a.requires_grad and not b.requires_grad):
        lu, pivots = torch.linalg.lu_factor(a.to(torch.complex64))
        return _csolve_refine_with_lu(
            a,
            lu,
            pivots,
            b,
            num_refine=num_refine,
            num_slices=num_slices,
            slice_dtype=slice_dtype,
            adjoint=False,
        )
    return _MixedPrecisionCSolveFn.apply(a, b, num_refine, num_slices, slice_dtype)
