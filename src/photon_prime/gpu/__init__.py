"""GPU-accelerated Ozaki Tensor-Core, Mode-Free, and Multi-Layer RCWA solvers."""

from .triton_ozaki import (
    ozaki_bmm_real,
    ozaki_cmatmul,
    mixed_precision_csolve,
)
from .rcwa_torch_gpu import (
    transmittance_torch_dimer,
    solve_spectrum_torch_dimer,
    solve_rcwa_synthetic_2d_scale,
    solve_eig_baseline,
)
from .multilayer_rcwa import (
    safe_eigh,
    build_multibar_trapezoid_eps_layers,
    build_trapezoid_dimer_eps_layers,
    conic_filter_1d_periodic,
    ssp_1d_slanted_layers,
    extract_bars_from_rho,
    solve_multilayer_eigh,
    solve_multilayer_eigh_batched_corners,
    solve_multilayer_modefree,
    solve_multilayer_t0_angles,
    solve_multilayer_t0_angles_batched_corners,
    solve_multilayer_t0_angles_modefree,
    make_synthetic_2d_multilayer_inputs,
    solve_multilayer_synthetic_2d,
)

__all__ = [
    "ozaki_bmm_real",
    "ozaki_cmatmul",
    "mixed_precision_csolve",
    "transmittance_torch_dimer",
    "solve_spectrum_torch_dimer",
    "solve_rcwa_synthetic_2d_scale",
    "solve_eig_baseline",
    "safe_eigh",
    "build_multibar_trapezoid_eps_layers",
    "build_trapezoid_dimer_eps_layers",
    "conic_filter_1d_periodic",
    "ssp_1d_slanted_layers",
    "extract_bars_from_rho",
    "solve_multilayer_eigh",
    "solve_multilayer_eigh_batched_corners",
    "solve_multilayer_modefree",
    "solve_multilayer_t0_angles",
    "solve_multilayer_t0_angles_batched_corners",
    "solve_multilayer_t0_angles_modefree",
    "make_synthetic_2d_multilayer_inputs",
    "solve_multilayer_synthetic_2d",
]
