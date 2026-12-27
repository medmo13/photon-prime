"""GPU-accelerated Ozaki Tensor-Core, Mode-Free, and Multi-Layer RCWA solvers."""

from .multilayer_rcwa import (
    build_multibar_trapezoid_eps_layers,
    build_trapezoid_dimer_eps_layers,
    conic_filter_1d_periodic,
    extract_bars_from_rho,
    make_synthetic_2d_multilayer_inputs,
    safe_eigh,
    solve_multilayer_eigh,
    solve_multilayer_eigh_batched_corners,
    solve_multilayer_modefree,
    solve_multilayer_synthetic_2d,
    solve_multilayer_t0_angles,
    solve_multilayer_t0_angles_batched_corners,
    solve_multilayer_t0_angles_modefree,
    ssp_1d_slanted_layers,
)
from .rcwa_torch_gpu import (
    solve_eig_baseline,
    solve_rcwa_synthetic_2d_scale,
    solve_spectrum_torch_dimer,
    transmittance_torch_dimer,
)
from .triton_ozaki import (
    mixed_precision_csolve,
    ozaki_bmm_real,
    ozaki_cmatmul,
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
