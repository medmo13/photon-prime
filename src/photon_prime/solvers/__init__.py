"""1D TE RCWA solvers for precision, speed, and eigendecomposition-free experiments."""

from photon_prime.solvers.rcwa_1d_hermitian import (
    solve_spectrum_eigh,
    transmittance_eigh,
)
from photon_prime.solvers.rcwa_1d_modefree import (
    solve_spectrum_modefree,
    transmittance_modefree,
)

__all__ = [
    "solve_spectrum_eigh",
    "transmittance_eigh",
    "solve_spectrum_modefree",
    "transmittance_modefree",
]
