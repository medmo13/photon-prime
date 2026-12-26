"""Full 3D vector (2D bi-periodic) multi-slice electrodynamics & slanted-sidewall SSP."""

try:
    from photon_prime.vector3d.materials import (
        eps_si_sellmeier,
        eps_sio2_sellmeier,
        n_si_sellmeier,
        n_sio2_sellmeier,
    )

    __all__ = [
        "eps_si_sellmeier",
        "eps_sio2_sellmeier",
        "n_si_sellmeier",
        "n_sio2_sellmeier",
    ]
except ModuleNotFoundError:
    # Isolated verification environments (e.g. Meep FDTD) may not include PyTorch.
    __all__ = []
