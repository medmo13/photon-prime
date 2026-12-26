"""Design export, DRC, and beam-optics helpers for photon_prime metasurfaces."""

from __future__ import annotations

import numpy as np


def convolve_gaussian_beam_rcwa(
    wavelengths_um: np.ndarray,
    angles_rad: np.ndarray,
    transmittance_by_angle: np.ndarray,
    w0_um: float,
    n_air: float = 1.0,
) -> np.ndarray:
    """Compute Parseval angular-spectrum convolved T(lambda) for a Gaussian beam waist ``w0_um``.

    Args:
        wavelengths_um: Shape ``(W,)``.
        angles_rad: Monotonic polar angles in radians, shape ``(A,)``. If all entries are
            non-negative with ``angles_rad[0] == 0.0``, even symmetry ``T(-theta) = T(+theta)``
            is applied to form the full ``[-theta_max, +theta_max]`` quadrature.
        transmittance_by_angle: Shape ``(A, W)``.
        w0_um: Incident Gaussian ``exp(-(x / w0)^2)`` field beam-waist parameter (um).
        n_air: Incident medium refractive index.

    Returns:
        Convolved transmittance ``(W,)``.
    """
    wls = np.asarray(wavelengths_um, dtype=np.float64)
    ang = np.asarray(angles_rad, dtype=np.float64)
    t_aw = np.asarray(transmittance_by_angle, dtype=np.float64)

    if ang[0] >= 0.0 and abs(ang[0]) < 1e-12:
        ang_full = np.concatenate([-ang[:0:-1], ang])
        t_full = np.concatenate([t_aw[:0:-1], t_aw], axis=0)
    else:
        ang_full = ang
        t_full = t_aw

    # Power spectral density in k_x: |E_tilde(k_x)|^2 propto exp(-0.5 * (k_x * w0)^2)
    # with Jacobian dk_x = k0 * n_air * cos(theta) d(theta).
    kx_w0 = (2.0 * np.pi * float(n_air) * float(w0_um) / wls[None, :]) * np.sin(ang_full)[:, None]
    exponent = -0.5 * np.minimum(kx_w0 * kx_w0, 700.0)
    weights = np.exp(exponent) * np.maximum(np.cos(ang_full)[:, None], 0.0)

    denom = np.trapezoid(weights, ang_full, axis=0)
    numer = np.trapezoid(weights * t_full, ang_full, axis=0)
    return numer / np.maximum(denom, 1e-30)


__all__ = ["convolve_gaussian_beam_rcwa"]
