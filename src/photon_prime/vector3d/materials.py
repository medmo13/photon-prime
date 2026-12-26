"""Analytical dispersive optical constants for crystalline Si and fused silica (SiO2).

Implements validated NIR Sellmeier dispersion relations:
- Silicon (c-Si): Salzberg & Villa (1957) / Li (1980) 3-term Sellmeier relation
  valid over 1.2--2.0 um, yielding n_Si(1.55 um) ~= 3.4777.
- Fused silica (SiO2): Malitson (1965) 3-term Sellmeier relation,
  yielding n_SiO2(1.55 um) ~= 1.4440.
"""

from __future__ import annotations

import torch


def _as_wl_tensor(wavelength_um: float | torch.Tensor, ref: torch.Tensor | None = None) -> torch.Tensor:
    if isinstance(wavelength_um, torch.Tensor):
        return wavelength_um
    dtype = ref.dtype if ref is not None else torch.float64
    device = ref.device if ref is not None else "cpu"
    return torch.as_tensor(wavelength_um, dtype=dtype, device=device)


def eps_si_sellmeier(
    wavelength_um: float | torch.Tensor,
    kappa_eff: float = 0.0,
) -> torch.Tensor:
    """Return complex relative permittivity of crystalline silicon via Sellmeier fit.

    Args:
        wavelength_um: Vacuum wavelength(s) in micrometers.
        kappa_eff: Optional effective extinction coefficient capturing free-carrier
            or surface-scattering optical loss (``n_complex = n + i * kappa_eff``).
    """
    lam = _as_wl_tensor(wavelength_um)
    lam2 = lam * lam
    eps_real = (
        1.0
        + 10.6684293 * lam2 / (lam2 - 0.301516485**2)
        + 0.0030434748 * lam2 / (lam2 - 1.13475115**2)
        + 1.54133408 * lam2 / (lam2 - 1104.0**2)
    )
    if kappa_eff == 0.0:
        return eps_real
    n_real = torch.sqrt(eps_real.clamp(min=1.0))
    n_complex = n_real + 1j * float(kappa_eff)
    return n_complex * n_complex


def n_si_sellmeier(wavelength_um: float | torch.Tensor) -> torch.Tensor:
    """Return real refractive index of crystalline silicon in the NIR."""
    return torch.sqrt(eps_si_sellmeier(wavelength_um, kappa_eff=0.0).real)


def eps_sio2_sellmeier(
    wavelength_um: float | torch.Tensor,
    kappa_eff: float = 0.0,
) -> torch.Tensor:
    """Return complex relative permittivity of fused silica via Malitson Sellmeier fit."""
    lam = _as_wl_tensor(wavelength_um)
    lam2 = lam * lam
    eps_real = (
        1.0
        + 0.6961663 * lam2 / (lam2 - 0.0684043**2)
        + 0.4079426 * lam2 / (lam2 - 0.1162414**2)
        + 0.8974794 * lam2 / (lam2 - 9.896161**2)
    )
    if kappa_eff == 0.0:
        return eps_real
    n_real = torch.sqrt(eps_real.clamp(min=1.0))
    n_complex = n_real + 1j * float(kappa_eff)
    return n_complex * n_complex


def n_sio2_sellmeier(wavelength_um: float | torch.Tensor) -> torch.Tensor:
    """Return real refractive index of fused silica in the NIR."""
    return torch.sqrt(eps_sio2_sellmeier(wavelength_um, kappa_eff=0.0).real)
