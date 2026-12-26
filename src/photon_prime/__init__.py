"""photon_prime: Fabrication-robust differentiable inverse design for nonlocal / q-BIC metasurfaces."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

__version__ = "0.1.0"
