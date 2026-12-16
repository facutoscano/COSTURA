"""
COSTURA: COSmological Tests Using Regionally Assigned parameters.

Builds CMB temperature skies whose regions (hemispheres, quadrants or discs) have
different LambdaCDM parameters, fits them with a single isotropic LambdaCDM, and
predicts the result analytically (Fisher). See README.md.

Modules
-------
config      cosmologies (fiducial, presets, custom), RunConfig
configfile  reads configs/*.toml
theory      CAMB spectra
masks       masks and region windows
spectra     NaMaster bandpowers
sims        cached simulations of mixed and isotropic skies
likelihood  chi^2 and Minuit fit
response    Jacobian and linear (Gauss-Newton) fit
expected    exact ensemble mean of a mixed sky
analysis    per-sky fits, detection tests Q1 and Q2
acoustic    theta_* and its derivatives
fisher      analytic prediction (pure numpy)
prediction  analytic prediction of a configuration (CAMB + NaMaster)
injections  theta_*-preserving cosmologies
"""

from .config import (
    Cosmology, RunConfig, FIDUCIAL, PRESETS, LAYOUTS,
    PARAM_NAMES, PARAM_LABELS, cosmo_from_fit, get_cosmo,
)

__all__ = [
    "Cosmology", "RunConfig", "FIDUCIAL", "PRESETS",
    "PARAM_NAMES", "PARAM_LABELS", "cosmo_from_fit", "LAYOUTS", "get_cosmo",
]
