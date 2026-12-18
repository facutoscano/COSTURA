# COSTURA

**COS**mological **T**ests **U**sing **R**egionally **A**ssigned parameters.

What does a single ΛCDM fit to the whole CMB sky return when different regions of the
sky have different cosmological parameters, and would the fit notice?

COSTURA builds CMB temperature skies whose regions (two hemispheres, four quadrants or
discs) carry known, different ΛCDM parameters, fits them with one isotropic ΛCDM as a
standard analysis would, and compares the result with an analytic (Fisher) prediction.
It is the code of Toscano et al. (2027, in prep.).

## What it computes

- **First order.** The global fit returns the weighted mean of the regions,
  p̄ = Σ_k w_k p_k, with w_k the pseudo-C_ℓ weight of each region.
- **Second order.** Mixing different acoustic scales θ\* smears the acoustic peaks.
  The fit absorbs this along one direction (H0↓, ω_b↓, ω_c↑, n_s↓, A_s↑), whatever the
  sign of the asymmetry, with ΔĤ0 = k Var_w(ln θ\*) and k ≈ −2×10⁴ km/s/Mpc for TT.
- **Detectability.** χ² tests against the fiducial model (Q1) and against the best fit
  (Q2), and separate fits of the regions.
- **Analytic prediction.** All of the above without simulations, optionally with a free
  lensing amplitude A_L, or for TT+TE+EE with white noise.

Parameters are fitted in the basis [H0, ω_b, ω_c, n_s, 10⁹ A_s e^{−2τ}] with τ fixed.

## Installation

```bash
git clone https://github.com/facutoscano/COSTURA.git
cd COSTURA
conda env create -f environment.yml      # healpy, CAMB, NaMaster, iminuit
conda activate costura
python -m pytest tests                   # ~1 min, no simulations needed
```

## Configuration: one file

Everything is set in **`configs/paper.toml`**: paths, geometry (resolution, binning,
mask), sky layout and the cosmology of each region, simulations and predictions. Every
section is commented. Before the first run, check:

- `[paths]`: where results and the cache go (default: `results/` and `cache/` in the
  project folder). The Planck common mask is only needed with `mask = "common"`.
- `[sims] n_threads`: number of CPUs used to generate simulations.

Every script takes `--config`, and a command-line flag overrides the file:

```bash
python scripts/run_asymmetry.py --config configs/paper.toml --south 74H0
```

Other setups start from this file and change only a few keys, with
`base = "paper.toml"` at the top (see `configs/discs.toml`), so the paths are written
once. An unknown key stops the run and names it.

A cosmology can be written as:

| Kind | Example |
|---|---|
| preset (list in `costura/config.py`) | `fiducial` (Planck PR3 TT+lowE), `74H0`, `1110omc` |
| custom | `custom:H0=70,ns=0.95,name=mine` |
| random | `random:7` |

`--south` sets the cosmology of hemisphere 2; hemisphere 1 is `regions[0]` of the file.

## Quick start

```bash
# 1. null test: the same cosmology in both hemispheres
python scripts/run_validation.py --config configs/paper.toml

# 2. one mixed sky: H0 = 74 in hemisphere 2 (1000 simulations)
python scripts/run_asymmetry.py --config configs/paper.toml --south 74H0

# 3. the analytic prediction of the same sky (no simulations)
python scripts/run_prediction.py --config configs/paper.toml --south 74H0
```

Each run writes `results/<hemisphere1>_<hemisphere2>/asym_*.{npz,log,pdf}`; the log
starts with the date, host and exact command. Simulated bandpowers are cached in
`cache/` with a hash of the parameter values, so they are generated once and reused
by every later run. Generating 1000 skies at N_side = 1024 takes about 1.5 h on 80
cores; with the cache, a run takes 1–2 h (the nonlinear fits call CAMB serially).

## Reproducing paper 1

```bash
bash scripts/run_paper1.sh                   # on one machine
bash scripts/slurm/submit_paper1.sh          # on a SLURM cluster, one job per run
```

This runs the validation, the 25 cosmologies of `[prediction] scan`, the analytic
predictions, and then writes the figures (`paper_plots/`), the tables
(`paper_plots/tables/*.tex`) and every number quoted in the text
(`paper_plots/tables/numbers.txt`). `paper_plots/manifest.txt` lists the inputs of each
figure.

## Paper 2 (in progress)

```bash
bash scripts/run_paper2_steps12.sh all             # on one machine
bash scripts/slurm/submit_paper2_steps12.sh        # on a SLURM cluster
python scripts/paperII_plots.py                     # figures -> paperII_plots/
```

Step 1 repeats the paper-1 hemispheres with the Planck common mask
(`configs/commonmask.toml`). Step 2 puts the FG2021 cosmologies in four quadrants
(`configs/quadrants.toml`) and in discs that follow the horizons (`configs/horizons.toml`).
These runs generate new simulations; the scripts start each geometry with one job that
creates its caches, because two jobs writing the same cache file at once corrupt it.

## Other setups

- **Quadrants:** `--layout quad --regions fiducial 74H0 fiducial fiducial`.
- **Discs** (the FG2021 horizons): `--config configs/discs.toml`.
- **Polarization** (prediction only): `run_prediction.py --spectra TT TE EE`, optionally
  `--noise planck`.
- **θ\*-preserving cosmologies:** `scripts/make_theta_presets.py`, then
  `1110omc_thfix`, `1110omc_thmatch` as regions.
- **Inverse problem:** `scripts/solve_region.py` finds the cosmology a region needs for
  the global fit to return a target.
- **Real data:** maps of θ\* from disc-by-disc fits, see `observational/README.md`.

## Code layout

```
configs/        paper.toml (the configuration), discs.toml, theta_presets.json
costura/        the package
  config, configfile     cosmologies, presets, reading the configuration
  theory, masks, spectra CAMB spectra, masks and region windows, NaMaster bandpowers
  sims                   cached simulations of mixed and isotropic skies
  likelihood, response   Minuit fit and linear (Gauss-Newton) fit
  expected, analysis     exact mean of a mixed sky; per-sky fits and tests Q1, Q2
  acoustic               θ* and its derivatives
  fisher, prediction     analytic prediction (fisher.py is pure numpy and unit-tested)
scripts/        run_* (computations), plot_* and make_paper_* (figures, tables)
observational/  θ* maps of the real sky (own README)
tests/          pytest suite on a toy spectrum (no CAMB or NaMaster runs)
```

## Citation

If you use COSTURA, please cite Toscano et al. (2027, in prep.).

## References

- Fosalba & Gaztañaga (2021), MNRAS 504, 5840 (FG2021), [arXiv:2011.00910](https://arxiv.org/abs/2011.00910)
- Toscano et al. (2025), PRD 111, 083528 (T2025), [arXiv:2410.24026](https://arxiv.org/abs/2410.24026)
- NaMaster: Alonso et al. (2019), MNRAS 484, 4127
- CAMB: Lewis, Challinor & Lasenby (2000), ApJ 538, 473
