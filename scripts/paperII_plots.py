#!/usr/bin/env python
"""
Figures of COSTURA paper II, in <project>/paperII_plots/ (figures, numbers.txt, manifest.txt).

    python scripts/paperII_plots.py                     # every figure whose inputs exist
    python scripts/paperII_plots.py --figs lA_expected  # some of them

Same conventions as make_paper_plots.py (paper I): file names are built from the configs,
nothing is globbed, and a figure with missing inputs is skipped (or drawn with what
exists) with the command that produces them in the summary. Style, colours and the
hemisphere-scan reader are imported from make_paper_plots.

Figures
  commonmask_law  (a) Delta H0 vs Var_w(ln theta_*), sources H0 and omega_c, naive mask of
                  paper I (open) and Planck common mask (filled), with one slope k each;
                  (b) Q2 power vs Var_w, simulations and prediction
                  inputs: configs/paper.toml and configs/commonmask.toml runs
  regions_maps    the region windows of the quadrants (paper-I mask) and of the horizons
                  (common mask; healpy is needed only to draw the mask)
  fg2021_bias     (a) global-fit shift p_hat - p_bar per parameter, in 1-sky sigma, for the
                  quadrants (three orders) and the horizons: simulations and Fisher;
                  (b) Delta H0 vs Var_w(ln theta_*) for these skies against the paper-I law
                  inputs: configs/quadrants.toml, configs/horizons.toml runs + predictions
  lA_expected     expected 60 deg-disc maps of the injected horizons (first order, no
                  noise): Delta H0, Delta ln l_A from FG2021 Eq. (4), and the exact one
                  input: configs/horizons.toml only (pure numpy)

Add a figure: write fig_<name>(a, report) returning the saved paths, add it to FIGS.
"""
from __future__ import annotations

import os
import sys
import time
import argparse
import importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from costura.config import FIDUCIAL, PARAM_NAMES, get_cosmo           # noqa: E402
from costura.configfile import load, run_config, region_specs, mask_path  # noqa: E402

_spec = importlib.util.spec_from_file_location("mpp", os.path.join(ROOT, "scripts",
                                                                   "make_paper_plots.py"))
mpp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mpp)
Missing, save = mpp.Missing, mpp.save
COL_W, FULL_W, LAB, ORDER, IDX = mpp.COL_W, mpp.FULL_W, mpp.LAB, mpp.ORDER, mpp.IDX

CONFIGS = dict(paper="configs/paper.toml", common="configs/commonmask.toml",
               quad="configs/quadrants.toml", hor="configs/horizons.toml")
# the permutations run by scripts/run_paper2_steps12.sh (NE NW SE SW)
QUAD_ORDERS = [["FGall", "H1", "H3", "H2"], ["H1", "FGall", "H2", "H3"],
               ["H2", "H3", "FGall", "H1"]]
DIAMETERS = (30.0, 35.0, 20.0)      # the FG2021 sizes read as diameters (Fisher only)
SRC_COL = {"H0": mpp.GEO_COL, "omch2": mpp.TH_COL}
SRC_MK = {"H0": "o", "omch2": "s"}
REG_COL = ["#b9b9b9", "#257de0", "#f47230", "#00b894"]   # rest of sky / full sky, H1, H2, H3
NUMBERS = []                        # lines of numbers.txt


class Report(mpp.Report):
    """
    make_paper_plots.Report; the run_asymmetry calls folded into a loop only when they
    differ just in --south (the quadrant / disc runs use --regions)
    """

    def commands(self):
        allc = list(dict.fromkeys(c for row in self.rows for c in row[3]))
        south = [c for c in allc if " --south " in c]
        out = [c for c in allc if c not in south and "run_prediction.py" not in c]
        groups = {}
        for c in south:
            base, s_ = c.rsplit(" --south ", 1)
            groups.setdefault(base, []).append(s_)
        for base, ss in groups.items():
            out.append(f"{base} --south {ss[0]}" if len(ss) == 1 else
                       f"for S in {' '.join(ss)}; do {base} --south $S; done")
        return out + [c for c in allc if "run_prediction.py" in c]


def note(line):
    print(line)
    NUMBERS.append(line)


# ----------------------------------------------------------------------------- inputs
class Sky:
    """
    One multi-region configuration (quadrants, discs): file names as the run scripts
    build them, and the records the figures need
    """

    def __init__(self, cfg_file, report, specs=None, **overrides):
        self.rel = cfg_file
        self.s = load(os.path.join(ROOT, cfg_file))
        self.cfg = run_config(self.s, **overrides)
        self.report = report
        self.specs = list(specs or region_specs(self.s))
        self.cosmos = [get_cosmo(x) for x in self.specs]
        self.names = [c.name or c.tag() for c in self.cosmos]
        sims = self.s["sims"]
        self.nsims = int(sims.get("nsims", self.cfg.nsims))
        sfx = "" if sims.get("cov_mode", "isotropic") == "stitched" \
            else f"_cov{sims.get('cov_mode', 'isotropic')}"
        self.suffix = sfx + ("_indepcov" if sims.get("indep_cov", False) else "")
        self.pred_cov = self.s["prediction"].get("covariance", "sims")
        self.label = "/".join(self.names)
        self.overrides = overrides

    def _flags(self):
        f = f"--config {self.rel} --regions {' '.join(self.specs)}"
        if "disc_radii_deg" in self.overrides:
            f += " --disc_radius " + " ".join(f"{r:g}" for r in self.overrides["disc_radii_deg"])
        return f

    def _tagnote(self):
        r = self.overrides.get("disc_radii_deg")
        return f" (radii {'/'.join(f'{x:g}' for x in r)})" if r else ""

    def asym_path(self):
        tag = f"{self.cfg.layout}_" + "_".join(self.names)
        return os.path.join(self.cfg.results_dir, tag,
                            f"asym_{tag}_{self.cfg.key()}{self.suffix}.npz")

    def pred_path(self):
        return os.path.join(self.cfg.results_dir, "prediction",
                            f"pred_{'_'.join(self.names)}_{self.cfg.key()}_{self.pred_cov}.npz")

    def sims(self):
        p = self.asym_path()
        if not os.path.exists(p):
            raise Missing(f"sims {self.label}{self._tagnote()}",
                          [f"python scripts/run_asymmetry.py {self._flags()}"])
        d = np.load(p)
        if int(d["nsims"]) != self.nsims:
            raise Missing(f"{self.label}: nsims={int(d['nsims'])} (config {self.nsims})")
        want = np.array([c.as_vector() for c in self.cosmos])
        if not np.allclose(np.asarray(d["region_vectors"], float), want, rtol=1e-6, atol=0):
            raise Missing(f"{self.label}: region values differ from the current presets")
        self.report.used(p)
        return sky_record(d)

    def fisher(self):
        p = self.pred_path()
        if not os.path.exists(p):
            raise Missing(f"Fisher {self.label}{self._tagnote()}",
                          [f"python scripts/run_prediction.py {self._flags()}"])
        self.report.used(p)
        d = np.load(p, allow_pickle=True)
        dp = np.asarray(d["dp_fit"] if "dp_fit" in d.files else d["dp_onestep"], float)
        sig = np.asarray(d["sigma"], float)
        return dict(dp=dp, sig=sig, z=dp / sig, var_w=float(d["var_w"]),
                    p1=float(d["power_q1"]), p2=float(d["power_q2_dnu"]),
                    lam2=float(d["lambda2"]), eps=float(d["eps"]), w=np.asarray(d["w"], float))


def sky_record(d):
    """
    asym_*.npz of any layout -> shift paired with the all-fiducial null (same seeds), as
    in paper I: dp = (fit - null fit) - (p_bar - fiducial)
    """
    fit = np.asarray(d["fit_values"], float)
    base = np.asarray(d["null_fit_values"], float)
    V = np.asarray(d["region_vectors"], float)
    w = np.asarray(d["wbar"], float)
    fid = np.asarray(d["fiducial"], float)
    pbar = w @ V
    lth = np.array([mpp._lt(v) for v in V])
    N = int(d["nsims"])
    sig = np.asarray(d["fits_null"], float).std(0, ddof=1)
    err = np.asarray(d["sigma_pair"], float) / np.sqrt(N)
    dp = (fit - base) - (pbar - fid)
    return dict(dp=dp, sig=sig, z=dp / sig, zerr=err / sig, err=err, N=N, w=w,
                var_w=float(w @ (lth - w @ lth) ** 2), eps=1.0 - float(np.sum(d["a_indep"])),
                p1=float(d["power_q1"]), p2=float(d["power_gof"]))


def hemi_law(cfg_file, report):
    """
    The H0 and omega_c runs of a hemisphere config: {source: arrays}, k with its error
    """
    st = mpp.Setup(os.path.join(ROOT, cfg_file), report)
    recs, missing, bad = st.runs()
    out, msgs = {}, []
    for n in ("H0", "omch2"):
        rr = sorted([r for r in recs.values() if r["pname"] == n], key=lambda r: r["var_w"])
        if not rr:
            continue
        x = np.array([r["var_w"] for r in rr])
        y = np.array([r["dp"][0] for r in rr])
        e = np.array([r["err_pair"][0] for r in rr])
        k = mpp.slope0(x, y)
        ke = float(np.sqrt(np.sum((x * e) ** 2)) / np.sum(x ** 2))
        out[n] = dict(x=x, y=y, e=e, k=k, ke=ke, p2=np.array([r["p2"] for r in rr]),
                      p2_semi=np.array([r["p2_semi"] for r in rr]), N=rr[0]["N"])
    want = [s for s in missing if get_cosmo(s).name and any(t in s for t in ("H0", "omc"))]
    if want:
        msgs.append(f"{cfg_file}: not run {mpp._short(want)}")
    eps = None
    if recs:
        d = np.load(st.asym_path(next(iter(recs))))
        eps = 1.0 - float(np.sum(d["a_indep"]))
    pred = None
    try:
        t, _ = st.predscan()
        pred = t
    except Missing:
        pass
    return out, eps, pred, msgs, [st.cmd_asym(s) for s in want]


# ----------------------------------------------------------------------------- figures
def fig_commonmask_law(a, report):
    naive, eps_n, _, m1, c1 = hemi_law(CONFIGS["paper"], report)
    comm, eps_c, pred_c, m2, c2 = hemi_law(CONFIGS["common"], report)
    if not comm:
        raise Missing("no common-mask runs (" + "; ".join(m2) + ")", c2)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_W, 4.9), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.35, 1]))
    xmax = 1.06 * max(np.max(v["x"]) for v in list(naive.values()) + list(comm.values())) * 1e5
    xx = np.linspace(0, xmax, 50)
    note("# step 1: the paper-I hemispheres with the Planck common mask")
    note(f"deficit eps = 1 - sum a_k: naive {eps_n if eps_n is None else f'{eps_n:.2e}'}, "
         f"common {eps_c if eps_c is None else f'{eps_c:.2e}'}")
    for n in ("H0", "omch2"):
        col, mk = SRC_COL[n], SRC_MK[n]
        for lab, D, fill, ls in (("naive", naive, "white", ":"), ("common", comm, col, "-")):
            if n not in D:
                continue
            v = D[n]
            a1.plot(xx, v["k"] * xx * 1e-5, ls, color=col, lw=0.9, zorder=1)
            a1.errorbar(v["x"] * 1e5, v["y"], yerr=v["e"], fmt=mk, color=col, mfc=fill,
                        ms=4, mew=0.8, lw=0.8, capsize=0, zorder=3)
            a2.plot(v["x"] * 1e5, v["p2"], mk, color=col, mfc=fill, ms=4, mew=0.8, zorder=3)
            note(f"k ({n} source, {lab} mask) = ({v['k'] / 1e4:+.3f} +- {v['ke'] / 1e4:.3f}) e4"
                 f"   max Q2 power (sims) = {np.max(v['p2']):.3f}")
        if n in naive and n in comm:
            note(f"k common / k naive ({n}) = {comm[n]['k'] / naive[n]['k']:.3f}")
    if pred_c is not None:
        for n in ("H0", "omch2"):
            sel = np.array([str(s) == n for s in pred_c["injected"]])
            if sel.any():
                o = np.argsort(pred_c["var_w"][sel])
                a2.plot(pred_c["var_w"][sel][o] * 1e5, pred_c["power_q2_dnu"][sel][o], "-",
                        color=SRC_COL[n], lw=0.8, alpha=0.8)
    a1.axhline(0, color=mpp.GREY, lw=0.6, zorder=0)
    a1.set_ylabel(r"$\Delta\hat H_0$ [km s$^{-1}$ Mpc$^{-1}$]")
    h = [Line2D([], [], marker=SRC_MK[n], ls="", color=SRC_COL[n], label=f"{LAB[n]} injected")
         for n in ("H0", "omch2")]
    h += [Line2D([], [], marker="o", ls=":", color="0.4", mfc="white", label="Paper I mask"),
          Line2D([], [], marker="o", ls="-", color="0.4", label=r"\textit{Planck} common mask"
                 if plt.rcParams["text.usetex"] else "Planck common mask")]
    a1.legend(handles=h, loc="lower left", fontsize=6.4)
    a2.axhline(mpp.ALPHA, color=mpp.GREY, lw=0.6, ls="--", zorder=0)
    a2.set_ylabel("power of Q2")
    a2.set_xlabel(r"${\rm Var}_w(\ln\theta_*)\ [10^{-5}]$")
    a2.set_xlim(0, xmax)
    fig.tight_layout(h_pad=0.4)
    msgs = m1 + m2
    if msgs:
        report.add("commonmask_law", "partial", "; ".join(msgs), c1 + c2)
    return save(fig, a.outdir, "commonmask_law", a.formats)


def _grid_lonlat(n_lon=720, n_lat=360):
    lon = np.linspace(-np.pi, np.pi, n_lon)          # plot longitude: x = -l
    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat)
    LON, LAT = np.meshgrid(lon, lat)
    l_deg = np.degrees(-LON) % 360.0
    b_deg = np.degrees(LAT)
    lr, br = np.radians(l_deg), np.radians(b_deg)
    vec = np.stack([np.cos(br) * np.cos(lr), np.cos(br) * np.sin(lr), np.sin(br)], -1)
    return LON, LAT, l_deg, b_deg, vec


def _windows_on_grid(cfg, l_deg, b_deg, vec):
    """
    Region windows of a layout on a lon/lat grid (same formulas as costura.masks)
    """
    bw = max(cfg.blend_width_deg, 1e-6)
    if cfg.layout == "quad":
        Wn = 0.5 * (1 + np.tanh(b_deg / bw))
        s = np.degrees(np.arcsin(np.cos(np.radians(b_deg)) *
                                 np.sin(np.radians(l_deg - cfg.naive_l0_deg))))
        We = 0.5 * (1 + np.tanh(s / bw))
        return np.array([Wn * We, Wn * (1 - We), (1 - Wn) * We, (1 - Wn) * (1 - We)])
    if cfg.layout == "discs":
        from costura.discs import disc_partition
        W = disc_partition(vec.reshape(-1, 3), cfg.disc_centers, cfg.disc_radii_deg,
                           cfg.blend_width_deg)
        return np.array([w.reshape(l_deg.shape) for w in W])
    raise ValueError(cfg.layout)


def _mask_on_grid(s, cfg, l_deg, b_deg):
    """
    Binary mask on the grid (display only, no apodization); None if it cannot be read
    """
    if cfg.naive_mask_h is not None or cfg.naive_mask_v is not None:
        m = np.ones_like(b_deg)
        if cfg.naive_mask_h is not None:
            m[np.abs(b_deg) <= cfg.naive_mask_h] = 0
        if cfg.naive_mask_v is not None:
            sv = np.degrees(np.arcsin(np.cos(np.radians(b_deg)) *
                                      np.sin(np.radians(l_deg - cfg.naive_l0_deg))))
            m[np.abs(sv) <= cfg.naive_mask_v] = 0
        return m
    try:
        import healpy as hp
        mp = hp.read_map(mask_path(s), dtype=np.float64)
        return (mp[hp.ang2pix(hp.get_nside(mp), l_deg, b_deg, lonlat=True)] >= 0.5) * 1.0
    except Exception as e:                              # no healpy or no mask file
        print(f"[regions_maps] common mask not drawn ({type(e).__name__}: {e})")
        return None


def fig_regions_maps(a, report):
    LON, LAT, l_deg, b_deg, vec = _grid_lonlat()
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.15),
                             subplot_kw=dict(projection="mollweide"))
    partial = []
    for ax, key, title in zip(axes, ("quad", "hor"), ("quadrants", "horizons")):
        s = load(os.path.join(ROOT, CONFIGS[key]))
        cfg = run_config(s)
        names = [get_cosmo(x).name for x in region_specs(s)]
        W = _windows_on_grid(cfg, l_deg, b_deg, vec)
        reg = np.argmax(W, 0).astype(float)
        cols = [REG_COL[["FGall", "H1", "H2", "H3"].index(n)] if n in ("FGall", "H1", "H2", "H3")
                else REG_COL[0] for n in names]
        m = _mask_on_grid(s, cfg, l_deg, b_deg)
        if m is None:
            partial.append(f"{title}: mask not drawn (needs healpy and the mask file)")
        img = np.ma.masked_where((m == 0) if m is not None else np.zeros_like(reg, bool), reg)
        cmap = ListedColormap(cols)
        cmap.set_bad("white")
        ax.pcolormesh(LON, LAT, img, cmap=cmap, vmin=-0.5, vmax=len(cols) - 0.5,
                      shading="auto", rasterized=True)
        ax.set_xticklabels([]); ax.set_yticklabels([])
        ax.grid(color="0.35", lw=0.3, alpha=0.5)
        ax.set_title(title, fontsize=8)
        # region names at the centre of each region
        if cfg.layout == "quad":
            pos = [(90, 40), (270, 40), (90, -40), (270, -40)]
        else:
            pos = [(30, 55)] + [tuple(c) for c in cfg.disc_centers]
        for (l, b), n in zip(pos, names):
            ax.text(-np.radians(((l + 180) % 360) - 180), np.radians(b),
                    "full sky" if n == "FGall" else n, ha="center", va="center",
                    fontsize=6.5, color=mpp.INK)
    fig.tight_layout(w_pad=0.5)
    if partial:
        report.add("regions_maps", "partial", "; ".join(partial))
    return save(fig, a.outdir, "regions_maps", a.formats)


def fig_fg2021_bias(a, report):
    skies, partial, cmds = [], [], []
    for i, order in enumerate(QUAD_ORDERS):
        skies.append((f"quadrants {i + 1}", Sky(CONFIGS["quad"], report, specs=order), "q", i))
    skies.append(("horizons", Sky(CONFIGS["hor"], report), "h", 0))
    diam = Sky(CONFIGS["hor"], report, disc_radii_deg=DIAMETERS)
    rows = []
    for name, sky, kind, i in skies:
        r = dict(name=name, kind=kind, i=i, sims=None, fisher=None)
        for what in ("sims", "fisher"):
            try:
                r[what] = getattr(sky, what)()
            except Missing as e:
                partial.append(str(e)); cmds += e.cmds
        rows.append(r)
    try:
        rows.append(dict(name="horizons, sizes as diameters", kind="d", i=0, sims=None,
                         fisher=diam.fisher()))
    except Missing as e:
        partial.append(str(e)); cmds += e.cmds
    if not any(r["sims"] or r["fisher"] for r in rows):
        raise Missing("no FG2021 run yet", cmds)

    # paper-I law, for panel (b)
    law = {}
    for key in ("common", "paper"):
        try:
            L = hemi_law(CONFIGS[key], report)[0]
            law = law or {n: v["k"] for n, v in L.items()}
        except Missing:
            pass

    QCOL = ["#257de0", "#1a5aa6", "#7fb2ee"]
    style = dict(q=lambda i: (QCOL[i], "o"), h=lambda i: ("#f47230", "s"),
                 d=lambda i: ("#9a7a10", "D"))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_W, 5.7),
                                 gridspec_kw=dict(height_ratios=[1.2, 1]))
    xs = np.arange(len(ORDER))
    nrow = len(rows)
    for j, r in enumerate(rows):
        col, mk = style[r["kind"]](r["i"])
        off = (j - (nrow - 1) / 2) * 0.12
        idx = [IDX[n] for n in ORDER]
        if r["sims"]:
            S = r["sims"]
            a1.errorbar(xs + off, S["z"][idx], yerr=S["zerr"][idx], fmt=mk, color=col, ms=4,
                        mew=0.6, mec="white", lw=0.8, capsize=0, zorder=3, label=r["name"])
        if r["fisher"]:
            Fz = r["fisher"]["z"]
            a1.plot(xs + off, Fz[idx], mk, color=col, mfc="none", ms=6.5, mew=0.8, zorder=2,
                    label=None if r["sims"] else r["name"])
    a1.axhline(0, color=mpp.GREY, lw=0.6, zorder=0)
    a1.set_xticks(xs)
    a1.set_xticklabels([LAB[n] for n in ORDER])
    a1.set_ylabel(r"$(\hat p-\bar p)/\sigma_{\rm 1\,sky}$")
    h, l_ = a1.get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ls="", color="0.4", mfc="none", ms=6.5, label="Fisher"))
    a1.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=5.8,
              ncol=3, columnspacing=0.8, handletextpad=0.3, borderaxespad=0)

    # (b) Delta H0 against Var_w, with the paper-I law
    note("\n# step 2: FG2021 cosmologies in quadrants and horizons")
    note(f"{'sky':<32} {'Var_w':>9} {'eps':>9} {'dH0 sims':>16} {'dH0 Fisher':>10} "
         f"{'k_H0 Var_w':>10} {'k_wc Var_w':>10} {'Q1':>6} {'Q2 sims':>7} {'Q2 Fisher':>9}")
    vmax = 0.0
    for r in rows:
        col, mk = style[r["kind"]](r["i"])
        S, Fi = r["sims"], r["fisher"]
        vw = (S or Fi)["var_w"]
        vmax = max(vmax, vw)
        if S:
            a2.errorbar(vw * 1e5, S["dp"][0], yerr=S["err"][0], fmt=mk, color=col, ms=4,
                        mew=0.6, mec="white", lw=0.8, capsize=0, zorder=3)
        if Fi:
            a2.plot(Fi["var_w"] * 1e5, Fi["dp"][0], mk, color=col, mfc="none", ms=6.5,
                    mew=0.8, zorder=2)
        kh = law.get("H0", np.nan) * vw
        kc = law.get("omch2", np.nan) * vw
        note(f"{r['name']:<32} {vw:9.3e} {((S or Fi)['eps']):9.2e} "
             + (f"{S['dp'][0]:+8.3f} +- {S['err'][0]:.3f}" if S else f"{'-':>16}")
             + (f" {Fi['dp'][0]:+10.3f}" if Fi else f" {'-':>10}")
             + f" {kh:+10.3f} {kc:+10.3f}"
             + f" {(S or Fi)['p1']:6.3f}"
             + (f" {S['p2']:7.3f}" if S else f" {'-':>7}")
             + (f" {Fi['p2']:9.3f}" if Fi else f" {'-':>9}"))
    xx = np.linspace(0, 1.15 * vmax * 1e5 if vmax > 0 else 1, 50)
    for n in ("H0", "omch2"):
        if n in law:
            a2.plot(xx, law[n] * xx * 1e-5, "-" if n == "H0" else "--", color=SRC_COL[n],
                    lw=0.8, zorder=1, label=rf"Paper I, {LAB[n]} source")
    a2.axhline(0, color=mpp.GREY, lw=0.6, zorder=0)
    a2.set_xlim(0, xx[-1])
    a2.set_xlabel(r"${\rm Var}_w(\ln\theta_*)\ [10^{-5}]$")
    a2.set_ylabel(r"$\Delta\hat H_0$ [km s$^{-1}$ Mpc$^{-1}$]")
    if law:
        a2.legend(loc="lower left", fontsize=6.2)
    fig.tight_layout(h_pad=0.6)
    if partial:
        report.add("fg2021_bias", "partial", "missing: " + "; ".join(partial), cmds)
    return save(fig, a.outdir, "fg2021_bias", a.formats)


def fig_lA_expected(a, report):
    from observational.injection_truth import expected_disc_maps
    s = load(os.path.join(ROOT, CONFIGS["hor"]))
    cfg = run_config(s)
    obs = s["observational"]
    cosmos = [get_cosmo(x) for x in region_specs(s)]
    V = np.array([c.as_vector() for c in cosmos])
    rad = float(obs.get("disc_radius_deg", 30.0))
    mask, msg = None, "full sky (no healpy / mask file)"
    try:
        import healpy as hp
        mp = hp.read_map(mask_path(s), dtype=np.float64)
        mask = (hp.ud_grade(mp, 64) >= 0.5) * 1.0
        msg = ""
    except Exception as e:
        print(f"[lA_expected] mask not used ({type(e).__name__})")
    r = expected_disc_maps(cfg.disc_centers, cfg.disc_radii_deg, cfg.blend_width_deg, V,
                           nside_disc=4, disc_radius_deg=rad, nside_pix=64, mask=mask,
                           method=obs.get("theta_method", "hs96"),
                           a_h=obs.get("fg_eq4_a_h", 1.0), a_m=obs.get("fg_eq4_a_m", 0.59))
    vec = r["disc_vec"]
    x = -np.arctan2(vec[:, 1], vec[:, 0])
    y = np.arcsin(np.clip(vec[:, 2], -1, 1))
    vl = max(np.abs(r["dln_lA_eq4"]).max(), np.abs(r["dln_lA_exact"]).max())
    panels = [(r["dH0"], r"$\Delta H_0$ [km s$^{-1}$ Mpc$^{-1}$]", np.abs(r["dH0"]).max()),
              (r["dln_lA_eq4"], r"$\Delta\ln\ell_A$, Eq. (4) of FG2021", vl),
              (r["dln_lA_exact"], r"$\Delta\ln\ell_A$ exact, same scale", vl),
              (r["dln_lA_exact"], r"$\Delta\ln\ell_A$ exact, own scale",
               np.abs(r["dln_lA_exact"]).max() or 1.0)]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.1), subplot_kw=dict(projection="mollweide"))
    for ax, (val, title, vmax) in zip(axes.ravel(), panels):
        sc = ax.scatter(x, y, c=val, s=26, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                        edgecolors="none", rasterized=True)
        for (l, b), lab in zip(cfg.disc_centers, cfg.disc_labels):
            ax.text(-np.radians(((l + 180) % 360) - 180), np.radians(b), lab, ha="center",
                    va="center", fontsize=7, fontweight="bold", color=mpp.INK)
        ax.set_xticklabels([]); ax.set_yticklabels([])
        ax.grid(color="0.5", lw=0.3, alpha=0.5)
        ax.set_title(title, fontsize=8)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.04, fraction=0.05,
                          aspect=35)
        cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    c4 = np.corrcoef(r["dln_lA_eq4"], r["dH0"])[0, 1]
    ce = np.corrcoef(r["dln_lA_exact"], r["dH0"])[0, 1]
    note("\n# l_A: expected 60 deg-disc maps of the injected horizons (first order)")
    note(f"rms dln l_A: Eq. (4) {np.std(r['dln_lA_eq4']):.3e}, exact {np.std(r['dln_lA_exact']):.3e}"
         f" (ratio {np.std(r['dln_lA_eq4']) / np.std(r['dln_lA_exact']):.1f});"
         f"  corr with dH0: Eq. (4) {c4:+.2f}, exact {ce:+.2f}")
    if msg:
        report.add("lA_expected", "partial", msg)
    return save(fig, a.outdir, "lA_expected", a.formats)


FIGS = {"commonmask_law": fig_commonmask_law, "regions_maps": fig_regions_maps,
        "fg2021_bias": fig_fg2021_bias, "lA_expected": fig_lA_expected}


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--figs", nargs="+", default=list(FIGS), choices=list(FIGS))
    p.add_argument("--outdir", default=os.path.join(ROOT, "paperII_plots"))
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    p.add_argument("--usetex", action="store_true")
    a = p.parse_args(argv)
    mpp.set_style(a.usetex)
    os.makedirs(a.outdir, exist_ok=True)
    report, made = Report(), []
    for name in a.figs:
        try:
            paths = FIGS[name](a, report)
            made += paths
            if not any(r[0] == name for r in report.rows):
                report.add(name, "ok", ", ".join(os.path.basename(x) for x in paths))
        except Missing as e:
            report.add(name, "skipped", str(e), e.cmds)
            plt.close("all")
    with open(os.path.join(a.outdir, "numbers.txt"), "w") as f:
        f.write(f"# numbers of paper II, scripts/paperII_plots.py, {time.strftime('%Y-%m-%d %H:%M')}\n")
        f.write("\n".join(NUMBERS) + "\n")
    with open(os.path.join(a.outdir, "manifest.txt"), "w") as f:
        f.write(f"# made by scripts/paperII_plots.py on {time.strftime('%Y-%m-%d %H:%M')}\n\n")
        for fig, status, msg, cmds in report.rows:
            f.write(f"{fig:<16} {status:<8} {msg}\n")
        if report.commands():
            f.write("\n## to produce the missing inputs\n" + "\n".join(report.commands()) + "\n")
        f.write("\n## inputs read\n" + "\n".join(os.path.relpath(x, ROOT)
                                                for x in report.inputs) + "\n")
    report.summary()
    return 0 if all(r[1] != "skipped" for r in report.rows) else 1


if __name__ == "__main__":
    sys.exit(main())
