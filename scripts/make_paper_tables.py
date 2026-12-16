#!/usr/bin/env python
"""
Tables and quoted numbers of paper 1, from the SAME inputs as make_paper_plots.py.

    python scripts/make_paper_tables.py                       # configs/paper.toml
    python scripts/make_paper_tables.py --config other.toml

Writes to <project>/paper_plots/tables/ (or --outdir):
  tab_c.tex        second-order coefficients c_ij, simulations and Fisher, for the two
                   sources that move theta_* (same fit c x^2 + d x^3 as fig5)
  tab_scan.tex     the scan: x, Var_w, paired Delta H0 (sims +- error of the mean, Fisher),
                   power of Q1 and Q2 (sims and the prediction drawn in fig7)
  tab_fisher.tex   slopes k (sims, Fisher with the simulated and the Gaussian covariance),
                   lambda_2 / Var_w^2, and the A_L-free block (fig9)
  numbers.txt      every number quoted in the text, with where it comes from

The tables are \\input{} in main.tex, so a rerun updates the paper. The regions are
called hemisphere 1 (fiducial) and hemisphere 2 (shifted); never North/South.
"""
from __future__ import annotations

import os
import sys
import argparse
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_paper_plots as mpp                                          # noqa: E402
from hemcosmo.config import get_cosmo, PARAM_NAMES                      # noqa: E402
from hemcosmo.acoustic import sensitivities                             # noqa: E402

ROOT = mpp.ROOT
ORDER = mpp.ORDER                                      # H0, omch2, ombh2, ns, As_tau
LAB, SYM, FMT = mpp.LAB, mpp.SYM, mpp.FMT
SOURCES = ("H0", "omch2")                              # the two sources that move theta_*
# runs listed in tab:scan (the rest are in the figures); empty = all
SCAN_ROWS = ["62H0", "65H0", "68.5H0", "71H0", "74H0",
             "1110omc", "1150omc", "1262omc", "1302omc",
             "215omb", "227omb", "092ns", "100ns", "200As", "216As"]


def _err(e):
    """error of the mean with one significant digit (the paired errors go down to 1e-4)"""
    if not np.isfinite(e) or e <= 0:
        return "0"
    d = max(3, int(-np.floor(np.log10(e))))
    return f"{e:.{d}f}"


def run_label(r):
    n = r["pname"]
    v = FMT[n].format(r["south"][r["inj"]])
    return rf"${'10^9' if n == 'As_tau' else ''}{SYM[n]}={v}$"


def slope_err(x, y, e):
    """
    Least-squares slope through the origin (as fig6) and its error from the errors of y
    """
    x, y, e = map(lambda z: np.asarray(z, float), (x, y, e))
    k = float((x * y).sum() / (x ** 2).sum())
    return k, float(np.sqrt((x ** 2 * e ** 2).sum()) / (x ** 2).sum())


def fisher_records(st, t, sref):
    """
    {name: dict(x, var_w, dp (paired zero-noise fit, or one step), lam2, ...)} from a scan
    """
    fid = st.north.as_vector()
    dp = t["dp_fit"] if "dp_fit" in t else t["dp_onestep"]
    out = {}
    for k, s in enumerate(t["souths"]):
        s = str(s)
        v = get_cosmo(s).as_vector()
        diff = ~np.isclose(v, fid, rtol=1e-9, atol=0)
        if diff.sum() != 1:
            continue
        i = int(np.argmax(diff))
        out[s] = dict(pname=PARAM_NAMES[i], inj=i, delta=float(v[i] - fid[i]),
                      x=float((v[i] - fid[i]) / sref[i]), var_w=float(t["var_w"][k]),
                      dp=np.asarray(dp[k], float), onestep=np.asarray(t["dp_onestep"][k]),
                      lam1=float(t["lambda1"][k]), lam2=float(t["lambda2"][k]),
                      dnu=float(t["dnu_trace"][k]),
                      AL=(np.asarray(t["ext_Alens_dp"][k]) if "ext_Alens_dp" in t else None),
                      sigAL=(float(t["ext_Alens_sigma"][k, -1]) if "ext_Alens_sigma" in t
                             else np.nan),
                      z_theta=(float(t["patch_z_theta"][k]) if "patch_z_theta" in t
                               else np.nan))
    return out


def q_pred(r, f):
    """
    The prediction of fig7: noncentral chi^2 at the empirical null threshold of the run
    """
    p1 = stats.ncx2.sf(r["q1_emp"], r["nb"], max(f["lam1"], 1e-12))
    p2 = stats.ncx2.sf(r["q2_emp"] * r["nu"] / (r["nu"] + f["dnu"]), r["nu"],
                       max(f["lam2"], 1e-12))
    return float(p1), float(p2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "paper.toml"))
    p.add_argument("--outdir", default=os.path.join(ROOT, "paper_plots", "tables"))
    p.add_argument("--rows", nargs="*", default=SCAN_ROWS,
                   help="runs of tab:scan (default: a representative subset; none = all)")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    report = mpp.Report()
    st = mpp.Setup(a.config, report)
    recs, missing, bad = st.runs()
    if missing or bad:
        print(f"[tables] WARNING: runs missing {missing} / inconsistent {bad}: tables are "
              f"incomplete; see make_paper_plots.py for the commands")
    R = {r["name"]: r for r in recs.values()}
    sref = next(iter(R.values()))["sref"]
    fid = st.north.as_vector()
    N = next(iter(R.values()))["N"]

    # Fisher scans: the paper covariance (config) and, if present, the Gaussian one
    t_main, _ = st.predscan()
    F = fisher_records(st, t_main, sref)
    t_gauss = None
    if st.pred_cov != "gaussian":
        pg = st.predscan_path().replace(f"_{st.pred_cov}.npz", "_gaussian.npz")
        if os.path.exists(pg):
            t_gauss = dict(np.load(pg))
    FG = fisher_records(st, t_gauss, sref) if t_gauss is not None else {}
    nums = []

    def note(key, val, src):
        nums.append(f"{key:<46} {val:<32} {src}")

    # ------------------------------------------------------------------ tab_c
    def c_of(get, src, j):
        rr = [r for r in get if r["pname"] == src]
        x = np.array([r["x"] for r in rr])
        y = np.array([r["y"][j] for r in rr])
        return mpp.fit_even_odd(x, y)[0]

    sims_pts = [dict(pname=r["pname"], x=r["x"], y=(r["fit"] - r["pred1"]) / sref)
                for r in R.values()]                                       # = fig5
    fis_pts = [dict(pname=f["pname"], x=f["x"], y=f["dp"] / sref) for f in F.values()]
    c_s = {s: [c_of(sims_pts, s, IDX) for IDX in map(PARAM_NAMES.index, ORDER)]
           for s in SOURCES + ("ombh2",)}
    c_f = {s: [c_of(fis_pts, s, IDX) for IDX in map(PARAM_NAMES.index, ORDER)]
           for s in SOURCES + ("ombh2",)}
    L = [r"\begin{table}[t]",
         r"\caption{Second-order coefficients $c_{ij}$ of \cref{eq:cij} of each fitted parameter "
         r"(rows) for the two sources that move $\thst$, measured in the simulations (Sims) and "
         r"predicted with the simulated covariance (Fisher, Sec.~\ref{sec:fisher}).}",
         r"\label{tab:c}", r"\begin{ruledtabular}", r"\begin{tabular}{lrrrr}",
         r" & \multicolumn{2}{c}{$H_0$ source} & \multicolumn{2}{c}{$\omega_c$ source}\\",
         r"fitted & Sims & Fisher & Sims & Fisher\\", r"\hline"]
    for j, n in enumerate(ORDER):
        L.append(f"{LAB[n]:<22} & ${c_s['H0'][j]:+.4f}$ & ${c_f['H0'][j]:+.4f}$ & "
                 f"${c_s['omch2'][j]:+.4f}$ & ${c_f['omch2'][j]:+.4f}$\\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    open(os.path.join(a.outdir, "tab_c.tex"), "w").write("\n".join(L) + "\n")

    gH, gb, gc = sensitivities(*fid[:3])
    gs = {"H0": gH * sref[0], "omch2": gc * sref[2], "ombh2": gb * sref[1]}
    exp_c, exp_b = (gs["omch2"] / gs["H0"]) ** 2, (gs["ombh2"] / gs["H0"]) ** 2
    jH = ORDER.index("H0")
    note("strength ratio expected (g s)^2 H0:wc:wb", f"1 : {exp_c:.2f} : {exp_b:.2f}", "sensitivities x sigma_1sky")
    note("strength ratio measured c_HH  H0:wc:wb",
         f"1 : {c_s['omch2'][jH] / c_s['H0'][jH]:.2f} : {c_s['ombh2'][jH] / c_s['H0'][jH]:.2f}",
         "tab_c / fig5 (fitted H0 column)")
    note("max |c_sims - c_Fisher| / |c_sims| (H0, wc)",
         f"{max(abs(c_s[s][j] - c_f[s][j]) / abs(c_s[s][j]) for s in SOURCES for j in range(5)):.3f}",
         "tab_c")
    eta = np.asarray(next(iter(R.values()))["eta"] if "eta" in next(iter(R.values())) else [np.nan])
    # ------------------------------------------------------------------ k, lambda_2, A_L
    ks, kf, kg, l2s, l2f, ALf = {}, {}, {}, {}, {}, {}
    for s in SOURCES:
        rr = [r for r in R.values() if r["pname"] == s]
        ks[s] = slope_err([r["var_w"] for r in rr], [r["dp"][0] for r in rr],
                          [r["err_pair"][0] for r in rr])
        ff = [f for f in F.values() if f["pname"] == s and f["var_w"] > 0]
        kf[s] = mpp.slope0([f["var_w"] for f in ff], [f["dp"][0] for f in ff])
        gg = [f for f in FG.values() if f["pname"] == s and f["var_w"] > 0]
        kg[s] = mpp.slope0([f["var_w"] for f in gg], [f["dp"][0] for f in gg]) if gg else np.nan
        # lambda_2 = c (Var_w / 1e-5)^2: sims (minus the MC floor nu/N) and Fisher
        u = np.array([(r["var_w"] / 1e-5) ** 2 for r in rr])
        l2s[s] = mpp.slope0(u, [r["lam2"] for r in rr])
        l2f[s] = mpp.slope0([(f["var_w"] / 1e-5) ** 2 for f in ff], [f["lam2"] for f in ff])
        if ff and ff[0]["AL"] is not None:                        # = fig9 (one step)
            vw = [f["var_w"] for f in ff]
            k_fix = mpp.slope0(vw, [f["onestep"][0] for f in ff])
            k_free = mpp.slope0(vw, [f["AL"][0] for f in ff])
            ALf[s] = dict(k_fix=k_fix, k_free=k_free, absorbed=1 - k_free / k_fix,
                          dAL=mpp.slope0(vw, [f["AL"][-1] for f in ff]),
                          max_dAL=max(f["AL"][-1] for f in ff),
                          max_dAL_sig=max(f["AL"][-1] / f["sigAL"] for f in ff))
    for s in SOURCES:
        note(f"k sims ({s})", f"({ks[s][0] / 1e4:+.3f} +- {ks[s][1] / 1e4:.3f}) e4", "fig6a, paired, slope through 0")
        note(f"k Fisher, paper covariance ({s})", f"{kf[s] / 1e4:+.2f} e4", "zero-noise fit, paired")
        if np.isfinite(kg[s]):
            note(f"k Fisher, Gaussian covariance ({s})", f"{kg[s] / 1e4:+.2f} e4", "zero-noise fit, paired")
        note(f"lambda_2 / (Var_w/1e-5)^2 sims ({s})", f"{l2s[s]:.3f}", "sys_chi2 - nu/N")
        note(f"lambda_2 / (Var_w/1e-5)^2 Fisher ({s})", f"{l2f[s]:.3f}", "predscan lambda2")
        if s in ALf:
            A = ALf[s]
            note(f"A_L free: k fixed -> free ({s})", f"{A['k_fix'] / 1e4:+.2f} -> {A['k_free'] / 1e4:+.2f} e4", "fig9 (one step)")
            note(f"A_L free: absorbed fraction ({s})", f"{A['absorbed']:.2f}", "fig9")
            note(f"A_L free: dA_L / Var_w ({s})", f"{A['dAL']:.3g}", "fig9")
            note(f"A_L free: max dA_L, in sigma(A_L) ({s})", f"{A['max_dAL']:.3f}, {A['max_dAL_sig']:.2f}", "predscan")
    # density / geometric split (= fig6b)
    for s in SOURCES:
        rr = [r for r in R.values() if r["pname"] == s and abs(r["dp"][0]) > 0.09]
        fr = [r["geo"] / r["dp"][0] for r in rr]
        note(f"density fraction of Delta H0 ({s})", f"{min(fr):.2f} - {max(fr):.2f}", "fig6b, runs with |dH0| > 0.09")
    note("max |density + geometric - Delta H0|",
         f"{max(abs(r['geo'] + r['th'] - r['dp'][0]) for r in R.values() if r['pname'] in SOURCES):.3f} km/s/Mpc",
         "eq. transfer is linear")
    note("Var_w range (H0 source, wc source)",
         " ; ".join(f"{min(r['var_w'] for r in R.values() if r['pname'] == s):.2e}-"
                    f"{max(r['var_w'] for r in R.values() if r['pname'] == s):.2e}" for s in SOURCES),
         "asym npz")
    # Q2
    imax = max(R.values(), key=lambda r: r["p2"])
    note("Q2 maximum power (sims)", f"{imax['p2']:.3f} ({imax['name']})", "fig7b")
    off = [r["p2"] - q_pred(r, F[r["name"]])[1] for r in R.values() if r["name"] in F]
    note("Q2 sims - prediction (mean, min, max)", f"{np.mean(off):+.3f} {min(off):+.3f} {max(off):+.3f}",
         f"fig7b; binomial error {np.sqrt(0.05 * 0.95 / N):.4f}; runs share seeds")
    lo = [r for r in R.values() if r["p2"] < 0.04]
    note("runs with Q2 power < 0.04", ", ".join(f"{r['name']} {r['p2']:.3f}" for r in lo), "fig7b (delta_nu < 0)")
    zt = {n: f["z_theta"] for n, f in F.items() if np.isfinite(f["z_theta"])}
    if zt:
        note("separate fits: z of Delta ln theta (Fisher)",
             ", ".join(f"{n} {zt[n]:+.1f}" for n in ("68.5H0", "74H0") if n in zt), "predscan patch_z_theta")
    note("Delta H0 = -1 km/s/Mpc needs Var_w", f"{-1 / ks['H0'][0]:.2e} (dln theta = {2 * np.sqrt(-1 / ks['H0'][0]):.3f})",
         "two equal hemispheres: Var_w = (dln theta)^2 / 4")

    # ------------------------------------------------------------------ tab_scan
    rows = [R[n] for n in (a.rows or [r["name"] for r in R.values()]) if n in R]
    L = [r"\begin{table*}[t]",
         r"\caption{Simulated cosmologies and their results. $x$: asymmetry in units of the "
         r"one-sky error of the shifted parameter. $\Delta\hat H_0$ (km\,s$^{-1}$Mpc$^{-1}$): "
         r"paired bias, \cref{eq:paired}, in the simulations, with the error of the mean of "
         r"$N=" + str(N) + r"$ skies, and predicted (Fisher, Sec.~\ref{sec:fisher}). Q1, Q2: fraction "
         r"of skies rejected at 95\% confidence, in the simulations and predicted by "
         r"\cref{eq:power}.}",
         r"\label{tab:scan}", r"\begin{ruledtabular}", r"\begin{tabular}{lrrrrrrr}",
         r" & & & \multicolumn{2}{c}{$\Delta\hat H_0$} & & \multicolumn{2}{c}{Q2}\\",
         r"Hemisphere 2 & $x$ & $\Varw\times10^5$ & Sims & Fisher & Q1 & Sims & Fisher\\",
         r"\hline"]
    for r in rows:
        f = F.get(r["name"])
        vw = "0" if r["var_w"] == 0 else f"{r['var_w'] * 1e5:.3f}"
        fis = f"${f['dp'][0]:+.3f}$" if f else "---"
        q2p = f"{q_pred(r, f)[1]:.3f}" if f else "---"
        L.append(f"{run_label(r):<24} & ${r['x']:+.2f}$ & {vw} & "
                 f"${r['dp'][0]:+.3f}\\pm{_err(r['err_pair'][0])}$ & {fis} & {r['p1']:.3f} & "
                 f"{r['p2']:.3f} & {q2p}\\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}"]
    open(os.path.join(a.outdir, "tab_scan.tex"), "w").write("\n".join(L) + "\n")

    # ------------------------------------------------------------------ tab_fisher
    def kk(v):
        return f"${v / 1e4:+.3f}$" if np.isfinite(v) else "---"
    L = [r"\begin{table}[t]",
         r"\caption{Slope $k$ of \cref{eq:law} [$10^4$\,km\,s$^{-1}$Mpc$^{-1}$] and coefficient of "
         r"the non-centrality of Q2, $\lambda_2/(\Varw/10^{-5})^2$, in the simulations and in the "
         r"analytic prediction with the simulated covariance ($\hat{\mC}$) and with a Gaussian "
         r"covariance ($\mC_G$). Lower block: prediction with $A_L$ free (\cref{fig:Alens}).}",
         r"\label{tab:fisher}", r"\begin{ruledtabular}", r"\begin{tabular}{lrr}",
         r" & $H_0$ source & $\omega_c$ source\\", r"\hline",
         rf"$k$, Sims & ${ks['H0'][0] / 1e4:+.3f}\pm{ks['H0'][1] / 1e4:.3f}$ & "
         rf"${ks['omch2'][0] / 1e4:+.3f}\pm{ks['omch2'][1] / 1e4:.3f}$\\",
         rf"$k$, Fisher $\hat{{\mC}}$ & {kk(kf['H0'])} & {kk(kf['omch2'])}\\",
         rf"$k$, Fisher $\mC_G$ & {kk(kg['H0'])} & {kk(kg['omch2'])}\\",
         rf"$\lambda_2/(\Varw/10^{{-5}})^2$, Sims & {l2s['H0']:.3f} & {l2s['omch2']:.3f}\\",
         rf"$\lambda_2/(\Varw/10^{{-5}})^2$, Fisher $\hat{{\mC}}$ & {l2f['H0']:.3f} & {l2f['omch2']:.3f}\\"]
    if ALf:
        L += [r"\hline",
              rf"$k$, $A_L$ free & {kk(ALf['H0']['k_free'])} & {kk(ALf['omch2']['k_free'])}\\",
              rf"$\Delta A_L/\Varw$ [$10^3$] & ${ALf['H0']['dAL'] / 1e3:.2f}$ & ${ALf['omch2']['dAL'] / 1e3:.2f}$\\"]
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    open(os.path.join(a.outdir, "tab_fisher.tex"), "w").write("\n".join(L) + "\n")

    hdr = [f"# numbers quoted in paper 1, from {st.rel} (key {st.cfg.key()})",
           f"# simulations: {N} skies per run; first-order efficiency eta = "
           f"{np.nanmin(eta):.4f} - {np.nanmax(eta):.4f}", ""]
    open(os.path.join(a.outdir, "numbers.txt"), "w").write("\n".join(hdr + nums) + "\n")
    print("\n".join(hdr + nums))
    print(f"\n[tables] wrote tab_c.tex, tab_scan.tex, tab_fisher.tex, numbers.txt in "
          f"{os.path.relpath(a.outdir, ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
