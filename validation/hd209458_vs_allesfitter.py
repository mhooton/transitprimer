"""Fit a TESS light curve of HD 209458 and compare with an allesfitter
result for the same data. Usage:

    python3 validation/hd209458_vs_allesfitter.py <run_dir> <out_dir>

<run_dir> holds TESS.csv and results/mcmc_*table.csv from allesfitter.
"""
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from transitprimer import TransitFit                      # noqa: E402

run_dir, out_dir = sys.argv[1], sys.argv[2]
plt.show = lambda *a, **k: None

fit = TransitFit.from_csv(f"{run_dir}/TESS.csv")
print(f"{fit.time.size} points, {fit.n_dropped} dropped")

# Priors as a student would set them: BLS-level period and epoch, a rough
# depth and duration, and t_23 left wide.
fit.set_prior("t0", 2459840.879311, 2459840.859311, 2459840.899311)
fit.set_prior("P", 3.5247546, 3.51696359, 3.53254561)
fit.set_prior("delta_F", 0.0178, 0.0045, 0.040)
fit.set_prior("t_14", 3.0, 1.5, 5.0)
fit.set_prior("t_23", 1.8, 0.1, 4.5)
assert fit.check()

start = time.perf_counter()
fit.run(steps=1000, warmup=500, walkers=40, seed=1, progress=False)
print(f"run time {time.perf_counter() - start:.0f} s, acceptance "
      f"{fit.acceptance:.2f}, autocorrelation {fit.autocorr_steps:.0f} steps")

print(fit.summary().drop(columns="meaning").to_string())
print(fit.derived_summary().drop(columns="meaning").to_string())

reference = {}
for name in ("mcmc_table.csv", "mcmc_derived_table.csv"):
    for line in open(f"{run_dir}/results/{name}"):
        parts = line.rstrip("\n").split(",")
        try:
            reference[parts[0]] = tuple(float(x) for x in parts[1:4])
        except (ValueError, IndexError):
            pass

s, d = fit.samples, fit.derived()
ours = {
    "b_rr": d["k"].value,
    "b_epoch": s["t0"].value,
    "b_period": s["P"].value,
    "Semi-major axis b over host radius; $a_\\mathrm{b}/R_\\star$": d["a_rs"].value,
    "Inclination b; $i_\\mathrm{b}$ (deg)": d["inc"].value,
    "Impact parameter b; $b_\\mathrm{tra;b}$": d["b"].value,
    "Total transit duration b; $T_\\mathrm{tot;b}$ (h)": s["t_14"].value,
    "Full-transit duration b; $T_\\mathrm{full;b}$ (h)": s["t_23"].value,
    "Limb darkening; $u_\\mathrm{1; TESS}$": s["u1"].value,
    "Limb darkening; $u_\\mathrm{2; TESS}$": s["u2"].value,
    "baseline_offset_flux_TESS": s["offset"].value,
}
print("\nquantity | ours (median -/+) | allesfitter (median -/+) | difference in combined sigma")
for key, values in ours.items():
    lo, med, hi = np.percentile(values, [15.87, 50, 84.13])
    ref, ref_lo, ref_hi = reference[key]
    sigma = np.hypot(0.5 * (hi - lo), 0.5 * (ref_lo + ref_hi))
    offset = 2459840 if "epoch" in key else 0
    print(f"{key[:38]:38s} | {med - offset:.6f} -{med - lo:.6f} +{hi - med:.6f} | "
          f"{ref - offset:.6f} -{ref_lo:.6f} +{ref_hi:.6f} | {(med - ref) / sigma:+.2f}")

fit.plot_initial_guess().savefig(f"{out_dir}/hd209458_initial.png", dpi=110)
fit.plot_fit().savefig(f"{out_dir}/hd209458_fit.png", dpi=110)
fit.plot_chains().savefig(f"{out_dir}/hd209458_chains.png", dpi=90)
fit.plot_corner().savefig(f"{out_dir}/hd209458_corner.png", dpi=70)
