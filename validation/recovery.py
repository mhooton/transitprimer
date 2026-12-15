"""Does the fit's 68% mean 68%? Fit many simulated light curves whose true
values are known, and count how often each truth falls inside the quoted
interval.

    python3 validation/recovery.py                 # run the fits, then draw
    python3 validation/recovery.py --draw          # redraw from recovery.csv

Fits already in recovery.csv are kept, so delete it to start again.

Every light curve is ``simulated_transit(seed)``: the same star and planet
with different noise. The fits take most of an hour on a laptop, using all
but two of its cores. The results go to ``validation/recovery.csv`` and the figure to
``docs/_static/validation_recovery.png``, which the documentation shows.
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from transitprimer import (TransitFit, simulated_transit,   # noqa: E402
                           SIMULATED_TRUTH, observables_to_physical)

N_FITS = 200
TABLE = HERE / "recovery.csv"
FIGURE = HERE.parent / "docs" / "_static" / "validation_recovery.png"

LABELS = {"t0": r"$t_0$", "P": r"$P$", "delta_F": r"$\Delta F$",
          "t_14": r"$t_{14}$", "t_23": r"$t_{23}$", "b": r"$b$"}


def truth():
    values = dict(SIMULATED_TRUTH)
    values["b"] = observables_to_physical(
        values["delta_F"], values["t_14"] / 24.0, values["t_23"] / 24.0,
        values["P"])[1]
    return values


def one_fit(seed):
    """Where the truth falls in each posterior, as the fraction of samples
    below it, and how far it is from the median in units of the 68% half
    interval on that side."""
    fit = TransitFit(*simulated_transit(seed))
    fit.set_prior("t0", 2460010.2, 2460010.1, 2460010.3)
    fit.set_prior("P", 4.0, 3.99, 4.01)
    fit.set_prior("delta_F", 0.01, 0.003, 0.03)
    fit.set_prior("t_14", 2.5, 1.5, 5.0)
    fit.set_prior("t_23", 1.5, 0.1, 4.5)
    fit.run(seed=seed, progress=False)
    samples = {name: values.value for name, values in fit.samples.items()}
    samples["b"] = fit.derived()["b"].value
    row = {"seed": seed, "walker_spread": round(fit.walker_spread, 2)}
    for name, value in truth().items():
        if name not in LABELS:
            continue
        low, middle, high = np.percentile(samples[name], [15.87, 50, 84.13])
        side = high - middle if value > middle else middle - low
        row[f"{name}_below"] = round(float(np.mean(samples[name] < value)), 5)
        row[f"{name}_sigma"] = round(float((value - middle) / side), 4)
    return row


def run():
    """Run the fits that are not in the table yet, saving each as it ends."""
    done = set()
    if TABLE.exists():
        with open(TABLE) as handle:
            done = {int(row["seed"]) for row in csv.DictReader(handle)}
    todo = [seed for seed in range(N_FITS) if seed not in done]
    workers = max(1, (os.cpu_count() or 1) - 2)
    with ProcessPoolExecutor(workers) as pool, \
            open(TABLE, "a", newline="") as handle:
        jobs = [pool.submit(one_fit, seed) for seed in todo]
        writer = None
        for job in as_completed(jobs):
            row = job.result()
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row),
                                        lineterminator="\n")
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            handle.flush()
            done.add(row["seed"])
            print(f"{len(done)} of {N_FITS}", flush=True)
    header, *lines = TABLE.read_text().splitlines()      # in order of seed
    lines.sort(key=lambda line: int(line.split(",")[0]))
    TABLE.write_text("\n".join([header, *lines]) + "\n")


def draw():
    with open(TABLE) as handle:
        rows = list(csv.DictReader(handle))
    n = len(rows)
    quoted = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
    # the scatter expected from this many fits, if the intervals are right
    spread = np.sqrt(quoted * (1 - quoted) / n)
    ax.fill_between(100 * quoted, 100 * (quoted - 2 * spread),
                    100 * (quoted + 2 * spread), color="0.88", lw=0,
                    label=f"expected scatter for {n} fits (2σ)")
    ax.plot([0, 100], [0, 100], color="0.5", lw=1)
    print(f"{n} fits; truth inside the 68% / 95% interval:")
    for name, label in LABELS.items():
        below = np.array([float(r[f"{name}_below"]) for r in rows])
        # a central interval of size q holds the truth if |2 f - 1| < q
        size = np.abs(2 * below - 1)
        ax.plot(100 * quoted, [100 * np.mean(size <= q) for q in quoted],
                lw=1.6, label=label)
        print(f"  {name:8s} {100 * np.mean(size <= 0.6827):5.1f}% "
              f"{100 * np.mean(size <= 0.9545):5.1f}%   mean offset "
              f"{np.mean([float(r[f'{name}_sigma']) for r in rows]):+.2f} sigma")
    ax.set(xlabel="Size of the quoted interval [%]",
           ylabel="Fits whose interval holds the truth [%]",
           xlim=(0, 100), ylim=(0, 100))
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(FIGURE, dpi=160)


if __name__ == "__main__":
    if "--draw" not in sys.argv:
        run()
    draw()
