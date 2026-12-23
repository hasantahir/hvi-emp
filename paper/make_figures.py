#!/usr/bin/env python3
"""Regenerate every paper figure and table from the reduced chain, in one command.

    python paper/make_figures.py                 # everything -> paper/output/
    python paper/make_figures.py --list          # what it can make
    python paper/make_figures.py --only validation pulse_spectrum
    python paper/make_figures.py --no-plots      # data only (no matplotlib needed)

Each figure writes three things to ``paper/output/``:

* ``data/<name>.csv``  -- the exact numbers behind the figure, so a reviewer
  can check a value without running anything;
* ``figures/<name>.pdf`` and ``.png`` -- the figure itself (needs matplotlib);
* an entry in ``manifest.json`` -- the git commit (and whether the tree was
  dirty), Python and package versions, the parameters used, the runtime, and
  the SHA-256 of every file written.

Nothing here needs an external solver. Figures that depend on M2C, PIConGPU,
WarpX, OpenMHD or LAMMPS output belong in a second stage that reads archived,
checksummed solver data; they are deliberately not faked here.

The set below is journal-neutral: it covers the validation table, the charge
yield and plume state versus speed, the charge-separation closure bracket
against Close et al. (2013), the reference-case pulse and spectrum, and the
parameter sensitivity. Styling (column width, fonts) is set in ``STYLE`` so a
target journal's template can be applied in one place.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import hvi_emp  # noqa: E402
from hvi_emp import emission_at_frequency, run_scenario, velocity_sweep  # noqa: E402
from hvi_emp import validation  # noqa: E402

#: The reference case used throughout the talks: 1 ng iron on aluminium at
#: 50 km/s, sensor at 0.30 m (the Close et al. 2013 standoff).
REFERENCE_CASE = dict(projectile="Fe", target="Al", mass=1e-12,
                      velocity=50e3, t_end=1e-5, r_sensor=0.30)
CLOSE2013_E916 = 1.9e-3          # V/m at 916 MHz, 0.30 m (Close et al. 2013)
BANDS = (315e6, 916e6)

#: One place to apply a journal template. Widths are in inches.
STYLE = {
    "single_column": 3.5,
    "double_column": 7.16,
    "rc": {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
           "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.0,
           "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42},
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams.update(STYLE["rc"])
    return plt


def _write_csv(path: Path, columns: dict) -> None:
    """Columns of equal length -> CSV. Scalars are broadcast."""
    n = max((len(v) for v in columns.values() if np.ndim(v)), default=1)
    cols = {k: (list(v) if np.ndim(v) else [v] * n) for k, v in columns.items()}
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for row in zip(*cols.values()):
            w.writerow([f"{x:.10g}" if isinstance(x, (float, np.floating))
                        else x for x in row])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, text=True,
                                  capture_output=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"commit": run("rev-parse", "HEAD"),
            "describe": run("describe", "--tags", "--always", "--dirty"),
            "dirty": bool(run("status", "--porcelain"))}


def _versions() -> dict:
    out = {"python": platform.python_version(), "hvi_emp": hvi_emp.__version__,
           "numpy": np.__version__, "platform": platform.platform()}
    for mod in ("scipy", "matplotlib", "yaml"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                   # noqa: BLE001
            out[mod] = None
    return out


def _save(fig, figdir: Path, name: str) -> list[Path]:
    paths = []
    for ext in ("pdf", "png"):
        p = figdir / f"{name}.{ext}"
        fig.savefig(p, dpi=300)
        paths.append(p)
    fig.clf()
    return paths


def _reference(**over):
    kw = dict(REFERENCE_CASE)
    kw.update(over)
    proj, targ = kw.pop("projectile"), kw.pop("target")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(proj, targ, bands=BANDS, **kw)


# ---------------------------------------------------------------------------
# figures -- each returns (csv columns, params, draw(plt) -> fig or None)
# ---------------------------------------------------------------------------

def fig_validation():
    """Table I: every comparison against published data, with DOIs."""
    summary = validation.run_all(verbose=False)
    rows = validation.to_rows(summary)
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    params = {"n_pass": int(summary["n_pass"]), "n_total": int(summary["n_total"]),
              "n_open": len(summary["open_issues"]),
              "n_regressions": summary["n_regressions"]}

    def draw(plt):
        ratio = np.abs(np.array(cols["ratio"], dtype=float))
        tol = np.array(cols["tolerance"], dtype=float)
        colour = {"pass": "C2", "open": "C1", "fail": "C3"}
        h = 0.16 * len(rows) + 0.6
        fig, ax = plt.subplots(figsize=(STYLE["double_column"], h))
        y = np.arange(len(rows))[::-1]
        ax.barh(y, 2 * np.log10(tol), left=-np.log10(tol), color="0.9",
                label="tolerance")
        ax.scatter(np.log10(np.clip(ratio, 1e-6, None)), y, s=12, zorder=3,
                   c=[colour[s] for s in cols["status"]])
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(y, [c[:70] for c in cols["check"]], fontsize=5.5)
        ax.set_xlabel("log10(model / reference)")
        ax.set_title(f"{params['n_pass']}/{params['n_total']} within tolerance;"
                     f" {params['n_open']} documented open")
        return fig

    return cols, params, draw


def fig_charge_yield_vs_velocity():
    """Charge yield, plume state and 916 MHz field versus impact speed."""
    v = np.linspace(10e3, 72e3, 32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = velocity_sweep("Fe", "Al", mass=REFERENCE_CASE["mass"],
                             velocities=v, t_end=REFERENCE_CASE["t_end"],
                             workers=1)
    cols = {"v_m_s": v, **{k: res[k] for k in
                           ("Q_stage1", "Q_frozen", "Q_empirical", "T_eV",
                            "Zbar", "vapour_efficiency", "E_916MHz")}}
    params = {"projectile": "Fe", "target": "Al",
              "mass_kg": REFERENCE_CASE["mass"], "n_failed": int(res["n_failed"])}

    def draw(plt):
        fig, ax = plt.subplots(1, 3, figsize=(STYLE["double_column"], 2.3))
        vk = v / 1e3
        ax[0].semilogy(vk, np.maximum(res["Q_stage1"], 1e-20), label="at formation")
        ax[0].semilogy(vk, np.maximum(res["Q_frozen"], 1e-20), label="after freeze-out")
        ax[0].semilogy(vk, res["Q_empirical"], "k--", label="empirical")
        ax[0].set(xlabel="impact speed [km/s]", ylabel="Q [C]", ylim=(1e-16, 1e-3))
        ax[0].legend()
        ax[1].plot(vk, res["T_eV"], label=r"$T_e$ [eV]")
        ax[1].plot(vk, res["Zbar"], label=r"$\bar Z$")
        ax[1].plot(vk, res["vapour_efficiency"], label=r"$m_{vap}/m_p$")
        ax[1].set(xlabel="impact speed [km/s]")
        ax[1].legend()
        ax[2].semilogy(vk, np.maximum(res["E_916MHz"], 1e-12))
        ax[2].set(xlabel="impact speed [km/s]", ylabel="E at 916 MHz [V/m]")
        for a in ax:
            a.grid(alpha=0.3, which="both")
        fig.tight_layout()
        return fig

    return cols, params, draw


def fig_closure_bracket():
    """916 MHz field range against Close et al. (2013), at their masses.

    Fe -> W at 50 km/s, 1-100 fg, for both expansion models.
    """
    masses = (1e-18, 1e-17, 1e-16)
    cols = {"mass_kg": [], "expansion_model": [], "E_debye_V_m": [],
            "E_fletcher_V_m": [], "close2013_E_916MHz_V_m": CLOSE2013_E916}
    for model in ("1T", "2T"):
        for m in masses:
            cols["mass_kg"].append(m)
            cols["expansion_model"].append(model)
            exp = run_scenario("Fe", "W", mass=m, velocity=50e3,
                               expansion_model=model).expansion
            for closure in ("debye", "fletcher"):
                b = emission_at_frequency(exp, 916e6, r_sensor=0.30,
                                          closure=closure)
                cols[f"E_{closure}_V_m"].append(
                    b["E_peak"] if b["reached"] else np.nan)
    lo, hi = np.array(cols["E_debye_V_m"]), np.array(cols["E_fletcher_V_m"])
    params = {"projectile": "Fe", "target": "W", "velocity": 50e3,
              "r_sensor": 0.30,
              "contains_measurement": {
                  f"{e} {m * 1e18:g} fg": bool(a <= CLOSE2013_E916 <= b)
                  for e, m, a, b in zip(cols["expansion_model"],
                                        cols["mass_kg"], lo, hi)}}

    def draw(plt):
        fig, ax = plt.subplots(figsize=(STYLE["single_column"], 2.4))
        for k, (model, shift) in enumerate((("1T", 0.88), ("2T", 1.14))):
            sel = slice(3 * k, 3 * k + 3)
            x = np.array(masses) * 1e18 * shift
            ax.vlines(x, lo[sel], hi[sel], color=f"C{k}", lw=4, label=model)
        ax.set(xscale="log", yscale="log", xlabel="projectile mass [fg]",
               ylabel="916 MHz field at 0.30 m [V/m]")
        ax.axhline(CLOSE2013_E916, color="k", ls="--", lw=0.8,
                   label="Close et al. (2013)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                  columnspacing=1.0)
        ax.grid(alpha=0.3, which="both")
        return fig

    return cols, params, draw


def fig_pulse_spectrum():
    """Reference-case E(t) and |E(f)| with the measured bands marked."""
    sc = _reference()
    e = sc.emp
    cols_t = {"t_s": e.t, "E_t_V_m": e.E_t, "B_t_T": e.B_t}
    cols_f = {"f_Hz": e.f, "abs_E_spec": np.abs(e.E_spec), "psd": e.psd}
    # There is no spectral peak to report: the source spectrum rises to the
    # plasma frequency at the transition (~1e14 Hz). Peak field is defined by
    # the receiver bandwidth, which is recorded with it.
    params = {"case": REFERENCE_CASE, "closure": "debye",
              "bandwidth_Hz": e.bandwidth,
              "f_pe_transition_Hz": float(e.diagnostics["f_pe_transition"]),
              "peak_field_V_m": float(e.peak_field)}

    def draw(plt):
        fig, ax = plt.subplots(1, 2, figsize=(STYLE["double_column"], 2.3))
        ax[0].plot(e.t * 1e9, e.E_t)
        ax[0].set(xlabel="t [ns]", ylabel="E [V/m]", xlim=(-5, 20))
        ax[1].loglog(e.f[1:], e.psd[1:])
        for b in BANDS:
            ax[1].axvline(b, color="k", ls=":", lw=0.8)
        ax[1].axvspan(e.bandwidth, e.f[-1], color="0.9", zorder=0)
        ax[1].set(xlabel="f [Hz]", ylabel="energy spectral density")
        for a in ax:
            a.grid(alpha=0.3, which="both")
        fig.tight_layout()
        return fig

    # two CSVs share one figure
    return {"time": cols_t, "spectrum": cols_f}, params, draw


SENS = {
    "n_decay": np.linspace(1.5, 3.0, 5),
    "core_scale": np.linspace(0.5, 1.5, 5),
    "plume_expansion_factor": np.linspace(2.0, 5.0, 5),
    "separation_factor": np.linspace(0.5, 2.0, 5),
}


def fig_sensitivity():
    """Range of Q and E(916 MHz) over each semi-free parameter's range."""
    param, value, Q, E = [], [], [], []
    for name, values in SENS.items():
        for val in values:
            try:
                sc = _reference(**{name: float(val)})
                q = sc.expansion.Q_final if sc.expansion else np.nan
                b = sc.bands.get(916e6, {})
                ef = b["E_peak"] if b.get("reached") else np.nan
            except Exception:                               # noqa: BLE001
                q = ef = np.nan
            param.append(name)
            value.append(float(val))
            Q.append(q)
            E.append(ef)
    cols = {"parameter": param, "value": value, "Q_frozen_C": Q, "E_916MHz_V_m": E}
    params = {"case": REFERENCE_CASE,
              "ranges": {k: [float(v[0]), float(v[-1])] for k, v in SENS.items()}}

    def draw(plt):
        fig, ax = plt.subplots(figsize=(STYLE["single_column"], 2.2))
        names = list(SENS)
        for j, (arr, lab) in enumerate(((Q, "Q"), (E, "E(916 MHz)"))):
            spans = []
            for n in names:
                a = np.array([x for p, x in zip(param, arr) if p == n], float)
                a = a[np.isfinite(a) & (a > 0)]
                spans.append(np.log10(a.max() / a.min()) if a.size > 1 else 0.0)
            ax.barh(np.arange(len(names)) + 0.2 * (j - 0.5) * 2, spans,
                    height=0.38, label=lab)
        ax.set_yticks(np.arange(len(names)), names)
        ax.set_xlabel("decades spanned over the parameter range")
        ax.legend()
        return fig

    return cols, params, draw


FIGURES = {
    "validation": fig_validation,
    "charge_yield_vs_velocity": fig_charge_yield_vs_velocity,
    "closure_bracket": fig_closure_bracket,
    "pulse_spectrum": fig_pulse_spectrum,
    "sensitivity": fig_sensitivity,
}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def build(names, out: Path, plots: bool = True) -> dict:
    datadir, figdir = out / "data", out / "figures"
    datadir.mkdir(parents=True, exist_ok=True)
    if plots:
        figdir.mkdir(parents=True, exist_ok=True)
    plt = _pyplot() if plots else None
    if plots and plt is None:
        print("matplotlib not installed: writing data only")

    manifest = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "git": _git_state(), "versions": _versions(), "figures": {}}
    for name in names:
        t0 = time.perf_counter()
        cols, params, draw = FIGURES[name]()
        written = []
        tables = cols if isinstance(next(iter(cols.values())), dict) else {"": cols}
        for suffix, table in tables.items():
            p = datadir / (f"{name}_{suffix}.csv" if suffix else f"{name}.csv")
            _write_csv(p, table)
            written.append(p)
        if plt is not None:
            fig = draw(plt)
            if fig is not None:
                written += _save(fig, figdir, name)
                plt.close(fig)
        manifest["figures"][name] = {
            "description": (FIGURES[name].__doc__ or "").strip(),
            "params": params,
            "runtime_s": round(time.perf_counter() - t0, 3),
            "files": {str(p.relative_to(out)): _sha256(p) for p in written},
        }
        print(f"  {name:<28} {manifest['figures'][name]['runtime_s']:7.2f} s"
              f"  {len(written)} file(s)")

    with open(out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=list(FIGURES), default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "output")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for k, fn in FIGURES.items():
            print(f"  {k:<28} {(fn.__doc__ or '').strip()}")
        return 0
    names = a.only or list(FIGURES)
    m = build(names, a.out, plots=not a.no_plots)
    if m["git"]["dirty"]:
        print("NOTE: working tree is dirty -- commit before generating "
              "figures for a submission, so the manifest names real code.")
    print(f"wrote {a.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
