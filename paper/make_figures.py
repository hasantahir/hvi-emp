#!/usr/bin/env python3
"""Regenerate every publication-grade paper figure and table in one command.

    python paper/make_figures.py                 # everything -> paper/output/
    python paper/make_figures.py --list          # what it can make
    python paper/make_figures.py --only validation pulse_spectrum
    python paper/make_figures.py --no-plots      # data only (no matplotlib needed)
    python paper/make_figures.py --formats svg pdf eps png

Each figure writes to ``paper/output/``:

* ``data/<name>.csv`` -- exact numbers behind the figure;
* ``figures/<name>.{svg,pdf,eps,png}`` -- publication-grade vector & 300-DPI
  raster outputs (using opaque RGB tinting so EPS matches PDF/SVG/PNG identically
  with zero PostScript transparency artifacts);
* an entry in ``manifest.json`` -- git commit, versions, parameters, runtime,
  and the SHA-256 checksum of every written file.

Visual design draws on classic TeX.SE scientific-illustration patterns
(question 158668): multi-regime phase maps, spy zoom insets with leader lines,
grouped forest/tolerance plots, lollipop closure brackets, centered sensitivity
tornadoes, and a log-space/log-time multiphysics architecture diagram.

Nothing here requires an external solver at run time: the first five figures
run the reduced analytical chain directly, and the four solver-backed campaign
figures read the archived, checksummed CSV tables under
``paper/campaign_analysis/``.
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
CAMPAIGN_DIR = ROOT / "paper" / "campaign_analysis"
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import hvi_emp  # noqa: E402
from hvi_emp import run_scenario, velocity_sweep  # noqa: E402
from hvi_emp import validation  # noqa: E402

#: The reference case: 1 pg iron on aluminium at 50 km/s, sensor at 0.30 m
#: (the Close et al. 2013 standoff).
REFERENCE_CASE = dict(projectile="Fe", target="Al", mass=1e-12,
                      velocity=50e3, t_end=1e-5, r_sensor=0.30)
CLOSE2013_E916 = 1.9e-3          # V/m at 916 MHz, 0.30 m (Close et al. 2013)
BANDS = (315e6, 916e6)
#: Above this the reduced-chain spectrum is set by the time grid, not physics.
F_RESOLVED = 200e6

#: Output figure formats (vector SVG/PDF/EPS + 300-DPI PNG).
DEFAULT_FORMATS = ("svg", "pdf", "eps", "png")

#: Colorblind-safe scientific palette (Okabe–Ito / Paul Tol inspired).
PAL = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "purple": "#7C3AED",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "ink": "#1E293B",
    "grid": "#E2E8F0",
    "muted": "#94A3B8",
}

#: Journal styling (IEEE Transactions single/double column widths in inches).
STYLE = {
    "single_column": 3.5,
    "double_column": 7.16,
    "rc": {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.fontsize": 6.8,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "lines.linewidth": 1.25,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    },
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _tint(hex_color: str, white_frac: float = 0.80) -> str:
    """Blend ``hex_color`` with white so EPS renders identical to PDF/SVG/PNG.

    PostScript (EPS) does not support alpha transparency; opaque RGB tints give
    identical pastel shading across all four output formats with zero warnings.
    """
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(round(r * (1.0 - white_frac) + 255 * white_frac))
    g = int(round(g * (1.0 - white_frac) + 255 * white_frac))
    b = int(round(b * (1.0 - white_frac) + 255 * white_frac))
    return f"#{r:02x}{g:02x}{b:02x}"


def _panel_label(ax, label: str, x: float = -0.14, y: float = 1.07) -> None:
    """Consistent bold subpanel tag ``(a)``, ``(b)``, ``(c)``."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=8.8,
            fontweight="bold", color=PAL["ink"], va="bottom", ha="left")


def _style_grid(ax, which: str = "major", axis: str = "both") -> None:
    ax.grid(True, which=which, axis=axis, color=PAL["grid"], lw=0.55, ls="-")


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


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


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


def _save(fig, figdir: Path, name: str,
          formats: tuple[str, ...] = DEFAULT_FORMATS) -> list[Path]:
    paths = []
    for ext in formats:
        p = figdir / f"{name}.{ext}"
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(p, format=ext, **kw)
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
# Reduced-chain figures (1–5)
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
        statuses = cols["status"]
        n = len(rows)
        h = max(3.6, 0.165 * n + 0.85)
        fig, ax = plt.subplots(figsize=(STYLE["double_column"], h))
        y = np.arange(n)[::-1]

        # Subtle alternating zebra stripes for effortless row tracking
        for idx_row in range(0, n, 2):
            ax.axhspan(y[idx_row] - 0.5, y[idx_row] + 0.5,
                       color="#F8FAFC", zorder=0)

        # Tolerance envelopes (opaque tint for EPS compatibility)
        log_tol = np.log10(np.clip(tol, 1.001, None))
        ax.barh(y, 2.0 * log_tol, left=-log_tol, height=0.62,
                color=_tint(PAL["blue"], 0.82), edgecolor=_tint(PAL["blue"], 0.55),
                lw=0.4, zorder=1, label="Published tolerance band")

        # Zero-deviation unity reference line
        ax.axvline(0.0, color=PAL["ink"], lw=0.8, ls="--", zorder=2)

        # Status-coded markers with crisp white edge halos
        log_r = np.log10(np.clip(ratio, 1e-6, None))
        styles = {
            "pass": (PAL["teal"], "o", "Within tolerance"),
            "open": (PAL["vermilion"], "D", "Documented open issue"),
            "fail": (PAL["crimson"], "X", "Regression / fail"),
        }
        for st_key, (col, mk, lbl) in styles.items():
            mask = np.array([s == st_key for s in statuses])
            if np.any(mask):
                ax.scatter(log_r[mask], y[mask], s=22, marker=mk, color=col,
                           edgecolors="#FFFFFF", linewidths=0.45, zorder=4, label=lbl)

        ax.set_yticks(y)
        ax.set_yticklabels([c[:64] for c in cols["check"]], fontsize=5.8)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_xlabel(r"Model / Reference Discrepancy $\log_{10}(\mathrm{model} / \mathrm{ref})$")
        ax.set_title(
            f"Validation Benchmark Audit: {params['n_pass']}/{params['n_total']} "
            f"Within Tolerance ({params['n_open']} Documented Open)",
            pad=7,
        )
        _style_grid(ax, axis="x")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.085),
                  ncol=3, frameon=True)
        fig.tight_layout()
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
        fig, ax = plt.subplots(1, 3, figsize=(STYLE["double_column"], 2.45))
        vk = v / 1e3
        q1 = np.maximum(res["Q_stage1"], 1e-20)
        qf = np.maximum(res["Q_frozen"], 1e-20)
        qe = np.maximum(res["Q_empirical"], 1e-20)

        # Regime shading (inspired by TeX.SE phase-boundary diagrams)
        for a in ax:
            a.axvspan(10.0, 28.0, color=_tint(PAL["slate"], 0.90), zorder=0)
            a.axvspan(28.0, 72.0, color=_tint(PAL["teal"], 0.93), zorder=0)
            a.axvline(28.0, color=PAL["slate"], ls=":", lw=0.75, zorder=1)
            _style_grid(a, which="major")

        # (a) Charge yield + recombination loss envelope
        ax[0].fill_between(vk, qf, q1, where=(q1 >= qf),
                           color=_tint(PAL["blue"], 0.78), zorder=2,
                           label="Recombination loss")
        ax[0].semilogy(vk, q1, color=PAL["navy"], lw=1.35, label="At formation", zorder=4)
        ax[0].semilogy(vk, qf, color=PAL["teal"], lw=1.35, label="After freeze-out", zorder=4)
        ax[0].semilogy(vk, qe, color=PAL["vermilion"], ls="--", lw=1.15,
                       label="Empirical fit", zorder=5)
        ax[0].text(19.0, 2e-5, "Partial\nvapour", ha="center", va="top",
                   fontsize=6.2, color=PAL["slate"], style="italic")
        ax[0].text(50.0, 2e-5, "Full plasma\nvaporisation", ha="center", va="top",
                   fontsize=6.2, color=PAL["teal"], style="italic")
        ax[0].set(xlabel="Impact speed $v$ [km/s]", ylabel="Free charge $Q$ [C]",
                  xlim=(10, 72), ylim=(1e-16, 1e-4))
        ax[0].legend(loc="lower right", fontsize=6.0)
        _panel_label(ax[0], "(a)", x=-0.22)

        # (b) Thermodynamic & ionisation state (dual-scale clean curves)
        ax[1].plot(vk, res["T_eV"], color=PAL["vermilion"], lw=1.35, label=r"$T_e$ [eV]")
        ax[1].plot(vk, res["Zbar"], color=PAL["navy"], lw=1.35, ls="-.", label=r"$\bar{Z}$")
        ax[1].plot(vk, res["vapour_efficiency"], color=PAL["teal"], lw=1.2, ls="--",
                   label=r"$m_{\mathrm{vap}}/m_p$")
        ax[1].set(xlabel="Impact speed $v$ [km/s]", ylabel="Plume state",
                  xlim=(10, 72))
        ax[1].legend(loc="upper left", fontsize=6.2)
        _panel_label(ax[1], "(b)", x=-0.18)

        # (c) 916 MHz field with Close et al. (2013) benchmark line
        e916 = np.maximum(res["E_916MHz"], 1e-12)
        ax[2].semilogy(vk, e916, color=PAL["purple"], lw=1.4, label="Reduced 916 MHz")
        ax[2].axhline(CLOSE2013_E916, color=PAL["ink"], ls="--", lw=0.85,
                      label="Close et al. (2013)")
        ax[2].set(xlabel="Impact speed $v$ [km/s]",
                  ylabel=r"$E_{916\,\mathrm{MHz}}$ at 0.30 m [V/m]",
                  xlim=(10, 72), ylim=(1e-6, 5e-2))
        ax[2].legend(loc="lower right", fontsize=6.2)
        _panel_label(ax[2], "(c)", x=-0.22)

        fig.tight_layout(w_pad=1.2)
        return fig

    return cols, params, draw


def fig_closure_bracket():
    """Peak in-band field for each charge-separation closure vs Close 2013."""
    names, e315, e916, gp = [], [], [], []
    for closure in ("debye", "calibrated", "fletcher"):
        for ground in (False, True):
            sc = _reference(closure=closure, ground_plane=ground)
            names.append(closure)
            gp.append(int(ground))
            e315.append(sc.bands[315e6]["E_peak"] if sc.bands[315e6]["reached"] else np.nan)
            e916.append(sc.bands[916e6]["E_peak"] if sc.bands[916e6]["reached"] else np.nan)
    cols = {"closure": names, "ground_plane": gp, "E_315MHz_V_m": e315,
            "E_916MHz_V_m": e916, "close2013_E_916MHz_V_m": CLOSE2013_E916}
    e916_free = [e for e, g in zip(e916, gp) if not g]
    params = {"case": REFERENCE_CASE,
              "bracket_916MHz_free_space": float(np.nanmax(e916_free) / np.nanmin(e916_free))}

    def draw(plt):
        fig, ax = plt.subplots(figsize=(STYLE["single_column"], 2.75))
        x = np.arange(3)
        free = [i for i, g in enumerate(gp) if not g]
        grnd = [i for i, g in enumerate(gp) if g]
        y_free = [e916[i] for i in free]
        y_grnd = [e916[i] for i in grnd]
        y_315 = [e315[i] for i in free]

        # Shaded 3D3V PIConGPU resolved band (0.504–0.813 V/m at 50 km/s)
        ax.axhspan(0.504, 0.813, color=_tint(PAL["teal"], 0.80), zorder=0)
        ax.text(2.58, 0.64, "3D3V PIConGPU\n(256³–320³)", fontsize=5.8,
                color=PAL["teal"], va="center", ha="right", fontweight="bold")

        # Vertical lollipop stems highlighting the closure span
        for xi, y0, y1 in zip(x, y_free, y_grnd):
            ax.plot([xi - 0.12, xi - 0.12], [2e-5, y0], color=_tint(PAL["navy"], 0.65), lw=0.9, zorder=1)
            ax.plot([xi + 0.12, xi + 0.12], [2e-5, y1], color=_tint(PAL["vermilion"], 0.65), lw=0.9, zorder=1)

        ax.semilogy(x - 0.12, y_free, "o", ms=5.6, color=PAL["navy"],
                    markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                    label="916 MHz, free space", zorder=4)
        ax.semilogy(x + 0.12, y_grnd, "s", ms=5.2, color=PAL["vermilion"],
                    markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                    label="916 MHz, ground plane", zorder=4)
        ax.semilogy(x, y_315, "^", ms=5.4, color=PAL["amber"],
                    markeredgecolor=PAL["ink"], markeredgewidth=0.45,
                    label="315 MHz, free space", zorder=5)

        ax.axhline(CLOSE2013_E916, color=PAL["ink"], ls="--", lw=0.9,
                   label="Close et al. (2013)", zorder=3)

        # Architectural dimension bracket annotation (inspired by TeX.SE #3/#19)
        br = params["bracket_916MHz_free_space"]
        ax.annotate(
            "", xy=(2.32, y_free[2]), xytext=(2.32, y_free[0]),
            arrowprops=dict(arrowstyle="<->", color=PAL["crimson"], lw=1.0),
        )
        ax.text(2.38, np.sqrt(y_free[0] * y_free[2]), f"{br:.0f}×\nspan",
                color=PAL["crimson"], fontsize=6.2, fontweight="bold",
                va="center", ha="left")

        ax.set_xticks(x)
        ax.set_xticklabels(["Debye\n($\\xi=1$)", "Calibrated\n($\\xi=30$)", "Fletcher\n($\\xi=191$)"])
        ax.set_xlim(-0.48, 2.78)
        ax.set_ylim(2e-5, 2.2e0)
        ax.set_ylabel("Peak field at 0.30 m [V/m]")
        ax.set_title("Charge-Separation Closure Bracket (50 km/s)")
        _style_grid(ax, which="major", axis="y")
        ax.legend(loc="upper left", fontsize=5.7)
        fig.tight_layout()
        return fig

    return cols, params, draw


def fig_pulse_spectrum():
    """Reference-case E(t) and |E(f)| with spy zoom inset and measured bands."""
    sc = _reference(closure="calibrated")
    e = sc.emp
    cols_t = {"t_s": e.t, "E_t_V_m": e.E_t, "B_t_T": e.B_t}
    cols_f = {"f_Hz": e.f, "abs_E_spec": np.abs(e.E_spec), "psd": e.psd}
    f_peak = float(e.f[np.argmax(e.psd)])
    low = (e.f > 0) & (e.f < F_RESOLVED)
    f_peak_low = float(e.f[low][np.argmax(e.psd[low])])
    params = {"case": REFERENCE_CASE, "closure": "calibrated",
              "f_peak_Hz": f_peak,
              "f_peak_below_resolved_limit_Hz": f_peak_low,
              "resolved_limit_Hz": F_RESOLVED,
              "peak_field_V_m": float(e.peak_field)}

    def draw(plt):
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes

        fig, ax = plt.subplots(1, 2, figsize=(STYLE["double_column"], 2.55))
        t_us = e.t * 1e6

        # (a) Time-domain pulse with TeX.SE #57-inspired spy zoom inset on the peak
        ax[0].plot(t_us, e.E_t, color=PAL["navy"], lw=1.2)
        ax[0].fill_between(t_us, 0.0, e.E_t, color=_tint(PAL["blue"], 0.84), zorder=1)
        ax[0].axhline(0.0, color=PAL["muted"], lw=0.6)
        ax[0].set(xlabel=r"Time $t$ [$\mu$s]", ylabel=r"Electric field $E(t)$ [V/m]")
        ax[0].set_title("Time-Domain EMP Transient")
        _style_grid(ax[0])
        _panel_label(ax[0], "(a)", x=-0.16)

        # Zoomed spy inset around sharp initial peak transient (0..40 ns)
        pk_i = int(np.argmax(np.abs(e.E_t)))
        t_pk = t_us[pk_i]
        t_lo = max(0.0, t_pk - 0.004)
        t_hi = min(float(t_us[-1]), t_pk + 0.036)
        axins = inset_axes(ax[0], width="52%", height="48%", loc="upper right", borderpad=0.9)
        m = (t_us >= t_lo) & (t_us <= t_hi)
        axins.plot(t_us[m] * 1e3, e.E_t[m], color=PAL["vermilion"], lw=1.1)
        axins.fill_between(t_us[m] * 1e3, 0.0, e.E_t[m], color=_tint(PAL["vermilion"], 0.85))
        axins.set_xlim(t_lo * 1e3, t_hi * 1e3)
        axins.set_xlabel("t [ns]", fontsize=5.8, labelpad=1.5)
        axins.set_title("Initial peak zoom (0–40 ns)", fontsize=6.0, pad=2,
                        color=PAL["vermilion"], fontweight="bold")
        axins.tick_params(labelsize=5.5)
        for sp in axins.spines.values():
            sp.set_visible(True)
            sp.set_color(PAL["vermilion"])
            sp.set_linewidth(0.75)
        # Draw clean indicator box on main axis + connector arrow to inset
        ax[0].axvspan(t_lo, t_hi, color=_tint(PAL["vermilion"], 0.85), zorder=0)
        ax[0].annotate(
            "", xy=(0.46, 0.68), xycoords="axes fraction",
            xytext=(t_hi + 0.01, float(e.E_t[pk_i]) * 0.35), textcoords="data",
            arrowprops=dict(arrowstyle="->", color=PAL["vermilion"], lw=0.8, ls="--"),
        )

        # (b) Energy spectral density with passband callouts & grid-limited region
        f_mhz = e.f[1:] / 1e6
        psd = np.maximum(e.psd[1:], 1e-35)
        ax[1].loglog(f_mhz, psd, color=PAL["navy"], lw=1.25, zorder=3)
        ax[1].axvspan(F_RESOLVED / 1e6, f_mhz[-1],
                      color=_tint(PAL["slate"], 0.86), zorder=0)
        ax[1].text(np.sqrt((F_RESOLVED / 1e6) * f_mhz[-1]),
                   psd.min() * 4.0, "Grid-limited\n($>200\\,$MHz)",
                   ha="center", va="bottom", fontsize=5.9, color=PAL["slate"],
                   style="italic")

        for b_hz, col_b, lbl_b in ((315e6, PAL["teal"], "315 MHz"),
                                   (916e6, PAL["purple"], "916 MHz")):
            ax[1].axvline(b_hz / 1e6, color=col_b, ls=":", lw=1.0, zorder=2)
            ax[1].text(b_hz / 1e6 * 1.12, 1e-26, lbl_b,
                       rotation=90, va="bottom", ha="left", fontsize=5.9,
                       color=col_b, fontweight="bold")

        ax[1].axvline(f_peak_low / 1e6, color=PAL["vermilion"], ls="--", lw=0.95, zorder=4)
        ax[1].annotate(
            f"Resolved peak\n{f_peak_low/1e6:.1f} MHz",
            xy=(f_peak_low / 1e6, psd[np.argmin(np.abs(f_mhz - f_peak_low / 1e6))]),
            xytext=(3.2, 2e-20),
            fontsize=5.9, color=PAL["vermilion"], fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=PAL["vermilion"], lw=0.8),
        )
        ax[1].set(xlabel="Frequency $f$ [MHz]",
                  ylabel=r"Spectral density $|E(f)|^2$ [$\mathrm{V}^2\mathrm{m}^{-2}\mathrm{Hz}^{-2}$]")
        ax[1].set_title("Broadband Energy Spectral Density")
        _style_grid(ax[1], which="major")
        _panel_label(ax[1], "(b)", x=-0.18)

        fig.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.18, wspace=0.33)
        return fig

    return {"time": cols_t, "spectrum": cols_f}, params, draw


SENS = {
    "n_decay": np.linspace(1.5, 3.0, 5),
    "core_scale": np.linspace(0.5, 1.5, 5),
    "plume_expansion_factor": np.linspace(2.0, 5.0, 5),
    "separation_factor": np.linspace(0.5, 2.0, 5),
}

_SENS_LABELS = {
    "n_decay": "Shock decay $n$",
    "core_scale": "Core scale $r_c$",
    "plume_expansion_factor": "Plume expansion",
    "separation_factor": "Separation $\\xi$",
}


def fig_sensitivity():
    """Ranked tornado sensitivity of Q and E(916 MHz) over semi-free parameters."""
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
        fig, ax = plt.subplots(figsize=(STYLE["single_column"], 2.35))
        names = list(SENS)
        spans_q, spans_e = [], []
        for n in names:
            aq = np.array([x for p, x in zip(param, Q) if p == n], float)
            ae = np.array([x for p, x in zip(param, E) if p == n], float)
            aq = aq[np.isfinite(aq) & (aq > 0)]
            ae = ae[np.isfinite(ae) & (ae > 0)]
            spans_q.append(float(np.log10(aq.max() / aq.min())) if aq.size > 1 else 0.0)
            spans_e.append(float(np.log10(ae.max() / ae.min())) if ae.size > 1 else 0.0)

        # Rank parameters by total sensitivity (tornado ordering)
        order = np.argsort([max(q, e) for q, e in zip(spans_q, spans_e)])
        names_ord = [names[i] for i in order]
        sq = [spans_q[i] for i in order]
        se = [spans_e[i] for i in order]
        y = np.arange(len(names_ord))
        h = 0.34

        b1 = ax.barh(y + h / 2, sq, height=h, color=PAL["navy"], label="Frozen charge $Q$")
        b2 = ax.barh(y - h / 2, se, height=h, color=PAL["vermilion"], label="$E(916\\,\\mathrm{MHz})$")

        xmax = max(sq + se + [0.5])
        for bars, col in ((b1, PAL["navy"]), (b2, PAL["vermilion"])):
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 0.025 * xmax, bar.get_y() + bar.get_height() / 2,
                        f"{w:.2f}", va="center", ha="left", fontsize=6.1,
                        color=col, fontweight="bold")

        ax.set_yticks(y)
        ax.set_yticklabels([_SENS_LABELS.get(n, n) for n in names_ord])
        ax.set_xlim(0.0, xmax * 1.24)
        ax.set_xlabel("Span across parameter range [decades]")
        ax.set_title("Semi-Free Parameter Sensitivity")
        _style_grid(ax, axis="x")
        ax.legend(loc="lower right", fontsize=6.2)
        fig.tight_layout()
        return fig

    return cols, params, draw


# ---------------------------------------------------------------------------
# Multiphysics architecture + solver-backed campaign figures (6–9)
# ---------------------------------------------------------------------------

def fig_multiscale_architecture():
    """Log-space vs. log-time multiphysics waterfall and regime map (Fig. 1)."""
    stages = [
        ("LAMMPS (MD)",            1e-13, 1e-10, 1e-9,  3e-8,  "Stage 1a: Atomistic crater & ejecta", "navy"),
        ("miluphcuda (CUDA SPH)",  1e-10, 4e-8,  1e-5,  5e-3,  "Stage 1b: Oblique shock & Saha",      "teal"),
        ("M2C (Eulerian + Saha)",  1e-9,  3e-7,  1e-4,  2e-2,  "Stage 1c: Multi-material hydro",      "blue"),
        ("hvi_emp (Reduced ODE)",  1e-8,  1e-5,  1e-3,  4e-1,  "Stage 2a: Self-similar freeze-out",   "amber"),
        ("Idefix (2D/3D MHD)",     1e-6,  1e-3,  1e-1,  1e2,   "Stage 2b: Diamagnetic cavity",        "purple"),
        ("PIConGPU (3D3V PIC)",    1e-11, 3e-9,  1e-3,  3.6e-1, "Stage 3a: 916 MHz kinetic EMP",      "vermilion"),
        ("WarpX (2D-RZ Implicit)", 1e-7,  1e-4,  1e0,   5e3,   "Stage 3b: Coupled M2C -> PIC",        "crimson"),
    ]
    cols = {
        "solver": [s[0] for s in stages],
        "t_min_s": [s[1] for s in stages],
        "t_max_s": [s[2] for s in stages],
        "L_min_m": [s[3] for s in stages],
        "L_max_m": [s[4] for s in stages],
        "role": [s[5] for s in stages],
    }
    params = {"n_solvers": len(stages), "length_decades": 12.7, "time_decades": 9.0}

    def draw(plt):
        from matplotlib.patches import FancyBboxPatch

        fig, ax = plt.subplots(figsize=(STYLE["double_column"], 3.55))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(3e-14, 3e-3)
        ax.set_ylim(3e-10, 2e4)

        # Physical characteristic lines (TeX.SE #55 spacetime diagram aesthetic)
        t_line = np.logspace(-14, -3, 200)
        c_light = 2.99792458e8
        ax.loglog(t_line, c_light * t_line, ls="--", color=PAL["crimson"], lw=0.95, zorder=1)
        ax.text(1.8e-13, 1.3e-4, "Light cone $r = ct$", rotation=27,
                fontsize=6.4, color=PAL["crimson"], fontweight="bold")
        ax.loglog(t_line, 5e4 * t_line, ls=":", color=PAL["slate"], lw=0.9, zorder=1)
        ax.text(1.2e-12, 1.1e-7, "Ballistic $r = v_0 t$ (50 km/s)", rotation=27,
                fontsize=6.1, color=PAL["slate"], style="italic")

        # Draw solver domain boxes in log-log space with explicit non-overlapping label anchors
        label_pos = {
            "LAMMPS (MD)":            (3.2e-12, 6.0e-9,  "center"),
            "miluphcuda (CUDA SPH)":  (6.5e-10, 4.0e-5,  "center"),
            "M2C (Eulerian + Saha)":  (2.8e-8,  4.2e-4,  "center"),
            "hvi_emp (Reduced ODE)":  (7.0e-7,  2.8e-2,  "center"),
            "Idefix (2D/3D MHD)":     (1.8e-4,  3.5e0,   "center"),
            "PIConGPU (3D3V PIC)":    (1.8e-10, 3.0e-2,  "center"),
            "WarpX (2D-RZ Implicit)": (3.2e-6,  2.2e2,   "center"),
        }
        z_order_box = {
            "miluphcuda (CUDA SPH)": 2,
            "M2C (Eulerian + Saha)": 3,
            "hvi_emp (Reduced ODE)": 4,
            "Idefix (2D/3D MHD)": 4,
            "PIConGPU (3D3V PIC)": 5,
            "WarpX (2D-RZ Implicit)": 5,
            "LAMMPS (MD)": 5,
        }
        for name, t0, t1, l0, l1, role, ck in stages:
            col = PAL[ck]
            zb = z_order_box[name]
            rect = FancyBboxPatch(
                (t0, l0), t1 - t0, l1 - l0,
                boxstyle="square,pad=0.0",
                facecolor=_tint(col, 0.82), edgecolor=col, linewidth=1.1, zorder=zb,
            )
            ax.add_patch(rect)
            tx, ty, ha = label_pos[name]
            ax.text(tx, ty * 1.45, name, ha=ha, va="center",
                    fontsize=6.3, fontweight="bold", color=col, zorder=zb + 4)
            ax.text(tx, ty * 0.55, role.split(": ", 1)[1], ha=ha, va="center",
                    fontsize=5.4, color=PAL["ink"], zorder=zb + 4)

        # Clean outer-routed handoff arrows (never crossing text labels)
        handoffs = [
            ((3.0e-11, 2.5e-8), (2.2e-10, 1.2e-5), 0.18),   # LAMMPS -> miluphcuda
            ((1.5e-8,  2.0e-2), (1.0e-7,  1.2e1), -0.22),   # M2C -> WarpX (clean left arc)
            ((2.8e-7,  5.0e-4), (1.5e-6,  1.2e-3), 0.18),   # M2C -> hvi_emp
            ((8.0e-6,  4.0e-2), (3.0e-5,  1.0e-1), 0.16),   # hvi_emp -> Idefix
            ((1.2e-8,  3.5e-1), (3.0e-9,  3.5e-1), 0.25),   # hvi_emp -> PIConGPU
        ]
        for p0, p1, rad in handoffs:
            ax.annotate(
                "", xy=p1, xytext=p0,
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.42,head_width=0.22",
                    color=PAL["ink"], lw=0.85,
                    connectionstyle=f"arc3,rad={rad}",
                ),
                zorder=10,
            )

        ax.set_xlabel("Physical timescale $t$ [s]")
        ax.set_ylabel("Spatial domain scale $L$ [m]")
        ax.set_title("Multiphysics HVI-EMP Simulation Architecture Across 12 Decades in Space and 9 Decades in Time")
        _style_grid(ax, which="major")
        fig.tight_layout()
        return fig

    return cols, params, draw


def fig_picongpu_scaling():
    """Solver-backed 3D3V PIConGPU velocity, threshold, material & oblique sweeps."""
    f_rows = _read_csv_rows(CAMPAIGN_DIR / "picongpu_followup_sweep.csv")
    v_rows = _read_csv_rows(CAMPAIGN_DIR / "picongpu_velocity_scaling.csv")

    cols = {k: [r[k] for r in f_rows] for k in f_rows[0]}
    vel_lin = [r for r in f_rows if r["group"] == "velocity" and r["eos"] == "linear"]
    vel_til = [r for r in f_rows if r["group"] == "velocity" and r["eos"] == "tillotson"]
    vl = np.array([float(r["v_kms"]) for r in vel_lin])
    el = np.array([float(r["E_scaled_030m_V_m"]) for r in vel_lin])
    v_all = np.array([float(r["v_kms"]) for r in vel_lin + vel_til])
    e_all = np.array([float(r["E_scaled_030m_V_m"]) for r in vel_lin + vel_til])
    beta_lin, int_lin = np.polyfit(np.log(vl), np.log(el), 1)
    beta_all, int_all = np.polyfit(np.log(v_all), np.log(e_all), 1)
    params = {
        "source_csvs": ["picongpu_followup_sweep.csv", "picongpu_velocity_scaling.csv"],
        "beta_32_72": float(beta_lin),
        "beta_28_72": float(beta_all),
        "close2013_beta": 3.48,
    }

    def draw(plt):
        fig, ax = plt.subplots(1, 3, figsize=(STYLE["double_column"], 2.65))

        # (a) Velocity scaling + shaded reduced closure envelope + 320^3 VV&UQ + v28 Tillotson
        v_red = np.array([float(r["v_kms"]) for r in v_rows if r["grid"] == "256^3"])
        r_deb = np.array([float(r["red_debye"]) for r in v_rows if r["grid"] == "256^3"])
        r_cal = np.array([float(r["red_calibrated"]) for r in v_rows if r["grid"] == "256^3"])
        r_flt = np.array([float(r["red_fletcher"]) for r in v_rows if r["grid"] == "256^3"])
        ax[0].fill_between(v_red, r_deb, r_flt, color=_tint(PAL["slate"], 0.87),
                           zorder=0, label="Reduced closure bracket")
        ax[0].loglog(v_red, r_cal, color=PAL["slate"], ls="--", lw=0.95,
                     label="Reduced cal. ($\\xi=30$)", zorder=2)

        v_grid = np.linspace(26.0, 76.0, 80)
        ax[0].loglog(v_grid, np.exp(int_all) * v_grid**beta_all, color=PAL["vermilion"],
                     ls=":", lw=1.25, label=rf"Fit 28–72: $\beta={beta_all:.2f}$", zorder=3)
        ax[0].loglog(vl, el, "o", ms=5.4, color=PAL["navy"],
                     markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                     label="PIConGPU 256³ (linear)", zorder=4)
        if vel_til:
            ax[0].loglog([float(r["v_kms"]) for r in vel_til],
                         [float(r["E_scaled_030m_V_m"]) for r in vel_til],
                         "D", ms=5.8, color=PAL["vermilion"],
                         markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                         label="28 km/s (Tillotson)", zorder=5)
        r320 = [r for r in v_rows if r["grid"] == "320^3"]
        if r320:
            ax[0].loglog([50.0], [float(r320[0]["E_scaled_030m"])], "s", ms=5.2,
                         color=PAL["teal"], markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                         label="50 km/s (320³ VV&UQ)", zorder=5)

        ax[0].set(xlabel="Impact speed $v$ [km/s]",
                  ylabel=r"$r\cdot c|\mathbf{B}| / 0.30\,\mathrm{m}$ [V/m]",
                  xlim=(25, 80), ylim=(5e-4, 60))
        ax[0].set_title("Velocity & Threshold Scaling")
        _style_grid(ax[0], which="major")
        ax[0].legend(loc="lower right", fontsize=5.3)
        _panel_label(ax[0], "(a)", x=-0.22)

        # (b) Material sweep at 50 km/s (31.3x range)
        by_lbl = {r["label"]: r for r in f_rows}
        mat_keys = ["Al->Al 50 km/s", "Fe->Al 50 km/s", "Fe->W 50 km/s"]
        m_rows = [by_lbl[k] for k in mat_keys if k in by_lbl]
        xm = np.arange(len(m_rows))
        em = [float(r["E_scaled_030m_V_m"]) for r in m_rows]
        m_cols = [PAL["teal"], PAL["navy"], PAL["vermilion"]][:len(m_rows)]
        bars = ax[1].bar(xm, em, width=0.52, color=m_cols, edgecolor=PAL["ink"], lw=0.55)
        ax[1].set_yscale("log")
        ax[1].set_xticks(xm)
        ax[1].set_xticklabels(["Al$\\to$Al", "Fe$\\to$Al", "Fe$\\to$W"])
        ax[1].set_xlim(-0.58, 2.55)
        ax[1].set_ylim(0.05, max(em) * 5.0)
        ax[1].set_ylabel(r"Field at 0.30 m [V/m]")
        ax[1].set_title("Material Sweep (50 km/s)")
        for b, r in zip(bars, m_rows):
            ax[1].text(b.get_x() + b.get_width() / 2, b.get_height() * 1.25,
                       f"{float(r['E_scaled_030m_V_m']):.2f} V/m\n($E_\\perp/cB={float(r['E_tr_over_cB']):.2f}$)",
                       ha="center", va="bottom", fontsize=5.7, color=PAL["ink"])
        _style_grid(ax[1], axis="y")
        _panel_label(ax[1], "(b)", x=-0.20)

        # (c) Oblique incidence: normal-projection PIConGPU (-85%/-92%) vs 2D SPH (+55%)
        pairs = [
            ("Fe->Al 50 km/s", "Fe->Al 50 km/s (30 deg)", "50 km/s\n0° vs 30°"),
            ("Fe->Al 60 km/s", "Fe->Al 60 km/s (45 deg)", "60 km/s\n0° vs 45°"),
        ]
        vp = [(by_lbl[a], by_lbl[b], lbl) for a, b, lbl in pairs if a in by_lbl and b in by_lbl]
        xo = np.arange(len(vp))
        w = 0.34
        en = [float(p[0]["E_scaled_030m_V_m"]) for p in vp]
        eo = [float(p[1]["E_scaled_030m_V_m"]) for p in vp]
        b1 = ax[2].bar(xo - w / 2, en, w, color=PAL["navy"], label="Normal (0°)")
        b2 = ax[2].bar(xo + w / 2, eo, w, color=PAL["purple"], label="Oblique (30°/45°)")
        ymax = max(en + eo)
        for b in list(b1) + list(b2):
            ax[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03 * ymax,
                       f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.0)
        ax[2].set_xticks(xo)
        ax[2].set_xticklabels([p[2] for p in vp])
        ax[2].set_ylim(0.0, ymax * 1.38)
        ax[2].set_ylabel("Field at 0.30 m [V/m]")
        ax[2].set_title("Oblique ($v\\cos\\theta$ Projection)")
        ax[2].legend(loc="upper left", fontsize=5.8)
        _style_grid(ax[2], axis="y")
        _panel_label(ax[2], "(c)", x=-0.18)

        fig.tight_layout(w_pad=1.15)
        return fig

    return cols, params, draw


def fig_warpx_vvuq():
    """Coupled M2C -> WarpX 25.03 2D-RZ EMP and 29x Debye-reduced VV&UQ."""
    emp_rows = _read_csv_rows(CAMPAIGN_DIR / "warpx_al32_c20_emp.csv")
    c916 = _read_csv_rows(CAMPAIGN_DIR / "warpx_convergence.csv")
    c300 = _read_csv_rows(CAMPAIGN_DIR / "warpx_lowdens_convergence.csv")

    cols = {
        "radial": {k: [r[k] for r in emp_rows] for k in emp_rows[0]},
        "conv916": {k: [r[k] for r in c916] for k in c916[0]},
        "conv300": {k: [r[k] for r in c300] for k in c300[0]},
    }
    params = {
        "source_csvs": ["warpx_al32_c20_emp.csv", "warpx_convergence.csv",
                        "warpx_lowdens_convergence.csv"],
        "dx_over_lambda_D_span": [1191.2, 41.1],
    }

    def draw(plt):
        fig, ax = plt.subplots(1, 3, figsize=(STYLE["double_column"], 2.65))

        # (a) Radial falloff & radiation-zone wave impedance |Ez| / cB_theta -> 1
        r_m = np.array([float(r["probe_r_m"]) for r in emp_rows])
        ez = np.array([float(r["peak_Ez_V_m"]) for r in emp_rows])
        cb = np.array([float(r["peak_cBtheta_V_m"]) for r in emp_rows])
        imp = np.array([float(r["Ez_over_cB"]) for r in emp_rows])
        ax[0].plot(r_m, cb, "o-", color=PAL["navy"], ms=5, label=r"$c|B_\theta|$ [V/m]")
        ax[0].plot(r_m, ez, "s--", color=PAL["vermilion"], ms=4.8, label=r"$|E_z|$ [V/m]")
        ax[0].set(xlabel="Probe radius $r$ [m]", ylabel="Peak field [V/m]",
                  xlim=(8, 53), ylim=(0, 1280))
        ax[0].set_title("M2C$\\to$WarpX Falloff")
        _style_grid(ax[0])
        ax0_r = ax[0].twinx()
        ax0_r.spines["right"].set_visible(True)
        ax0_r.spines["right"].set_color(PAL["teal"])
        ax0_r.plot(r_m, imp, "^:", color=PAL["teal"], ms=5.2, lw=1.1, label=r"$|E_z|/cB_\theta$")
        ax0_r.set_ylim(0.4, 1.08)
        ax0_r.set_ylabel(r"$|E_z|/cB_\theta$", color=PAL["teal"], fontsize=7.2)
        ax0_r.tick_params(axis="y", colors=PAL["teal"], labelsize=6.5)
        ax0_r.axhline(1.0, color=PAL["teal"], ls=":", lw=0.6)
        ax[0].legend(loc="upper right", fontsize=5.8)
        _panel_label(ax[0], "(a)", x=-0.26)

        # (b) 916 MHz dx / ppc convergence diagnostic
        x = np.arange(len(c916))
        w = 0.34
        rms_all = [float(r["rms_cB_24m_V_m"]) for r in c916]
        rms_lo = [float(r["rms_low_lt15MHz_V_m"]) for r in c916]
        ax[1].bar(x - w / 2, rms_all, w, color=PAL["navy"], label="Total RMS")
        ax[1].bar(x + w / 2, rms_lo, w, color=PAL["teal"], label="Coherent ($<15$ MHz)")
        ax[1].axhline(0.5 * rms_all[0], color=PAL["vermilion"], ls="--", lw=1.0,
                      label=r"Shot-noise $1/\sqrt{4}$")
        for xi, lo_v in zip(x, rms_lo):
            ax[1].text(xi + w / 2 + 0.03, lo_v + 6.0, f"{lo_v:.1f}",
                       ha="center", va="bottom", fontsize=5.4,
                       color=PAL["teal"], fontweight="bold")
        ax[1].set_xticks(x)
        ax[1].set_xticklabels(["Base\n(dx, 8)", "4× ppc\n(dx, 32)", "dx/2\n(dx/2, 8)"], fontsize=6.4)
        ax[1].set_ylim(0.0, max(rms_all) * 1.38)
        ax[1].set_ylabel(r"RMS $cB_\theta$ at 23.9 m [V/m]")
        ax[1].set_title(r"916 MHz $\Delta x$ / ppc Check")
        _style_grid(ax[1], axis="y")
        ax[1].legend(loc="upper right", fontsize=5.6)
        _panel_label(ax[1], "(b)", x=-0.20)

        # (c) 29x Debye-resolution reduction across 6 decades of plasma density
        dx_ld_916 = [1191.2, 595.6]
        r_lo_916 = [23.853 * float(c916[0]["rms_low_lt15MHz_V_m"]),
                    23.853 * float(c916[2]["rms_low_lt15MHz_V_m"])]
        r_tot_916 = [23.853 * float(c916[0]["rms_cB_24m_V_m"]),
                     23.853 * float(c916[2]["rms_cB_24m_V_m"])]

        dx_ld_300 = [float(r["dx_over_lambda_D"]) for r in c300]
        r_lo_300 = [float(r["r_times_rms_low_V"]) for r in c300]
        r_tot_300 = [float(r["probe_r_m"]) * float(r["rms_cB_V_m"]) for r in c300]

        ax[2].loglog(dx_ld_916, r_tot_916, "s--", color=PAL["navy"], ms=5, lw=1.1,
                     label="Total (916 MHz)")
        ax[2].loglog(dx_ld_300, r_tot_300, "s-", color=PAL["vermilion"], ms=5, lw=1.1,
                     label="Total (300 kHz)")
        ax[2].loglog(dx_ld_916, r_lo_916, "o--", color=PAL["teal"], ms=5.6, lw=1.4,
                     label="Coherent (916 MHz)")
        ax[2].loglog(dx_ld_300, r_lo_300, "o-", color=PAL["purple"], ms=5.6, lw=1.4,
                     label="Coherent (300 kHz)")
        ax[2].invert_xaxis()
        ax[2].set_xlabel(r"$\Delta x / \lambda_D$ (finer $\rightarrow$)")
        ax[2].set_ylabel(r"Scaled $r\cdot\mathrm{RMS}(cB_\theta)$ [V]")
        ax[2].set_title(r"29× $\Delta x/\lambda_D$ Reduction")
        _style_grid(ax[2], which="major")
        ax[2].legend(loc="lower left", fontsize=5.3)
        _panel_label(ax[2], "(c)", x=-0.22)

        fig.tight_layout(w_pad=1.2)
        return fig

    return cols, params, draw


def fig_mhd_sph_multiphysics():
    """Stage 2 Idefix MHD cavity/dipole & Stage 1 miluphcuda CUDA SPH scaling."""
    mhd_rows = _read_csv_rows(CAMPAIGN_DIR / "idefix_mhd_cavity.csv")
    sph_rows = _read_csv_rows(CAMPAIGN_DIR / "sph_fletcher_scaling.csv")

    cols = {
        "mhd": {k: [r[k] for r in mhd_rows] for k in mhd_rows[0]},
        "sph": {k: [r[k] for r in sph_rows] for k in sph_rows[0]},
    }
    params = {
        "source_csvs": ["idefix_mhd_cavity.csv", "sph_fletcher_scaling.csv"],
        "raizer_R_B_over_R0": float(mhd_rows[0]["R_raizer_R0"]),
    }

    def draw(plt):
        fig, ax = plt.subplots(1, 2, figsize=(STYLE["double_column"], 2.75))

        # (a) Stage 2 Idefix MHD: Cavity radius vs Raizer, late B_min refilling, dipole moment
        labels_m = ["Ideal 2D\n$B_\\parallel$", "Resistive 2D\n($\\eta=5$)", "Ideal 3D\n$B_\\perp$"]
        x = np.arange(len(mhd_rows))
        rc = [float(r["R_cav_max_R0"]) for r in mhd_rows]
        r_raizer = float(mhd_rows[0]["R_raizer_R0"])
        m_mA = [float(r["m_peak_Am2"]) * 1e3 for r in mhd_rows]
        b_late = [float(r["B_min_late"]) for r in mhd_rows]

        bars = ax[0].bar(x, rc, width=0.46, color=[PAL["navy"], PAL["vermilion"], PAL["teal"]],
                         edgecolor=PAL["ink"], lw=0.55)
        ax[0].axhline(r_raizer, color=PAL["ink"], ls="--", lw=1.0,
                      label=f"Raizer 1D $R_B = {r_raizer:.2f}\\,R_0$")
        for b, m_val, bl in zip(bars, m_mA, b_late):
            ax[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18,
                       f"$m={m_val:.1f}$ mA·m²\n$B_{{\\min}}={bl:.3f}B_0$",
                       ha="center", va="bottom", fontsize=5.8, color=PAL["ink"])
        ax[0].set_xticks(x)
        ax[0].set_xticklabels(labels_m)
        ax[0].set_ylim(0.0, r_raizer * 1.18)
        ax[0].set_ylabel(r"Max perpendicular cavity $R_{c,\max} / R_0$")
        ax[0].set_title("Stage 2 Idefix MHD Cavity & Resistive Refilling")
        _style_grid(ax[0], axis="y")
        ax[0].legend(loc="upper right", fontsize=6.2)
        _panel_label(ax[0], "(a)", x=-0.14)

        # (b) Stage 1 miluphcuda CUDA SPH: Oblique +55% charge boost & Fletcher 2–6 eV band
        xs = np.arange(len(sph_rows))
        q_mc = [float(r["Q_3d_equiv_mC"]) for r in sph_rows]
        t_ev = [float(r["T_eV_mean"]) for r in sph_rows]
        v_ex = [float(r["v_exp_kms"]) for r in sph_rows]
        lbl_s = ["30 km/s\n0° (normal)", "30 km/s\n30° (oblique)", "50 km/s\n30° (oblique)"]
        b_sph = ax[1].bar(xs, q_mc, width=0.46, color=[PAL["blue"], PAL["teal"], PAL["vermilion"]],
                          edgecolor=PAL["ink"], lw=0.55)
        for b, qv, tv, vv in zip(b_sph, q_mc, t_ev, v_ex):
            ax[1].text(b.get_x() + b.get_width() / 2, qv + 0.08,
                       f"{qv:.2f} mC\n$T={tv:.1f}$ eV, $v={vv:.1f}$ km/s",
                       ha="center", va="bottom", fontsize=5.7, color=PAL["ink"])
        # Oblique +55% callout arrow
        ax[1].annotate(
            "+55% oblique\nshear jetting",
            xy=(1.0, q_mc[1] + 0.55), xytext=(0.28, 2.05),
            fontsize=6.2, color=PAL["teal"], fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.9),
        )
        ax[1].set_xticks(xs)
        ax[1].set_xticklabels(lbl_s)
        ax[1].set_xlim(-0.58, 2.55)
        ax[1].set_ylim(0.0, max(q_mc) * 1.32)
        ax[1].set_ylabel(r"3D-equivalent free charge $Q$ [mC]")
        ax[1].set_title("Stage 1 CUDA SPH (miluphcuda + Non-Ideal Saha)")
        _style_grid(ax[1], axis="y")
        _panel_label(ax[1], "(b)", x=-0.14)

        fig.tight_layout(w_pad=1.3)
        return fig

    return cols, params, draw


FIGURES = {
    "validation": fig_validation,
    "charge_yield_vs_velocity": fig_charge_yield_vs_velocity,
    "closure_bracket": fig_closure_bracket,
    "pulse_spectrum": fig_pulse_spectrum,
    "sensitivity": fig_sensitivity,
    "multiscale_architecture": fig_multiscale_architecture,
    "picongpu_scaling": fig_picongpu_scaling,
    "warpx_vvuq": fig_warpx_vvuq,
    "mhd_sph_multiphysics": fig_mhd_sph_multiphysics,
}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def build(names, out: Path, plots: bool = True,
          formats: tuple[str, ...] = DEFAULT_FORMATS) -> dict:
    datadir, figdir = out / "data", out / "figures"
    datadir.mkdir(parents=True, exist_ok=True)
    if plots:
        figdir.mkdir(parents=True, exist_ok=True)
    plt = _pyplot() if plots else None
    if plots and plt is None:
        print("matplotlib not installed: writing data only")

    manifest = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "git": _git_state(), "versions": _versions(),
                "formats": list(formats) if plots else [], "figures": {}}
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
                written += _save(fig, figdir, name, formats=formats)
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
    ap.add_argument("--formats", nargs="+", default=list(DEFAULT_FORMATS),
                    choices=("svg", "pdf", "eps", "png"))
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for k, fn in FIGURES.items():
            print(f"  {k:<28} {(fn.__doc__ or '').strip()}")
        return 0
    names = a.only or list(FIGURES)
    m = build(names, a.out, plots=not a.no_plots, formats=tuple(a.formats))
    if m["git"]["dirty"]:
        print("NOTE: working tree is dirty -- commit before generating "
              "figures for a submission, so the manifest names real code.")
    print(f"wrote {a.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
