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

Visual architecture follows TikZ / PGFPlots conventions (TeX.SE #158668):
four-sided thin frames with inward major/minor ticks on all sides, STIX/LaTeX
serif math typography, subtle dotted coordinate grids, log-log slope triangles,
engineering dimension arrows, TikZ-style rounded nodes with drop shadows,
spy-lens zoom insets with tangent connectors, dumbbell/lollipop/slopegraph
encodings, and direct curve labels in place of cluttered legends.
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

#: Refined TikZ / PGFPlots scientific palette (high-contrast, colorblind-safe).
PAL = {
    "navy": "#1D3557",       # deep academic blue
    "blue": "#2A6F97",       # steel cerulean
    "teal": "#1B7F6E",       # viridian teal
    "vermilion": "#C0392B",  # crisp LaTeX brick red
    "orange": "#D96B27",     # warm burnt orange
    "amber": "#B8860B",      # muted ochre
    "purple": "#6B3FA0",     # royal violet
    "slate": "#52606D",      # cool graphite
    "ink": "#111827",        # near-black text & axes
    "grid": "#D1D5DB",       # subtle dotted grid
    "minor": "#E5E7EB",
    "shadow": "#D8DEE9",
}

#: PGFPlots / IEEE Transactions styling (single: 3.5 in, double: 7.16 in).
STYLE = {
    "single_column": 3.5,
    "double_column": 7.16,
    "rc": {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "cmr10", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.formatter.use_mathtext": True,
        "font.size": 8.5,
        "axes.titlesize": 8.8,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#111827",
        "axes.linewidth": 0.6,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.axisbelow": True,
        "legend.fontsize": 7.2,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#9CA3AF",
        "legend.fancybox": False,
        "legend.borderpad": 0.35,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.45,
        "legend.labelspacing": 0.3,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.top": True,
        "ytick.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.pad": 3.2,
        "ytick.major.pad": 3.2,
        "xtick.color": "#111827",
        "ytick.color": "#111827",
        "lines.linewidth": 1.15,
        "lines.markersize": 4.8,
        "patch.linewidth": 0.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    },
}


# ---------------------------------------------------------------------------
# TikZ / PGFPlots visual helpers
# ---------------------------------------------------------------------------

def _tint(hex_color: str, white_frac: float = 0.84) -> str:
    """Opaque white-blended RGB tint so EPS matches PDF/SVG/PNG identically."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(round(r * (1.0 - white_frac) + 255 * white_frac))
    g = int(round(g * (1.0 - white_frac) + 255 * white_frac))
    b = int(round(b * (1.0 - white_frac) + 255 * white_frac))
    return f"#{r:02x}{g:02x}{b:02x}"


def _pgf_grid(ax, which: str = "major", axis: str = "both") -> None:
    """Subtle PGFPlots-style dotted gridlines."""
    ax.grid(True, which=which, axis=axis, color=PAL["grid"], lw=0.45, ls=":")


def _panel_tag(ax, tag: str, subtitle: str = "", loc: str = "above") -> None:
    """Clean PGFPlots subpanel tag ``(a)`` with optional light subtitle."""
    if loc == "above":
        title = f"$\\mathbf{{({tag})}}$  {subtitle}" if subtitle else f"$\\mathbf{{({tag})}}$"
        ax.set_title(title, loc="left", fontsize=8.5, pad=4.5, color=PAL["ink"])
    else:
        ax.text(0.035, 0.94, f"$\\mathbf{{({tag})}}$", transform=ax.transAxes,
                fontsize=8.5, va="top", ha="left", color=PAL["ink"],
                bbox=dict(boxstyle="square,pad=0.12", fc="#FFFFFF", ec="none"),
                zorder=10)


def _halo(fc: str = "#FFFFFF", pad: float = 0.12) -> dict:
    """Opaque white halo behind inline text so gridlines never cut text."""
    return dict(boxstyle=f"square,pad={pad}", facecolor=fc, edgecolor="none")


def _slope_triangle(ax, x0: float, y0: float, factor_x: float, slope: float,
                    label: str, color: str, above: bool = False) -> None:
    """Classic PGFPlots log-log slope triangle with right-angle marker."""
    x1 = x0 * factor_x
    y1 = y0 * (factor_x ** slope)
    if above:
        # Horizontal leg along top (y1), vertical leg on left (x0)
        ax.plot([x0, x0, x1], [y0, y1, y1], color=color, lw=0.75, zorder=6)
        ax.text(np.sqrt(x0 * x1), y1 * 1.12, "1", ha="center", va="bottom",
                fontsize=6.8, color=color, bbox=_halo(pad=0.06), zorder=7)
        ax.text(x0 * 0.93, np.sqrt(y0 * y1), label, ha="right", va="center",
                fontsize=7.0, color=color, bbox=_halo(pad=0.06), zorder=7)
    else:
        # Horizontal leg along bottom (y0), vertical leg on right (x1)
        ax.plot([x0, x1, x1], [y0, y0, y1], color=color, lw=0.75, zorder=6)
        ax.text(np.sqrt(x0 * x1), y0 * 0.84, "1", ha="center", va="top",
                fontsize=6.8, color=color, bbox=_halo(pad=0.06), zorder=7)
        ax.text(x1 * 1.07, np.sqrt(y0 * y1), label, ha="left", va="center",
                fontsize=7.0, color=color, bbox=_halo(pad=0.06), zorder=7)


def _dim_arrow_v(ax, x: float, y0: float, y1: float, label: str, color: str,
                 x_text_offset: float = 0.08, log_y: bool = False) -> None:
    """TikZ-style vertical dimension arrow with perpendicular end-ticks ``|<->|``."""
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="<->,head_length=0.28,head_width=0.16",
                                color=color, lw=0.8), zorder=6)
    tick_w = 0.06
    ax.plot([x - tick_w, x + tick_w], [y0, y0], color=color, lw=0.7, zorder=6)
    ax.plot([x - tick_w, x + tick_w], [y1, y1], color=color, lw=0.7, zorder=6)
    ym = np.sqrt(y0 * y1) if log_y else 0.5 * (y0 + y1)
    ax.text(x + x_text_offset, ym, label, va="center", ha="left",
            fontsize=7.0, color=color, bbox=_halo(pad=0.08), zorder=7)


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
        h = max(4.2, 0.165 * n + 0.75)
        fig, ax = plt.subplots(figsize=(STYLE["double_column"], h))
        y = np.arange(n)[::-1]

        # Subtle alternating zebra rows + crisp PGFPlots vertical dotted grid
        for idx_row in range(0, n, 2):
            ax.axhspan(y[idx_row] - 0.5, y[idx_row] + 0.5, color="#F8FAFC", zorder=0)
        _pgf_grid(ax, axis="x")

        # Tolerance envelopes drawn as refined thin shaded bars with crisp end-caps
        log_tol = np.log10(np.clip(tol, 1.001, None))
        ax.barh(y, 2.0 * log_tol, left=-log_tol, height=0.52,
                color=_tint(PAL["blue"], 0.85), edgecolor=_tint(PAL["blue"], 0.45),
                lw=0.45, zorder=1, label="Published tolerance")

        ax.axvline(0.0, color=PAL["ink"], lw=0.75, ls="--", zorder=2)

        # Horizontal thin stems from unity to measured discrepancy (Cleveland style)
        log_r = np.log10(np.clip(ratio, 1e-6, None))
        for yi, xr, st in zip(y, log_r, statuses):
            c_stem = PAL["teal"] if st == "pass" else PAL["vermilion"]
            if abs(xr) > 0.02:
                ax.plot([0.0, xr], [yi, yi], color=c_stem, lw=0.75, zorder=3)

        styles = {
            "pass": (PAL["teal"], "o", "Within tolerance"),
            "open": (PAL["vermilion"], "D", "Documented open"),
            "fail": (PAL["vermilion"], "X", "Regression"),
        }
        for st_key, (col, mk, lbl) in styles.items():
            mask = np.array([s == st_key for s in statuses])
            if np.any(mask):
                ax.scatter(log_r[mask], y[mask], s=18, marker=mk, color=col,
                           edgecolors="#FFFFFF", linewidths=0.45, zorder=4, label=lbl)

        # Group separators (EOS/Shock | Plume/EMP | Jetting/Ambients)
        for sep_y, g_lbl in ((n - 16.5, "Stage 2–3: Plume & EMP"),
                             (n - 25.5, "Oblique Jetting & Ambient Drag")):
            if 0 < sep_y < n - 1:
                ax.axhline(sep_y, color=PAL["slate"], lw=0.55, ls="-", zorder=2)
                ax.text(2.12, sep_y - 0.15, g_lbl, ha="right", va="top",
                        fontsize=6.4, style="italic", color=PAL["slate"],
                        bbox=_halo(pad=0.06), zorder=5)
        ax.text(2.12, n - 0.65, "Stage 1: Vinet EOS & Phase Thresholds",
                ha="right", va="top", fontsize=6.4, style="italic",
                color=PAL["slate"], bbox=_halo(pad=0.06), zorder=5)

        ax.set_yticks(y)
        ax.set_yticklabels([c[:62] for c in cols["check"]], fontsize=6.2)
        ax.tick_params(axis="y", which="both", left=True, right=False)
        ax.set_xlim(-2.15, 2.18)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_xlabel(r"Discrepancy $\log_{10}(\mathrm{model} / \mathrm{reference})$")
        ax.set_title(
            f"Validation Benchmark Audit ({params['n_pass']}/{params['n_total']} within tolerance, "
            f"{params['n_open']} documented open)",
            loc="left", pad=6,
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.075),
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
        fig, ax = plt.subplots(1, 3, figsize=(STYLE["double_column"], 2.38))
        vk = v / 1e3
        q1 = np.maximum(res["Q_stage1"], 1e-20)
        qf = np.maximum(res["Q_frozen"], 1e-20)
        qe = np.maximum(res["Q_empirical"], 1e-20)

        for a in ax:
            a.axvspan(10.0, 28.0, color=_tint(PAL["slate"], 0.92), zorder=0)
            a.axvline(28.0, color=PAL["slate"], ls="--", lw=0.65, zorder=1)
            _pgf_grid(a)
            a.set_xlim(10, 72)
            a.set_xticks([10, 20, 30, 40, 50, 60, 70])

        # (a) Charge yield with recombination-loss envelope & direct curve labels
        ax[0].fill_between(vk, qf, q1, where=(q1 >= qf),
                           color=_tint(PAL["blue"], 0.84), zorder=1)
        ax[0].semilogy(vk, q1, color=PAL["navy"], lw=1.25, label="Formation $Q_0$", zorder=3)
        ax[0].semilogy(vk, qf, color=PAL["teal"], lw=1.25, label="Frozen $Q_f$", zorder=3)
        ax[0].semilogy(vk, qe, color=PAL["vermilion"], ls="--", lw=1.05,
                       label="Empirical", zorder=4)
        ax[0].text(18.5, 4e-6, "Partial\nvapour", ha="center", va="top",
                   fontsize=6.5, style="italic", color=PAL["slate"])
        ax[0].text(52.0, 4e-6, "Full plasma", ha="center", va="top",
                   fontsize=6.5, style="italic", color=PAL["teal"])
        ax[0].annotate("Recombination\nloss", xy=(47.0, 2.5e-8), xytext=(45.0, 2e-11),
                       fontsize=6.2, color=PAL["blue"], ha="center",
                       bbox=_halo(pad=0.06),
                       arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.65))
        ax[0].set(xlabel=r"Impact speed $v$ [$\mathrm{km\,s^{-1}}$]",
                  ylabel=r"Free charge $Q$ [$\mathrm{C}$]", ylim=(1e-16, 2e-5))
        ax[0].legend(loc="lower right", fontsize=6.4)
        _panel_tag(ax[0], "a", "Charge yield")

        # (b) Plume thermodynamic state (Zbar scaled x10 so all 3 curves read clearly)
        ax[1].plot(vk, res["T_eV"], color=PAL["vermilion"], lw=1.25, label=r"$T_e$ [$\mathrm{eV}$]")
        ax[1].plot(vk, 10.0 * np.asarray(res["Zbar"]), color=PAL["navy"], lw=1.2, ls="-.",
                   label=r"$10\,\bar{Z}$")
        ax[1].plot(vk, res["vapour_efficiency"], color=PAL["teal"], lw=1.15, ls="--",
                   label=r"$m_{\mathrm{vap}}/m_p$")
        ax[1].set(xlabel=r"Impact speed $v$ [$\mathrm{km\,s^{-1}}$]",
                  ylabel="Plume state quantity", ylim=(-0.2, 6.9))
        ax[1].legend(loc="upper left", fontsize=6.5)
        _panel_tag(ax[1], "b", "Plume state")

        # (c) 916 MHz field: reduced curve vs Close et al. (2013) + 3D3V PIConGPU overlay
        e916 = np.maximum(res["E_916MHz"], 1e-12)
        ax[2].semilogy(vk, e916, color=PAL["purple"], lw=1.25,
                       label=r"Reduced ($\xi=1$)")
        ax[2].axhline(CLOSE2013_E916, color=PAL["ink"], ls="--", lw=0.8,
                      label="Close et al. (2013)")
        # Overlay archived 3D3V PIConGPU points so panel (c) shows kinetic resolution!
        p_csv = CAMPAIGN_DIR / "picongpu_followup_sweep.csv"
        if p_csv.is_file():
            prows = [r for r in _read_csv_rows(p_csv) if r["group"] == "velocity"]
            vp = [float(r["v_kms"]) for r in prows]
            ep = [float(r["E_scaled_030m_V_m"]) for r in prows]
            ax[2].semilogy(vp, ep, "o", ms=3.8, color=PAL["navy"],
                           markeredgecolor="#FFFFFF", markeredgewidth=0.35,
                           label="3D3V PIConGPU", zorder=5)
        ax[2].set(xlabel=r"Impact speed $v$ [$\mathrm{km\,s^{-1}}$]",
                  ylabel=r"$E_{916\,\mathrm{MHz}}$ at $0.30\,\mathrm{m}$ [$\mathrm{V\,m^{-1}}$]",
                  ylim=(1e-6, 1e1))
        ax[2].legend(loc="lower right", fontsize=6.2)
        _panel_tag(ax[2], "c", "916 MHz radiation")

        fig.tight_layout(w_pad=1.0)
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
        fig, ax = plt.subplots(figsize=(STYLE["single_column"], 2.7))
        x = np.arange(3)
        free = [i for i, g in enumerate(gp) if not g]
        grnd = [i for i, g in enumerate(gp) if g]
        y_free = [e916[i] for i in free]
        y_grnd = [e916[i] for i in grnd]
        y_315 = [e315[i] for i in free]

        _pgf_grid(ax, axis="y")

        # Shaded 3D3V PIConGPU resolved band (256^3–320^3 at 50 km/s)
        ax.axhspan(0.504, 0.813, color=_tint(PAL["teal"], 0.82), zorder=0)
        ax.axhline(0.504, color=PAL["teal"], lw=0.5, ls=":", zorder=1)
        ax.axhline(0.813, color=PAL["teal"], lw=0.5, ls=":", zorder=1)
        ax.text(2.68, 0.64, r"3D3V PIConGPU ($256^3$–$320^3$)",
                fontsize=6.4, color=PAL["teal"], va="center", ha="right",
                bbox=_halo(fc=_tint(PAL["teal"], 0.82), pad=0.05))

        # Subtle PGFPlots ycomb stems
        for xi, y0, y1 in zip(x, y_free, y_grnd):
            ax.plot([xi - 0.13, xi - 0.13], [1.5e-5, y0], color=_tint(PAL["navy"], 0.55), lw=0.8, zorder=1)
            ax.plot([xi + 0.13, xi + 0.13], [1.5e-5, y1], color=_tint(PAL["vermilion"], 0.55), lw=0.8, zorder=1)

        ax.semilogy(x - 0.13, y_free, "o", ms=5.2, color=PAL["navy"],
                    markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                    label="916 MHz, free space", zorder=4)
        ax.semilogy(x + 0.13, y_grnd, "s", ms=4.8, color=PAL["vermilion"],
                    markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                    label="916 MHz, ground plane", zorder=4)
        ax.semilogy(x, y_315, "^", ms=5.0, color="#FFFFFF",
                    markeredgecolor=PAL["amber"], markeredgewidth=1.0,
                    label="315 MHz, free space", zorder=5)

        ax.axhline(CLOSE2013_E916, color=PAL["ink"], ls="--", lw=0.8,
                   label="Close et al. (2013)", zorder=3)

        # TikZ vertical dimension arrow with perpendicular ticks |<->|
        br = params["bracket_916MHz_free_space"]
        _dim_arrow_v(ax, 2.34, y_free[0], y_free[2], f"${br:.0f}\\times$",
                     PAL["vermilion"], x_text_offset=0.09, log_y=True)

        ax.set_xticks(x)
        ax.set_xticklabels([r"Debye" "\n" r"$(\xi=1)$",
                            r"Calibrated" "\n" r"$(\xi=30)$",
                            r"Fletcher" "\n" r"$(\xi=191)$"])
        ax.set_xlim(-0.45, 2.82)
        ax.set_ylim(1.5e-5, 2.2e0)
        ax.set_ylabel(r"Peak field at $0.30\,\mathrm{m}$ [$\mathrm{V\,m^{-1}}$]")
        ax.set_title(r"Closure Bracket ($1\,\mathrm{pg}$ Fe$\to$Al, $50\,\mathrm{km\,s^{-1}}$)",
                     loc="left", pad=5)
        ax.legend(loc="upper left", fontsize=6.4)
        fig.tight_layout()
        return fig

    return cols, params, draw


def fig_pulse_spectrum():
    """Reference-case E(t) and |E(f)| with TikZ spy zoom inset and measured bands."""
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
        from matplotlib.patches import ConnectionPatch, Rectangle

        fig, ax = plt.subplots(1, 2, figsize=(STYLE["double_column"], 2.55))
        t_us = e.t * 1e6

        # (a) Time-domain waveform + TikZ \spy zoom box with dual tangent connectors
        _pgf_grid(ax[0])
        ax[0].axhline(0.0, color=PAL["slate"], lw=0.5)
        ax[0].plot(t_us, e.E_t, color=PAL["navy"], lw=0.95, zorder=3)
        ax[0].set(xlabel=r"Time $t$ [$\mu\mathrm{s}$]",
                  ylabel=r"Electric field $E(t)$ [$\mathrm{V\,m^{-1}}$]",
                  xlim=(-0.03, float(t_us[-1]) * 1.02),
                  ylim=(-0.95, 0.62))
        _panel_tag(ax[0], "a", "Time-domain EMP transient")

        # Exact spy region around initial sharp transient (0..35 ns)
        t_lo = 0.0
        t_hi = 0.035
        y_lo, y_hi = -0.90, 0.55
        spy_rect = Rectangle((t_lo, y_lo), t_hi - t_lo, y_hi - y_lo,
                             facecolor=_tint(PAL["vermilion"], 0.88),
                             edgecolor=PAL["vermilion"], lw=0.7, ls="-", zorder=2)
        ax[0].add_patch(spy_rect)

        # Inset placed cleanly via manual axes position (zero tight_layout warnings)
        axins = ax[0].inset_axes([0.36, 0.36, 0.60, 0.58])
        m = (t_us >= t_lo) & (t_us <= t_hi)
        axins.set_facecolor("#FFFFFF")
        _pgf_grid(axins)
        axins.axhline(0.0, color=PAL["slate"], lw=0.45)
        axins.plot(t_us[m] * 1e3, e.E_t[m], color=PAL["vermilion"], lw=0.95, zorder=3)
        axins.set_xlim(0.0, t_hi * 1e3)
        axins.set_ylim(y_lo, y_hi)
        axins.set_xlabel(r"$t$ [$\mathrm{ns}$]", fontsize=6.6, labelpad=1.5)
        axins.tick_params(labelsize=6.2, top=True, right=True, direction="in")
        axins.text(0.96, 0.91, "Spy: $0$–$35\\,\\mathrm{ns}$",
                   transform=axins.transAxes, ha="right", va="top",
                   fontsize=6.4, color=PAL["vermilion"], bbox=_halo(pad=0.06))
        for sp in axins.spines.values():
            sp.set_color(PAL["vermilion"])
            sp.set_linewidth(0.75)

        # Dual TikZ tangent connectors from spy box to inset frame
        for (x_s, y_s), (x_i, y_i) in (((t_hi, y_hi), (0.0, y_hi)),
                                       ((t_hi, y_lo), (0.0, y_lo))):
            con = ConnectionPatch(xyA=(x_s, y_s), coordsA=ax[0].transData,
                                  xyB=(x_i, y_i), coordsB=axins.transData,
                                  color=PAL["vermilion"], lw=0.6, ls="--")
            fig.add_artist(con)

        # (b) Energy spectral density with passbands & grid-limited region
        f_mhz = e.f[1:] / 1e6
        psd = np.maximum(e.psd[1:], 1e-35)
        _pgf_grid(ax[1])
        ax[1].axvspan(F_RESOLVED / 1e6, f_mhz[-1],
                      color=_tint(PAL["slate"], 0.89), zorder=0)
        ax[1].axvline(F_RESOLVED / 1e6, color=PAL["slate"], ls="-", lw=0.55, zorder=1)
        ax[1].loglog(f_mhz, psd, color=PAL["navy"], lw=1.05, zorder=3)

        ax[1].text(np.sqrt((F_RESOLVED / 1e6) * f_mhz[-1]), 3e-29,
                   "Grid-limited\n($f > 200\\,\\mathrm{MHz}$)",
                   ha="center", va="bottom", fontsize=6.5,
                   style="italic", color=PAL["slate"],
                   bbox=_halo(fc=_tint(PAL["slate"], 0.89), pad=0.06))

        for b_hz, col_b, lbl_b in ((315e6, PAL["teal"], r"$315\,\mathrm{MHz}$"),
                                   (916e6, PAL["purple"], r"$916\,\mathrm{MHz}$")):
            ax[1].axvline(b_hz / 1e6, color=col_b, ls=":", lw=0.95, zorder=2)
            ax[1].text(b_hz / 1e6 * 1.15, 2e-26, lbl_b, rotation=90,
                       va="bottom", ha="left", fontsize=6.4, color=col_b,
                       bbox=_halo(fc=_tint(PAL["slate"], 0.89), pad=0.04))

        ax[1].axvline(f_peak_low / 1e6, color=PAL["vermilion"], ls="--", lw=0.85, zorder=4)
        pk_psd = psd[np.argmin(np.abs(f_mhz - f_peak_low / 1e6))]
        ax[1].scatter([f_peak_low / 1e6], [pk_psd], s=18, color=PAL["vermilion"],
                      edgecolors="#FFFFFF", linewidths=0.45, zorder=5)
        ax[1].annotate(
            f"Resolved peak\n${f_peak_low/1e6:.1f}\\,\\mathrm{{MHz}}$",
            xy=(f_peak_low / 1e6, pk_psd),
            xytext=(3.0, 4e-21),
            fontsize=6.6, color=PAL["vermilion"], bbox=_halo(pad=0.08),
            arrowprops=dict(arrowstyle="->,head_length=0.3,head_width=0.18",
                            color=PAL["vermilion"], lw=0.75,
                            connectionstyle="arc3,rad=-0.15"),
        )
        ax[1].set(xlabel=r"Frequency $f$ [$\mathrm{MHz}$]",
                  ylabel=r"$|E(f)|^2$ [$\mathrm{V^2\,m^{-2}\,Hz^{-2}}$]",
                  xlim=(1.0, float(f_mhz[-1])), ylim=(1e-30, 5e-19))
        _panel_tag(ax[1], "b", "Energy spectral density")

        fig.subplots_adjust(left=0.09, right=0.985, top=0.88, bottom=0.19, wspace=0.32)
        return fig

    return {"time": cols_t, "spectrum": cols_f}, params, draw


SENS = {
    "n_decay": np.linspace(1.5, 3.0, 5),
    "core_scale": np.linspace(0.5, 1.5, 5),
    "plume_expansion_factor": np.linspace(2.0, 5.0, 5),
    "separation_factor": np.linspace(0.5, 2.0, 5),
}

_SENS_LABELS = {
    "n_decay": r"Shock decay $n$",
    "core_scale": r"Core scale $r_c$",
    "plume_expansion_factor": r"Plume expansion",
    "separation_factor": r"Separation $\xi$",
}


def fig_sensitivity():
    """Ranked lollipop tornado of Q and E(916 MHz) over semi-free parameters."""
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

        order = np.argsort([max(q, e) for q, e in zip(spans_q, spans_e)])
        names_ord = [names[i] for i in order]
        sq = [spans_q[i] for i in order]
        se = [spans_e[i] for i in order]
        y = np.arange(len(names_ord))
        dy = 0.16

        _pgf_grid(ax, axis="x")
        xmax = max(sq + se + [0.5])

        # Sleek PGFPlots horizontal stems + circular/square dots (no chunky bars)
        for yi, qv, ev in zip(y, sq, se):
            ax.plot([0.0, qv], [yi + dy, yi + dy], color=PAL["navy"], lw=1.4, zorder=2)
            ax.plot([0.0, ev], [yi - dy, yi - dy], color=PAL["vermilion"], lw=1.4, zorder=2)
            ax.text(qv + 0.04 * xmax, yi + dy, f"${qv:.2f}$", va="center", ha="left",
                    fontsize=6.8, color=PAL["navy"], bbox=_halo(pad=0.04))
            ax.text(ev + 0.04 * xmax, yi - dy, f"${ev:.2f}$", va="center", ha="left",
                    fontsize=6.8, color=PAL["vermilion"], bbox=_halo(pad=0.04))

        ax.scatter(sq, y + dy, s=28, marker="o", color=PAL["navy"],
                   edgecolors="#FFFFFF", linewidths=0.5, label=r"Frozen charge $Q$", zorder=4)
        ax.scatter(se, y - dy, s=24, marker="s", color=PAL["vermilion"],
                   edgecolors="#FFFFFF", linewidths=0.5, label=r"$E(916\,\mathrm{MHz})$", zorder=4)

        ax.set_yticks(y)
        ax.set_yticklabels([_SENS_LABELS.get(n, n) for n in names_ord])
        ax.set_xlim(0.0, xmax * 1.26)
        ax.set_ylim(-0.55, len(names_ord) - 0.45)
        ax.set_xlabel("Span across parameter range [decades]")
        ax.set_title("Semi-Free Parameter Sensitivity", loc="left", pad=5)
        ax.legend(loc="lower right", fontsize=6.6)
        fig.tight_layout()
        return fig

    return cols, params, draw


# ---------------------------------------------------------------------------
# Multiphysics architecture + solver-backed campaign figures (6–9)
# ---------------------------------------------------------------------------

def fig_multiscale_architecture():
    """Log-space vs. log-time multiphysics waterfall and regime map (Fig. 1)."""
    stages = [
        ("LAMMPS (MD)",            1e-13, 1e-10, 1e-9,   3e-8,   "S1a: Atomistic crater & ejecta", "navy"),
        ("miluphcuda (CUDA SPH)",  1e-10, 4e-8,  1e-5,   5e-3,   "S1b: Oblique shock & Saha",      "teal"),
        ("M2C (Eulerian + Saha)",  1e-9,  3e-7,  1e-4,   2e-2,   "S1c: Multi-material hydro",      "blue"),
        ("hvi_emp (Reduced ODE)",  1e-8,  1e-5,  1e-3,   4e-1,   "S2a: Self-similar freeze-out",   "amber"),
        ("Idefix (2D/3D MHD)",     1e-6,  1e-3,  1e-1,   1e2,    "S2b: Diamagnetic cavity",        "purple"),
        ("PIConGPU (3D3V PIC)",    1e-11, 3e-9,  1e-3,   3.6e-1, "S3a: 916 MHz kinetic EMP",       "orange"),
        ("WarpX (2D-RZ Implicit)", 1e-7,  1e-4,  1e0,    5e3,    "S3b: Coupled M2C$\\to$PIC",      "vermilion"),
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

        fig, ax = plt.subplots(figsize=(STYLE["double_column"], 3.85))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(2e-14, 4e-3)
        ax.set_ylim(2e-10, 4e4)
        _pgf_grid(ax)

        # Shaded relativistic causal cone (r > c*t) & ballistic corridor (10–72 km/s)
        t_line = np.logspace(-14, -2.3, 300)
        c_light = 2.99792458e8
        ax.fill_between(t_line, c_light * t_line, 1e6,
                        color=_tint(PAL["vermilion"], 0.93), zorder=0)
        ax.loglog(t_line, c_light * t_line, ls="--", color=PAL["vermilion"], lw=0.85, zorder=1)
        ax.text(1.5e-13, 1.3e-4, r"Causal light cone $r = ct$", rotation=27.5,
                fontsize=6.8, color=PAL["vermilion"],
                bbox=_halo(fc=_tint(PAL["vermilion"], 0.93), pad=0.08), zorder=2)

        ax.fill_between(t_line, 1e4 * t_line, 7.2e4 * t_line,
                        color=_tint(PAL["slate"], 0.92), zorder=0)
        ax.loglog(t_line, 5e4 * t_line, ls=":", color=PAL["slate"], lw=0.75, zorder=1)
        ax.text(4.0e-13, 6.0e-8, "Ballistic ($10$–$72\\,\\mathrm{km\\,s^{-1}}$)",
                rotation=26.5, fontsize=6.4, style="italic", color=PAL["slate"],
                bbox=_halo(pad=0.06), zorder=2)

        # RF measurement wavelength reference line (916 MHz -> lambda = 0.327 m)
        ax.axhline(0.327, color=PAL["orange"], ls=":", lw=0.65, zorder=1)
        ax.text(3.2e-14, 0.45, r"$\lambda_{916\,\mathrm{MHz}} = 0.33\,\mathrm{m}$",
                fontsize=6.3, color=PAL["orange"], va="bottom", ha="left",
                bbox=_halo(fc=_tint(PAL["vermilion"], 0.93), pad=0.05), zorder=2)

        # Step 1: Draw subtle dashed domain footprints for every solver
        for name, t0, t1, l0, l1, _role, ck in stages:
            col = PAL[ck]
            rect = FancyBboxPatch(
                (t0, l0), t1 - t0, l1 - l0,
                boxstyle="square,pad=0.0",
                facecolor=_tint(col, 0.87), edgecolor=col,
                linewidth=0.85, linestyle="-", zorder=2,
            )
            ax.add_patch(rect)

        # Step 2: Place clean TikZ callout pill nodes with drop shadows & short pin lines
        # (guaranteed zero overlap with borders, other labels, or arrows!)
        callout_cards = [
            # (solver_name, anchor_xy_in_box, card_xy, color_key, title, sub)
            ("LAMMPS (MD)", (3e-11, 5e-9), (3.5e-9, 5e-9), "navy",
             r"$\mathbf{S1a}$ LAMMPS (MD)", "Atomistic crater & ejecta"),
            ("miluphcuda (CUDA SPH)", (6e-10, 4e-5), (4e-10, 1.8e-7), "teal",
             r"$\mathbf{S1b}$ miluphcuda (SPH)", "Oblique shock + Saha"),
            ("M2C (Eulerian + Saha)", (2e-8, 3e-4), (2.2e-6, 1.5e-5), "blue",
             r"$\mathbf{S1c}$ M2C (Hydro)", "Multi-material + Saha"),
            ("hvi_emp (Reduced ODE)", (8e-7, 2e-2), (2.4e-5, 3e-3), "amber",
             r"$\mathbf{S2a}$ hvi_emp (ODE)", "Self-similar freeze-out"),
            ("Idefix (2D/3D MHD)", (1.5e-4, 4e0), (2.5e-4, 8e2), "purple",
             r"$\mathbf{S2b}$ Idefix (MHD)", "Diamagnetic cavity"),
            ("PIConGPU (3D3V PIC)", (1.8e-10, 3e-2), (6e-12, 8e0), "orange",
             r"$\mathbf{S3a}$ PIConGPU (3D3V)", "916 MHz kinetic EMP"),
            ("WarpX (2D-RZ Implicit)", (3e-6, 1.5e2), (2.2e-8, 4.5e3), "vermilion",
             r"$\mathbf{S3b}$ WarpX (2D-RZ)", r"Coupled M2C$\to$PIC"),
        ]
        for _name, (ax_x, ax_y), (cx, cy), ck, title, sub in callout_cards:
            col = PAL[ck]
            ax.scatter([ax_x], [ax_y], s=14, color=col, edgecolors="#FFFFFF",
                       linewidths=0.45, zorder=7)
            ax.annotate(
                f"{title}\n{sub}",
                xy=(ax_x, ax_y), xytext=(cx, cy),
                ha="center", va="center", fontsize=6.4, color=PAL["ink"],
                bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.18",
                          facecolor="#FFFFFF", edgecolor=col, linewidth=0.85),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.75,
                                shrinkA=2, shrinkB=2),
                zorder=8,
            )

        # Clean physical handoff arrows between domain footprints
        handoffs = [
            ((1.0e-10, 1.2e-8), (1.0e-10, 1.0e-5), -0.18),   # MD -> SPH
            ((1.0e-7,  2.0e-2), (1.0e-7,  1.0e0),   0.18),   # M2C -> WarpX
            ((3.0e-7,  2.0e-3), (1.0e-6,  1.0e-2), -0.15),   # M2C -> ODE
            ((1.0e-5,  1.5e-1), (1.0e-5,  1.0e0),   0.15),   # ODE -> MHD
            ((1.0e-8,  2.0e-1), (3.0e-9,  2.0e-1),  0.22),   # ODE -> PIConGPU
        ]
        for p0, p1, rad in handoffs:
            ax.annotate(
                "", xy=p1, xytext=p0,
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.35,head_width=0.20",
                    color=PAL["ink"], lw=0.8,
                    connectionstyle=f"arc3,rad={rad}",
                ),
                zorder=6,
            )

        ax.set_xlabel(r"Physical timescale $t$ [$\mathrm{s}$]")
        ax.set_ylabel(r"Spatial domain scale $L$ [$\mathrm{m}$]")
        ax.set_title("Multiphysics HVI-EMP Simulation Architecture (12 Decades in Space, 9 Decades in Time)",
                     loc="left", pad=6)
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
        from matplotlib.ticker import FixedFormatter, FixedLocator

        fig, ax = plt.subplots(1, 3, figsize=(STYLE["double_column"], 2.55))

        # (a) Velocity scaling + PGFPlots log-log slope triangle + reduced closure band
        _pgf_grid(ax[0])
        v_red = np.array([float(r["v_kms"]) for r in v_rows if r["grid"] == "256^3"])
        r_deb = np.array([float(r["red_debye"]) for r in v_rows if r["grid"] == "256^3"])
        r_cal = np.array([float(r["red_calibrated"]) for r in v_rows if r["grid"] == "256^3"])
        r_flt = np.array([float(r["red_fletcher"]) for r in v_rows if r["grid"] == "256^3"])
        ax[0].fill_between(v_red, r_deb, r_flt, color=_tint(PAL["slate"], 0.89), zorder=0)
        ax[0].loglog(v_red, r_flt, color=PAL["slate"], lw=0.5, ls=":", zorder=1)
        ax[0].loglog(v_red, r_deb, color=PAL["slate"], lw=0.5, ls=":", zorder=1)
        ax[0].loglog(v_red, r_cal, color=PAL["slate"], ls="--", lw=0.9,
                     label=r"Reduced ($\xi=30$)", zorder=2)

        v_grid = np.linspace(26.0, 76.0, 80)
        y_fit = np.exp(int_all) * v_grid**beta_all
        ax[0].loglog(v_grid, y_fit, color=PAL["vermilion"], ls="-", lw=1.05, zorder=3)
        # Classic PGFPlots log-log slope triangle!
        _slope_triangle(ax[0], 34.0, np.exp(int_all) * 34.0**beta_all * 2.1,
                        1.45, beta_all, rf"$\beta={beta_all:.2f}$",
                        PAL["vermilion"], above=True)

        ax[0].loglog(vl, el, "o", ms=4.8, color=PAL["navy"],
                     markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                     label=r"PIConGPU $256^3$", zorder=4)
        if vel_til:
            ax[0].loglog([float(r["v_kms"]) for r in vel_til],
                         [float(r["E_scaled_030m_V_m"]) for r in vel_til],
                         "D", ms=5.0, color=PAL["vermilion"],
                         markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                         label="28 km/s (Tillotson)", zorder=5)
        r320 = [r for r in v_rows if r["grid"] == "320^3"]
        if r320:
            ax[0].loglog([50.0], [float(r320[0]["E_scaled_030m"])], "s", ms=4.8,
                         color=PAL["teal"], markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                         label=r"50 km/s ($320^3$)", zorder=5)

        ax[0].set_xlim(25.0, 80.0)
        ax[0].set_ylim(5e-4, 60.0)
        ax[0].xaxis.set_major_locator(FixedLocator([28, 32, 40, 50, 60, 72]))
        ax[0].xaxis.set_major_formatter(FixedFormatter(["28", "32", "40", "50", "60", "72"]))
        ax[0].xaxis.set_minor_locator(FixedLocator([]))
        ax[0].set_xlabel(r"Impact speed $v$ [$\mathrm{km\,s^{-1}}$]")
        ax[0].set_ylabel(r"$r\cdot c|\mathbf{B}| / 0.30\,\mathrm{m}$ [$\mathrm{V\,m^{-1}}$]")
        ax[0].legend(loc="lower right", fontsize=5.8)
        _panel_tag(ax[0], "a", "Velocity scaling")

        # (b) Material sweep as sleek PGFPlots ycomb lollipop with factor dimension arrows
        _pgf_grid(ax[1], axis="y")
        by_lbl = {r["label"]: r for r in f_rows}
        mat_keys = ["Al->Al 50 km/s", "Fe->Al 50 km/s", "Fe->W 50 km/s"]
        m_rows = [by_lbl[k] for k in mat_keys if k in by_lbl]
        xm = np.arange(len(m_rows))
        em = [float(r["E_scaled_030m_V_m"]) for r in m_rows]
        m_cols = [PAL["teal"], PAL["navy"], PAL["vermilion"]]
        for xi, yi, col in zip(xm, em, m_cols):
            ax[1].plot([xi, xi], [0.06, yi], color=col, lw=1.6, zorder=2)
            ax[1].scatter([xi], [yi], s=42, color=col, edgecolors="#FFFFFF",
                          linewidths=0.6, zorder=4)
            ax[1].text(xi, yi * 1.38, f"${yi:.2f}$", ha="center", va="bottom",
                       fontsize=7.0, color=col, bbox=_halo(pad=0.05))
        # Factor callout dimension arrow (Al->Al to Fe->W: 31.3x)
        _dim_arrow_v(ax[1], 2.38, em[0], em[2], f"${em[2]/em[0]:.1f}\\times$",
                     PAL["slate"], x_text_offset=0.08, log_y=True)
        ax[1].text(0.5, 0.06, r"All cases: $E_\perp / c|\mathbf{B}| = 1.01$",
                   transform=ax[1].transAxes, ha="center", va="bottom",
                   fontsize=6.4, style="italic", color=PAL["slate"],
                   bbox=_halo(pad=0.06))
        ax[1].set_yscale("log")
        ax[1].set_xticks(xm)
        ax[1].set_xticklabels([r"Al$\to$Al", r"Fe$\to$Al", r"Fe$\to$W"])
        ax[1].set_xlim(-0.48, 3.22)
        ax[1].set_ylim(0.06, 35.0)
        ax[1].set_xlabel(r"Material pair ($50\,\mathrm{km\,s^{-1}}$)")
        ax[1].set_ylabel(r"Field at $0.30\,\mathrm{m}$ [$\mathrm{V\,m^{-1}}$]")
        _panel_tag(ax[1], "b", "Target material")

        # (c) Oblique-incidence slopegraph: PIConGPU 1D projection (-85%/-92%) vs 2D SPH (+55%)
        _pgf_grid(ax[2], axis="y")
        ax[2].axhline(1.0, color=PAL["ink"], ls="--", lw=0.7, zorder=1)
        x_ang = np.array([0.0, 30.0, 45.0])
        # Normalized to 0 deg = 1.0
        r50_30 = float(by_lbl["Fe->Al 50 km/s (30 deg)"]["E_scaled_030m_V_m"]) / float(by_lbl["Fe->Al 50 km/s"]["E_scaled_030m_V_m"])
        r60_45 = float(by_lbl["Fe->Al 60 km/s (45 deg)"]["E_scaled_030m_V_m"]) / float(by_lbl["Fe->Al 60 km/s"]["E_scaled_030m_V_m"])
        # 2D CUDA SPH oblique charge ratio (30 deg vs 0 deg = 1.554)
        sph_r = _read_csv_rows(CAMPAIGN_DIR / "sph_fletcher_scaling.csv")
        q_n0 = float(sph_r[0]["Q_3d_equiv_mC"])
        q_o30 = float(sph_r[1]["Q_3d_equiv_mC"])

        ax[2].plot([0.0, 30.0], [1.0, q_o30 / q_n0], "o-", color=PAL["teal"], lw=1.35,
                   ms=5.0, markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                   label="2D SPH $Q$ (shear jet)", zorder=4)
        ax[2].plot([0.0, 30.0], [1.0, r50_30], "s--", color=PAL["navy"], lw=1.2,
                   ms=4.6, markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                   label=r"PIC $50\,\mathrm{km\,s^{-1}}$ ($v\cos\theta$)", zorder=4)
        ax[2].plot([0.0, 45.0], [1.0, r60_45], "^:", color=PAL["purple"], lw=1.2,
                   ms=5.0, markeredgecolor="#FFFFFF", markeredgewidth=0.45,
                   label=r"PIC $60\,\mathrm{km\,s^{-1}}$ ($v\cos\theta$)", zorder=4)

        ax[2].text(31.8, q_o30 / q_n0, r"$+55\%$", va="center", ha="left",
                   fontsize=6.8, color=PAL["teal"], bbox=_halo(pad=0.05))
        ax[2].text(31.8, r50_30 - 0.02, r"$-85\%$", va="center", ha="left",
                   fontsize=6.8, color=PAL["navy"], bbox=_halo(pad=0.05))
        ax[2].text(45.0, r60_45 + 0.14, r"$-92\%$", va="bottom", ha="center",
                   fontsize=6.8, color=PAL["purple"], bbox=_halo(pad=0.05))

        ax[2].set_xticks(x_ang)
        ax[2].set_xticklabels([r"$0^\circ$", r"$30^\circ$", r"$45^\circ$"])
        ax[2].set_xlim(-4.0, 51.0)
        ax[2].set_ylim(0.0, 1.85)
        ax[2].set_xlabel(r"Impact angle $\theta$ from normal")
        ax[2].set_ylabel(r"Ratio to normal incidence")
        ax[2].legend(loc="lower left", fontsize=5.7)
        _panel_tag(ax[2], "c", "Oblique paradox")

        fig.tight_layout(w_pad=1.05)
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
        from matplotlib.gridspec import GridSpec

        fig = plt.figure(figsize=(STYLE["double_column"], 2.65))
        gs = GridSpec(2, 3, figure=fig, height_ratios=[1.55, 1.0],
                      hspace=0.08, wspace=0.34,
                      left=0.085, right=0.985, top=0.88, bottom=0.18)

        # (a) Stacked PGFPlots groupplot: top = radial falloff vs 1/r, bottom = |Ez|/cB -> 1
        ax_a1 = fig.add_subplot(gs[0, 0])
        ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)
        r_m = np.array([float(r["probe_r_m"]) for r in emp_rows])
        ez = np.array([float(r["peak_Ez_V_m"]) for r in emp_rows])
        cb = np.array([float(r["peak_cBtheta_V_m"]) for r in emp_rows])
        imp = np.array([float(r["Ez_over_cB"]) for r in emp_rows])

        _pgf_grid(ax_a1)
        r_ref = np.linspace(11.0, 50.0, 60)
        ax_a1.plot(r_ref, cb[0] * r_m[0] / r_ref, color=PAL["slate"], ls=":", lw=0.85,
                   label=r"$\propto 1/r$")
        ax_a1.plot(r_m, cb, "o-", color=PAL["navy"], ms=4.4,
                   markeredgecolor="#FFFFFF", markeredgewidth=0.4, label=r"$c|B_\theta|$")
        ax_a1.plot(r_m, ez, "s--", color=PAL["vermilion"], ms=4.2,
                   markeredgecolor="#FFFFFF", markeredgewidth=0.4, label=r"$|E_z|$")
        ax_a1.set_xlim(8.0, 52.0)
        ax_a1.set_ylim(100.0, 1280.0)
        ax_a1.set_ylabel(r"Field [$\mathrm{V\,m^{-1}}$]")
        ax_a1.tick_params(labelbottom=False)
        ax_a1.legend(loc="upper right", fontsize=5.9)
        _panel_tag(ax_a1, "a", r"M2C$\to$WarpX falloff")

        _pgf_grid(ax_a2)
        ax_a2.axhline(1.0, color=PAL["ink"], ls="--", lw=0.7)
        ax_a2.plot(r_m, imp, "^-", color=PAL["teal"], ms=4.4,
                   markeredgecolor="#FFFFFF", markeredgewidth=0.4)
        ax_a2.set_ylim(0.50, 1.08)
        ax_a2.set_yticks([0.6, 0.8, 1.0])
        ax_a2.set_xlabel(r"Probe radius $r$ [$\mathrm{m}$]")
        ax_a2.set_ylabel(r"$|E_z|/cB_\theta$")

        # (b) 916 MHz dx / ppc dumbbell diagnostic (Total RMS vs Coherent <15 MHz)
        ax_b = fig.add_subplot(gs[:, 1])
        _pgf_grid(ax_b, axis="y")
        x = np.arange(len(c916))
        rms_all = [float(r["rms_cB_24m_V_m"]) for r in c916]
        rms_lo = [float(r["rms_low_lt15MHz_V_m"]) for r in c916]
        ax_b.axhline(0.5 * rms_all[0], color=PAL["vermilion"], ls="--", lw=0.85,
                     label=r"Shot-noise $1/\sqrt{4}$", zorder=1)
        ax_b.axhspan(min(rms_lo) * 0.85, max(rms_lo) * 1.15,
                     color=_tint(PAL["teal"], 0.85), zorder=0)
        for xi, hi_v, lo_v in zip(x, rms_all, rms_lo):
            ax_b.plot([xi, xi], [lo_v, hi_v], color=PAL["slate"], lw=1.0, ls=":", zorder=2)
            ax_b.text(xi, hi_v + 12.0, f"${hi_v:.0f}$", ha="center", va="bottom",
                      fontsize=6.6, color=PAL["navy"], bbox=_halo(pad=0.04))
            ax_b.text(xi, lo_v + 10.0, f"${lo_v:.1f}$", ha="center", va="bottom",
                      fontsize=6.6, color=PAL["teal"], bbox=_halo(pad=0.04))
        ax_b.scatter(x, rms_all, s=38, marker="s", color=PAL["navy"],
                     edgecolors="#FFFFFF", linewidths=0.5, label="Total RMS", zorder=4)
        ax_b.scatter(x, rms_lo, s=40, marker="o", color=PAL["teal"],
                     edgecolors="#FFFFFF", linewidths=0.5,
                     label=r"Coherent ($<15\,\mathrm{MHz}$)", zorder=5)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(["Base\n($\\Delta x, 8$)", "$4\\times$ ppc\n($\\Delta x, 32$)",
                              "$\\Delta x/2$\n($\\Delta x/2, 8$)"])
        ax_b.set_xlim(-0.5, 2.5)
        ax_b.set_ylim(0.0, 355.0)
        ax_b.set_xlabel("Refinement case ($916\\,\\mathrm{MHz}$)")
        ax_b.set_ylabel(r"$\mathrm{RMS}(cB_\theta)$ at $23.9\,\mathrm{m}$ [$\mathrm{V\,m^{-1}}$]")
        ax_b.legend(loc="upper left", fontsize=5.8)
        _panel_tag(ax_b, "b", r"$\Delta x$ / ppc diagnostic")

        # (c) 29x Debye-resolution reduction across 6 decades of plasma density
        ax_c = fig.add_subplot(gs[:, 2])
        _pgf_grid(ax_c)
        dx_ld_916 = np.array([1191.2, 595.6])
        r_lo_916 = np.array([23.853 * float(c916[0]["rms_low_lt15MHz_V_m"]),
                             23.853 * float(c916[2]["rms_low_lt15MHz_V_m"])])
        r_tot_916 = np.array([23.853 * float(c916[0]["rms_cB_24m_V_m"]),
                              23.853 * float(c916[2]["rms_cB_24m_V_m"])])

        dx_ld_300 = np.array([float(r["dx_over_lambda_D"]) for r in c300])
        r_lo_300 = np.array([float(r["r_times_rms_low_V"]) for r in c300])
        r_tot_300 = np.array([float(r["probe_r_m"]) * float(r["rms_cB_V_m"]) for r in c300])

        # Theoretical R^-1/2 envelope linking the two epochs across 6 decades of n_e
        x_bridge = np.array([dx_ld_916[1], dx_ld_300[0]])
        y_bridge = np.array([r_lo_916[1], r_lo_300[0]])
        ax_c.loglog(x_bridge, y_bridge, ls=":", color=PAL["teal"], lw=0.85, zorder=1)
        ax_c.text(210.0, 115.0, r"$\propto R^{-1/2}$", rotation=31, fontsize=6.5,
                  color=PAL["teal"], bbox=_halo(pad=0.05))

        ax_c.loglog(dx_ld_916, r_tot_916, "s-", color=PAL["navy"], ms=4.8,
                    markeredgecolor="#FFFFFF", markeredgewidth=0.45, label="Total (916 MHz)", zorder=4)
        ax_c.loglog(dx_ld_300, r_tot_300, "s-", color=PAL["vermilion"], ms=4.8,
                    markeredgecolor="#FFFFFF", markeredgewidth=0.45, label="Total (300 kHz)", zorder=4)
        ax_c.loglog(dx_ld_916, r_lo_916, "o-", color=PAL["teal"], ms=5.0,
                    markeredgecolor="#FFFFFF", markeredgewidth=0.45, label="Coherent (916 MHz)", zorder=5)
        ax_c.loglog(dx_ld_300, r_lo_300, "o-", color=PAL["purple"], ms=5.0,
                    markeredgecolor="#FFFFFF", markeredgewidth=0.45, label="Coherent (300 kHz)", zorder=5)

        ax_c.text(850.0, r_lo_916.mean() * 0.62, r"$-4.4\%$", ha="center", va="top",
                  fontsize=6.4, color=PAL["teal"], bbox=_halo(pad=0.04))
        ax_c.text(58.0, r_lo_300.mean() * 1.45, r"$-6.1\%$", ha="center", va="bottom",
                  fontsize=6.4, color=PAL["purple"], bbox=_halo(pad=0.04))

        ax_c.invert_xaxis()
        ax_c.set_xlim(1800.0, 28.0)
        ax_c.set_ylim(14.0, 1.2e4)
        ax_c.set_xlabel(r"$\Delta x / \lambda_D$ (finer $\rightarrow$)")
        ax_c.set_ylabel(r"$r\cdot\mathrm{RMS}(cB_\theta)$ [$\mathrm{V}$]")
        ax_c.legend(loc="lower left", fontsize=5.6)
        _panel_tag(ax_c, "c", r"$29\times$ Debye check")

        return fig

    return cols, params, draw


def fig_mhd_sph_multiphysics():
    """Stage 2 Idefix MHD cavity/dipole & Stage 1 miluphcuda CUDA SPH phase trajectory."""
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
        fig, ax = plt.subplots(1, 2, figsize=(STYLE["double_column"], 2.7))

        # (a) Stage 2 Idefix MHD: sleek horizontal lollipop vs Raizer 1D R_B + dipole badge
        _pgf_grid(ax[0], axis="x")
        labels_m = [r"Ideal 2D ($B_\parallel$)",
                    r"Resistive 2D ($\eta=5$)",
                    r"Ideal 3D ($B_\perp$)"]
        y = np.arange(len(mhd_rows))[::-1]
        rc = [float(r["R_cav_max_R0"]) for r in mhd_rows]
        r_raizer = float(mhd_rows[0]["R_raizer_R0"])
        m_mA = [float(r["m_peak_Am2"]) * 1e3 for r in mhd_rows]
        b_late = [float(r["B_min_late"]) for r in mhd_rows]
        cols_m = [PAL["navy"], PAL["vermilion"], PAL["teal"]]

        ax[0].axvline(r_raizer, color=PAL["ink"], ls="--", lw=0.9, zorder=2)
        ax[0].text(r_raizer - 0.14, 2.74, rf"Raizer 1D $R_B = {r_raizer:.2f}\,R_0$",
                   ha="right", va="top", fontsize=6.6, color=PAL["ink"],
                   bbox=_halo(pad=0.06))

        for yi, r_val, m_val, bl, col in zip(y, rc, m_mA, b_late, cols_m):
            ax[0].plot([0.0, r_val], [yi, yi], color=col, lw=1.6, zorder=2)
            # Dashed gap line to Raizer 1D showing parallel-streaming pressure drain
            ax[0].plot([r_val, r_raizer], [yi, yi], color=_tint(col, 0.55), lw=0.75, ls=":", zorder=1)
            ax[0].scatter([r_val], [yi], s=44, color=col, edgecolors="#FFFFFF",
                          linewidths=0.55, zorder=4)
            ax[0].text(r_val + 0.18, yi + 0.12,
                       rf"$R_c={r_val:.2f}\,R_0$  ($m={m_val:.1f}\,\mathrm{{mA\cdot m^2}}$)",
                       ha="left", va="bottom", fontsize=6.3, color=col, bbox=_halo(pad=0.04))
            ax[0].text(r_val + 0.18, yi - 0.14,
                       rf"late $B_{{\min}}/B_0 = {bl:.3f}$",
                       ha="left", va="top", fontsize=6.1, style="italic",
                       color=PAL["slate"], bbox=_halo(pad=0.04))

        ax[0].set_yticks(y)
        ax[0].set_yticklabels(labels_m)
        ax[0].set_xlim(0.0, 9.2)
        ax[0].set_ylim(-0.62, 2.92)
        ax[0].set_xlabel(r"Perpendicular diamagnetic cavity $R_{c,\max} / R_0$")
        _panel_tag(ax[0], "a", "Stage 2 Idefix MHD cavity")

        # (b) Stage 1 miluphcuda CUDA SPH: 2D phase-space trajectory (v_exp vs Q_3D, T_eV bubbles)
        _pgf_grid(ax[1])
        v_ex = np.array([float(r["v_exp_kms"]) for r in sph_rows])
        q_mc = np.array([float(r["Q_3d_equiv_mC"]) for r in sph_rows])
        t_ev = np.array([float(r["T_eV_mean"]) for r in sph_rows])
        cols_s = [PAL["blue"], PAL["teal"], PAL["vermilion"]]

        # Curved TikZ state-transition vectors: normal -> oblique (+55%) -> 50 km/s (2.53x)
        ax[1].annotate(
            "", xy=(v_ex[1], q_mc[1]), xytext=(v_ex[0], q_mc[0]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2",
                            color=PAL["teal"], lw=1.05, shrinkA=7, shrinkB=8,
                            connectionstyle="arc3,rad=-0.22"),
            zorder=3,
        )
        ax[1].annotate(
            "", xy=(v_ex[2], q_mc[2]), xytext=(v_ex[1], q_mc[1]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2",
                            color=PAL["vermilion"], lw=1.05, shrinkA=8, shrinkB=9,
                            connectionstyle="arc3,rad=-0.16"),
            zorder=3,
        )

        # Temperature-scaled bubbles with clean white inner ring
        sizes = 30.0 + 18.0 * t_ev
        for xi, yi, sz, col in zip(v_ex, q_mc, sizes, cols_s):
            ax[1].scatter([xi], [yi], s=sz, color=col, edgecolors="#FFFFFF",
                          linewidths=0.8, zorder=5)

        # Crisp direct annotations (zero overlap)
        ax[1].text(v_ex[0] + 0.15, q_mc[0] - 0.24,
                   rf"$30\,\mathrm{{km\,s^{{-1}}}},\,0^\circ$" "\n"
                   rf"$Q={q_mc[0]:.2f}\,\mathrm{{mC}},\;T={t_ev[0]:.1f}\,\mathrm{{eV}}$",
                   ha="left", va="top", fontsize=6.3, color=PAL["blue"], bbox=_halo(pad=0.05))
        ax[1].text(v_ex[1] + 0.25, q_mc[1] - 0.08,
                   rf"$30\,\mathrm{{km\,s^{{-1}}}},\,30^\circ$" "\n"
                   rf"$Q={q_mc[1]:.2f}\,\mathrm{{mC}},\;T={t_ev[1]:.1f}\,\mathrm{{eV}}$",
                   ha="left", va="top", fontsize=6.3, color=PAL["teal"], bbox=_halo(pad=0.05))
        ax[1].text(v_ex[2] - 0.25, q_mc[2] + 0.08,
                   rf"$50\,\mathrm{{km\,s^{{-1}}}},\,30^\circ$" "\n"
                   rf"$Q={q_mc[2]:.2f}\,\mathrm{{mC}},\;T={t_ev[2]:.1f}\,\mathrm{{eV}}$",
                   ha="right", va="bottom", fontsize=6.3, color=PAL["vermilion"], bbox=_halo(pad=0.05))

        ax[1].text(3.75, 1.38, r"$+55\%$ oblique" "\n" r"shear jetting",
                   ha="center", va="bottom", fontsize=6.5, color=PAL["teal"],
                   bbox=_halo(pad=0.05))
        ax[1].text(5.75, 2.02, r"$2.53\times$" "\n" r"($30\to 50\,\mathrm{km\,s^{-1}}$)",
                   ha="center", va="bottom", fontsize=6.4, color=PAL["vermilion"],
                   bbox=_halo(pad=0.05))

        ax[1].set_xlim(2.8, 8.2)
        ax[1].set_ylim(-0.08, 3.38)
        ax[1].set_xlabel(r"Plume expansion speed $v_{\mathrm{exp}}$ [$\mathrm{km\,s^{-1}}$]")
        ax[1].set_ylabel(r"3D-equivalent charge $Q$ [$\mathrm{mC}$]")
        _panel_tag(ax[1], "b", "Stage 1 CUDA SPH trajectory")

        fig.tight_layout(w_pad=1.2)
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
