#!/usr/bin/env python3
"""Regenerate every IEEE-compliant, TikZ/PGFPlots-grade paper figure and table.

    python paper/make_figures.py                 # everything -> paper/output/
    python paper/make_figures.py --list          # what it can make
    python paper/make_figures.py --only validation pulse_spectrum
    python paper/make_figures.py --no-plots      # data only (no matplotlib needed)
    python paper/make_figures.py --formats svg pdf eps png

Each figure writes to ``paper/output/``:

* ``data/<name>.csv`` -- exact numbers behind the figure;
* ``figures/<name>.{svg,pdf,eps,png}`` -- publication-grade vector SVG/PDF/EPS
  (opaque RGB tinting for zero PostScript transparency artifacts) plus 600-DPI
  line-art PNG;
* an entry in ``manifest.json`` -- git commit, versions, parameters, runtime,
  and the SHA-256 checksum of every written file.

Compliance & visual craft:
* **IEEE Author Center Graphics Guidelines:** exact single-column (3.5 in) and
  double-column (7.16 in) widths; STIX/Times serif typography at 8–9 pt
  (minimum >= 7.5 pt everywhere); stroke weights >= 0.5 pt; no redundant top
  figure titles (captions live in LaTeX); grayscale-safe redundant encodings
  (distinct line styles + marker shapes + luminance); 600-DPI line-art PNG
  plus embedded-font vector EPS/PDF/SVG.
* **TikZ / PGFPlots visual principles:** four-sided closed frames with inward
  major/minor ticks on all sides, subtle dotted grids, log-log slope triangles,
  engineering ``|<->|`` dimension arrows, disjoint TikZ callout nodes, dual-
  tangent ``\\spy`` lens zoom, and zero text-on-shape or legend-on-data overlap.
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

#: Output figure formats (vector SVG/PDF/EPS + IEEE 600-DPI line-art PNG).
DEFAULT_FORMATS = ("svg", "pdf", "eps", "png")
PNG_DPI = 600

#: Grayscale-safe, high-contrast academic palette (distinct luminance + hue).
PAL = {
    "navy": "#142B4F",       # very dark luminance (prints near-black)
    "blue": "#2B6CB0",       # mid-dark cerulean
    "teal": "#0F766E",       # medium viridian
    "vermilion": "#B91C1C",  # crisp IEEE brick red
    "orange": "#C2590A",     # deep ochre-orange
    "amber": "#9A6700",      # dark gold
    "purple": "#5B21B6",     # deep violet
    "slate": "#4B5563",      # cool graphite
    "ink": "#111827",        # near-black text & frames
    "grid": "#CBD5E1",       # subtle dotted grid (>= 0.5 pt stroke)
}

#: IEEE Transactions + PGFPlots styling (single: 3.5 in, double: 7.16 in).
STYLE = {
    "single_column": 3.5,
    "double_column": 7.16,
    "rc": {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "cmr10", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.formatter.use_mathtext": True,
        "font.size": 8.5,
        "axes.titlesize": 8.5,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#111827",
        "axes.linewidth": 0.75,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.axisbelow": True,
        "legend.fontsize": 7.5,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#6B7280",
        "legend.fancybox": False,
        "legend.borderpad": 0.35,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.45,
        "legend.labelspacing": 0.28,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.top": True,
        "ytick.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.major.pad": 3.5,
        "ytick.major.pad": 3.5,
        "xtick.color": "#111827",
        "ytick.color": "#111827",
        "lines.linewidth": 1.3,
        "lines.markersize": 4.8,
        "patch.linewidth": 0.75,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    },
}


# ---------------------------------------------------------------------------
# TikZ / PGFPlots visual helpers (all strokes >= 0.5 pt, fonts >= 7.5 pt)
# ---------------------------------------------------------------------------

def _tint(hex_color: str, white_frac: float = 0.86) -> str:
    """Opaque white-blended RGB tint so EPS matches PDF/SVG/PNG identically."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(round(r * (1.0 - white_frac) + 255 * white_frac))
    g = int(round(g * (1.0 - white_frac) + 255 * white_frac))
    b = int(round(b * (1.0 - white_frac) + 255 * white_frac))
    return f"#{r:02x}{g:02x}{b:02x}"


def _pgf_grid(ax, which: str = "major", axis: str = "both") -> None:
    """IEEE-compliant dotted gridlines (0.5 pt minimum stroke)."""
    ax.grid(True, which=which, axis=axis, color=PAL["grid"], lw=0.5, ls=":")


def _panel_tag(ax, tag: str, subtitle: str = "") -> None:
    """Clean IEEE subpanel identifier ``(a)`` above the axes frame."""
    text = f"({tag}) {subtitle}" if subtitle else f"({tag})"
    ax.set_title(text, loc="left", fontsize=8.5, pad=4.5, color=PAL["ink"])


def _halo(fc: str = "#FFFFFF", pad: float = 0.10) -> dict:
    """Opaque background halo so dotted gridlines never slice through text."""
    return dict(boxstyle=f"square,pad={pad}", facecolor=fc, edgecolor="none")


def _slope_triangle(ax, x0: float, y0: float, factor_x: float, slope: float,
                    label: str, color: str, bg: str = "#FFFFFF",
                    above: bool = False) -> None:
    """PGFPlots log-log slope triangle with >= 0.75 pt legs and >= 7.5 pt text."""
    x1 = x0 * factor_x
    y1 = y0 * (factor_x ** slope)
    if above:
        ax.plot([x0, x0, x1], [y0, y1, y1], color=color, lw=0.85, zorder=6)
        ax.text(np.sqrt(x0 * x1), y1 * 1.15, "1", ha="center", va="bottom",
                fontsize=7.5, color=color, zorder=7)
        ax.text(x0 * 0.91, np.sqrt(y0 * y1), label, ha="right", va="center",
                fontsize=7.5, color=color, bbox=_halo(fc="#FFFFFF", pad=0.05), zorder=7)
    else:
        ax.plot([x0, x1, x1], [y0, y0, y1], color=color, lw=0.85, zorder=6)
        ax.text(np.sqrt(x0 * x1), y0 * 0.80, "1", ha="center", va="top",
                fontsize=7.5, color=color, bbox=_halo(fc=bg, pad=0.05), zorder=7)
        ax.text(x1 * 1.09, np.sqrt(y0 * y1), label, ha="left", va="center",
                fontsize=7.5, color=color, bbox=_halo(fc=bg, pad=0.05), zorder=7)


def _dim_arrow_v(ax, x: float, y0: float, y1: float, label: str, color: str,
                 x_text_offset: float = 0.09, log_y: bool = False) -> None:
    """TikZ-style vertical dimension arrow with perpendicular end-ticks ``|<->|``."""
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="<->,head_length=0.30,head_width=0.18",
                                color=color, lw=0.85), zorder=6)
    tick_w = 0.07
    ax.plot([x - tick_w, x + tick_w], [y0, y0], color=color, lw=0.75, zorder=6)
    ax.plot([x - tick_w, x + tick_w], [y1, y1], color=color, lw=0.75, zorder=6)
    ym = np.sqrt(y0 * y1) if log_y else 0.5 * (y0 + y1)
    ax.text(x + x_text_offset, ym, label, va="center", ha="left",
            fontsize=7.5, color=color, bbox=_halo(pad=0.06), zorder=7)


def _shorten_check_label(text: str, max_len: int = 50) -> str:
    """Human-readable label shortening without broken mid-parenthesis clips."""
    repl = (
        (" (1 = yes)", ""),
        (", 1 = yes)", ")"),
        (" (model/measured)", ""),
        (" -- geometric mean of the two closures", " (geom. mean)"),
        ("Vinet binding energy vs sublimation energy", "Vinet $E_b$ vs. $E_{\\mathrm{sub}}$"),
        ("incipient-vaporisation shock pressure", "incipient-vap. $P_{\\mathrm{sh}}$"),
        ("complete-vaporisation shock pressure", "complete-vap. $P_{\\mathrm{sh}}$"),
        ("complete-melt shock pressure", "complete-melt $P_{\\mathrm{sh}}$"),
        ("charge-yield velocity exponent (asymptotic branch, >40 km/s)",
         "charge-yield $\\beta$ ($>40\\,\\mathrm{km/s}$)"),
        ("charge-yield exponent near the vaporisation threshold",
         "charge-yield $\\beta$ (near threshold)"),
        ("complete-vaporisation / RF-emission velocity threshold (W->Al)",
         "RF-emission threshold $v$ (W$\\to$Al)"),
        ("jetting critical angle, Cu->Al: mean |error| over 1-6.3 km/s",
         "jetting critical angle, Cu$\\to$Al ($1$–$6.3\\,\\mathrm{km/s}$)"),
        ("Close chamber (1e-6 Torr): stopping distance exceeds 1 cm",
         "Close chamber ($10^{-6}\\,\\mathrm{Torr}$): stopping $>1\\,\\mathrm{cm}$"),
        ("Bianchi chamber (1 Torr): plume arrested within 1 cm",
         "Bianchi chamber ($1\\,\\mathrm{Torr}$): arrested $<1\\,\\mathrm{cm}$"),
        ("ordering: 1e-6 Torr stopping distance >> 1 Torr (ratio)",
         "stopping dist. $10^{-6}$ vs. $1\\,\\mathrm{Torr}$"),
        ("ejecta cloud optically thick in the visible (tau > 1)",
         "ejecta optically thick ($\\tau_{\\mathrm{vis}}>1$)"),
        ("ejecta cloud transparent at 916 MHz (tau < 1e-3)",
         "ejecta RF-transparent ($\\tau_{916}<10^{-3}$)"),
        ("visible/RF opacity contrast spans > 6 decades (log10 ratio)",
         "vis./RF opacity contrast ($>6$ dec)"),
        ("->", "$\\to$"),
    )
    out = text
    for old, new in repl:
        out = out.replace(old, new)
    if len(out) > max_len and "$" not in out:
        out = out[: max_len - 1].rstrip() + "…"
    return out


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
        kw = {"dpi": PNG_DPI} if ext == "png" else {}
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
        # Generous row pitch so every y-label renders cleanly at IEEE 7.5 pt
        h = max(6.4, 0.215 * n + 0.95)
        fig, ax = plt.subplots(figsize=(STYLE["double_column"], h))
        y = np.arange(n)[::-1]

        for idx_row in range(0, n, 2):
            ax.axhspan(y[idx_row] - 0.5, y[idx_row] + 0.5, color="#F8FAFC", zorder=0)
        _pgf_grid(ax, axis="x")

        log_tol = np.log10(np.clip(tol, 1.001, None))
        ax.barh(y, 2.0 * log_tol, left=-log_tol, height=0.52,
                color=_tint(PAL["blue"], 0.85), edgecolor=_tint(PAL["blue"], 0.40),
                lw=0.55, zorder=1, label="Published tolerance")

        ax.axvline(0.0, color=PAL["ink"], lw=0.8, ls="--", zorder=2)

        log_r = np.log10(np.clip(ratio, 1e-6, None))
        for yi, xr, st in zip(y, log_r, statuses):
            c_stem = PAL["teal"] if st == "pass" else PAL["vermilion"]
            if abs(xr) > 0.02:
                ax.plot([0.0, xr], [yi, yi], color=c_stem, lw=0.95, zorder=3)

        styles = {
            "pass": (PAL["teal"], "o", f"Within tolerance ({params['n_pass']}/{params['n_total']})"),
            "open": (PAL["vermilion"], "D", f"Documented open ({params['n_open']})"),
            "fail": (PAL["vermilion"], "X", "Regression"),
        }
        for st_key, (col, mk, lbl) in styles.items():
            mask = np.array([s == st_key for s in statuses])
            if np.any(mask):
                ax.scatter(log_r[mask], y[mask], s=22, marker=mk, color=col,
                           edgecolors="#FFFFFF", linewidths=0.5, zorder=4, label=lbl)

        # Clean horizontal section dividers; place labels strictly in clear right margin
        # (well above/below the wide 2.0-decade density tolerance bar at row index 18)
        for sep_y, tag_y, g_lbl in (
            (None, n - 1.0, "Stage 1: EOS & phase"),
            (n - 16.5, n - 17.0, "Stage 2–3: plume & EMP"),
            (n - 25.5, n - 26.0, "Jetting & ambient drag"),
        ):
            if sep_y is not None and 0 < sep_y < n - 1:
                ax.axhline(sep_y, color=PAL["slate"], lw=0.65, ls="-", zorder=2)
            ax.text(2.10, tag_y, g_lbl, ha="right", va="center",
                    fontsize=7.5, style="italic", color=PAL["slate"],
                    bbox=_halo(pad=0.06), zorder=5)

        ax.set_yticks(y)
        ax.set_yticklabels([_shorten_check_label(c) for c in cols["check"]], fontsize=7.5)
        ax.tick_params(axis="y", which="both", left=True, right=False)
        ax.set_xlim(-2.18, 2.20)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_xlabel(r"Discrepancy $\log_{10}(\mathrm{model} / \mathrm{reference})$")
        # IEEE rule: no embedded top title; place legend cleanly above the frame
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
                  ncol=3, frameon=True, fontsize=7.5)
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
        fig, ax = plt.subplots(1, 3, figsize=(STYLE["double_column"], 2.72))
        vk = v / 1e3
        q1 = np.maximum(res["Q_stage1"], 1e-20)
        qf = np.maximum(res["Q_frozen"], 1e-20)
        qe = np.maximum(res["Q_empirical"], 1e-20)

        for a in ax:
            a.axvspan(10.0, 28.0, color=_tint(PAL["slate"], 0.92), zorder=0)
            a.axvline(28.0, color=PAL["slate"], ls="--", lw=0.75, zorder=1)
            _pgf_grid(a)
            a.set_xlim(10, 72)
            a.set_xticks([10, 25, 40, 55, 70])

        # (a) Charge yield — regimes in dedicated upper white headroom, legend in open lower right
        ax[0].fill_between(vk, qf, q1, where=(q1 >= qf),
                           color=_tint(PAL["blue"], 0.84), zorder=1)
        ax[0].semilogy(vk, q1, color=PAL["navy"], ls="-", lw=1.35, label="Formation $Q_0$", zorder=3)
        ax[0].semilogy(vk, qf, color=PAL["teal"], ls="-.", lw=1.35, label="Frozen $Q_f$", zorder=3)
        ax[0].semilogy(vk, qe, color=PAL["vermilion"], ls="--", lw=1.2, label="Empirical", zorder=4)
        ax[0].text(19.0, 4e-5, "Partial", ha="center", va="center",
                   fontsize=7.5, style="italic", color=PAL["slate"],
                   bbox=_halo(fc=_tint(PAL["slate"], 0.92), pad=0.05))
        ax[0].text(50.0, 4e-5, "Full plasma", ha="center", va="center",
                   fontsize=7.5, style="italic", color=PAL["teal"],
                   bbox=_halo(pad=0.05))
        ax[0].set(xlabel=r"Impact speed $v$ ($\mathrm{km/s}$)",
                  ylabel=r"Free charge $Q$ ($\mathrm{C}$)", ylim=(1e-16, 2e-4))
        ax[0].legend(loc="lower right", fontsize=7.5)
        _panel_tag(ax[0], "a")

        # (b) Plume state — legend placed strictly right of 28 km/s line in clear upper-center
        ax[1].plot(vk, res["T_eV"], color=PAL["vermilion"], ls="-", lw=1.35,
                   label=r"$T_e$ ($\mathrm{eV}$)")
        ax[1].plot(vk, 10.0 * np.asarray(res["Zbar"]), color=PAL["navy"], ls="-.", lw=1.3,
                   label=r"$10\,\bar{Z}$")
        ax[1].plot(vk, res["vapour_efficiency"], color=PAL["teal"], ls="--", lw=1.3,
                   label=r"$m_{\mathrm{vap}}/m_p$")
        ax[1].set(xlabel=r"Impact speed $v$ ($\mathrm{km/s}$)",
                  ylabel="Plume state", ylim=(-0.3, 7.6))
        ax[1].legend(loc="upper left", bbox_to_anchor=(0.31, 0.98), fontsize=7.5)
        _panel_tag(ax[1], "b")

        # (c) 916 MHz field — legend in upper right (right of 28 km/s line & above PIConGPU dots!)
        e916 = np.maximum(res["E_916MHz"], 1e-12)
        ax[2].semilogy(vk, e916, color=PAL["purple"], ls="-", lw=1.35,
                       label=r"Reduced ($\xi=1$)")
        ax[2].axhline(CLOSE2013_E916, color=PAL["ink"], ls="--", lw=0.95,
                      label="Close (2013)")
        p_csv = CAMPAIGN_DIR / "picongpu_followup_sweep.csv"
        if p_csv.is_file():
            prows = [r for r in _read_csv_rows(p_csv) if r["group"] == "velocity"]
            vp = [float(r["v_kms"]) for r in prows]
            ep = [float(r["E_scaled_030m_V_m"]) for r in prows]
            ax[2].semilogy(vp, ep, "o", ms=4.4, color=PAL["navy"],
                           markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                           label="PIConGPU", zorder=5)
        ax[2].set(xlabel=r"Impact speed $v$ ($\mathrm{km/s}$)",
                  ylabel=r"$E_{916\,\mathrm{MHz}}$ at $0.30\,\mathrm{m}$ ($\mathrm{V/m}$)",
                  ylim=(1e-6, 8e2))
        ax[2].legend(loc="upper right", fontsize=7.5)
        _panel_tag(ax[2], "c")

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
        fig, ax = plt.subplots(figsize=(STYLE["single_column"], 3.05))
        x = np.arange(3)
        free = [i for i, g in enumerate(gp) if not g]
        grnd = [i for i, g in enumerate(gp) if g]
        y_free = [e916[i] for i in free]
        y_grnd = [e916[i] for i in grnd]
        y_315 = [e315[i] for i in free]

        _pgf_grid(ax, axis="y")

        # Shaded 3D3V PIConGPU resolved band — completely unobstructed across full width!
        ax.axhspan(0.504, 0.813, color=_tint(PAL["teal"], 0.82), zorder=0)
        ax.axhline(0.504, color=PAL["teal"], lw=0.65, ls=":", zorder=1)
        ax.axhline(0.813, color=PAL["teal"], lw=0.65, ls=":", zorder=1)
        ax.text(1.0, 1.35, r"3D3V PIConGPU ($256^3$–$320^3$)",
                fontsize=7.5, color=PAL["teal"], va="bottom", ha="center",
                bbox=_halo(pad=0.06), zorder=5)

        for xi, y0, y1, y3 in zip(x, y_free, y_grnd, y_315):
            ax.plot([xi - 0.14, xi - 0.14], [1.5e-5, y0], color=_tint(PAL["navy"], 0.50), lw=0.95, zorder=1)
            ax.plot([xi, xi], [1.5e-5, y3], color=_tint(PAL["amber"], 0.45), lw=0.85, ls=":", zorder=1)
            ax.plot([xi + 0.14, xi + 0.14], [1.5e-5, y1], color=_tint(PAL["vermilion"], 0.50), lw=0.95, zorder=1)

        ax.semilogy(x - 0.14, y_free, "o", ms=5.4, color=PAL["navy"],
                    markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                    label="916 MHz, free space", zorder=4)
        ax.semilogy(x + 0.14, y_grnd, "s", ms=5.0, color=PAL["vermilion"],
                    markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                    label="916 MHz, ground plane", zorder=4)
        ax.semilogy(x, y_315, "^", ms=5.2, color="#FFFFFF",
                    markeredgecolor=PAL["amber"], markeredgewidth=1.1,
                    label="315 MHz, free space", zorder=5)

        ax.axhline(CLOSE2013_E916, color=PAL["ink"], ls="--", lw=0.95,
                   label="Close et al. (2013)", zorder=3)

        br = params["bracket_916MHz_free_space"]
        _dim_arrow_v(ax, 2.34, y_free[0], y_free[2], f"${br:.0f}\\times$",
                     PAL["vermilion"], x_text_offset=0.10, log_y=True)

        ax.set_xticks(x)
        ax.set_xticklabels([r"Debye" "\n" r"$(\xi=1)$",
                            r"Calibrated" "\n" r"$(\xi=30)$",
                            r"Fletcher" "\n" r"$(\xi=191)$"])
        ax.set_xlim(-0.48, 2.95)
        ax.set_ylim(1.5e-5, 5.5e0)
        ax.set_ylabel(r"Peak field at $0.30\,\mathrm{m}$ ($\mathrm{V/m}$)")
        # Place legend cleanly ABOVE the axes frame -> zero overlap with ANY data or band!
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                  ncol=2, frameon=True, fontsize=7.5, columnspacing=0.9)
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

        fig, ax = plt.subplots(1, 2, figsize=(STYLE["double_column"], 2.75))
        t_us = e.t * 1e6

        # (a) Time-domain waveform in lower region, TikZ \spy zoom box cleanly in upper white space!
        _pgf_grid(ax[0])
        ax[0].axhline(0.0, color=PAL["slate"], lw=0.6)
        ax[0].plot(t_us, e.E_t, color=PAL["navy"], lw=1.0, zorder=3)
        ax[0].set(xlabel=r"Time $t$ ($\mu\mathrm{s}$)",
                  ylabel=r"Electric field $E(t)$ ($\mathrm{V/m}$)",
                  xlim=(-0.03, float(t_us[-1]) * 1.02),
                  ylim=(-0.98, 1.65))
        ax[0].set_yticks([-0.8, -0.4, 0.0, 0.4, 0.8, 1.2])
        _panel_tag(ax[0], "a")

        t_lo, t_hi = 0.0, 0.035
        y_lo, y_hi = -0.90, 0.55
        spy_rect = Rectangle((t_lo, y_lo), t_hi - t_lo, y_hi - y_lo,
                             facecolor=_tint(PAL["vermilion"], 0.88),
                             edgecolor=PAL["vermilion"], lw=0.8, ls="-", zorder=2)
        ax[0].add_patch(spy_rect)

        # Inset placed strictly above y = 0.58 -> ZERO overlap with main E(t) line or ticks!
        axins = ax[0].inset_axes([0.28, 0.56, 0.68, 0.40])
        m = (t_us >= t_lo) & (t_us <= t_hi)
        axins.set_facecolor("#FFFFFF")
        _pgf_grid(axins)
        axins.axhline(0.0, color=PAL["slate"], lw=0.55)
        axins.plot(t_us[m] * 1e3, e.E_t[m], color=PAL["vermilion"], lw=1.0, zorder=3)
        axins.set_xlim(0.0, t_hi * 1e3)
        axins.set_ylim(y_lo, y_hi)
        axins.set_yticks([-0.5, 0.0, 0.5])
        axins.set_xlabel(r"$t$ ($\mathrm{ns}$)", fontsize=7.5, labelpad=1.5)
        axins.tick_params(labelsize=7.5, top=True, right=True, direction="in")
        axins.text(0.96, 0.88, "0–35 ns zoom",
                   transform=axins.transAxes, ha="right", va="top",
                   fontsize=7.5, color=PAL["vermilion"], bbox=_halo(pad=0.05))
        for sp in axins.spines.values():
            sp.set_color(PAL["vermilion"])
            sp.set_linewidth(0.8)

        # Clean tangent connector from spy box top-right to inset bottom-left
        con1 = ConnectionPatch(xyA=(t_hi, y_hi), coordsA=ax[0].transData,
                               xyB=(0.0, y_hi), coordsB=axins.transData,
                               color=PAL["vermilion"], lw=0.75, ls="--")
        con2 = ConnectionPatch(xyA=(t_hi, 0.0), coordsA=ax[0].transData,
                               xyB=(0.0, y_lo), coordsB=axins.transData,
                               color=PAL["vermilion"], lw=0.75, ls="--")
        fig.add_artist(con1)
        fig.add_artist(con2)

        # (b) Energy spectral density — generous margins, >= 7.5 pt labels, zero overlap
        f_mhz = e.f[1:] / 1e6
        psd = np.maximum(e.psd[1:], 1e-35)
        f_max_plot = max(float(f_mhz[-1]), 8500.0)
        _pgf_grid(ax[1])
        ax[1].axvspan(F_RESOLVED / 1e6, f_max_plot,
                      color=_tint(PAL["slate"], 0.89), zorder=0)
        ax[1].axvline(F_RESOLVED / 1e6, color=PAL["slate"], ls="-", lw=0.65, zorder=1)
        ax[1].loglog(f_mhz, psd, color=PAL["navy"], lw=1.1, zorder=3)

        # Place Grid-limited label strictly between 916 MHz line and right spine!
        ax[1].text(2750.0, 2.2e-29,
                   "Grid-limited\n($>200\\,\\mathrm{MHz}$)",
                   ha="center", va="bottom", fontsize=7.5,
                   style="italic", color=PAL["slate"],
                   bbox=_halo(fc=_tint(PAL["slate"], 0.89), pad=0.05))

        for b_hz, col_b, lbl_b in ((315e6, PAL["teal"], "315 MHz"),
                                   (916e6, PAL["purple"], "916 MHz")):
            ax[1].axvline(b_hz / 1e6, color=col_b, ls=":", lw=1.05, zorder=2)
            ax[1].text(b_hz / 1e6 * 1.18, 2.5e-26, lbl_b, rotation=90,
                       va="bottom", ha="left", fontsize=7.5, color=col_b,
                       bbox=_halo(fc=_tint(PAL["slate"], 0.89), pad=0.04))

        ax[1].axvline(f_peak_low / 1e6, color=PAL["vermilion"], ls="--", lw=0.95, zorder=4)
        pk_psd = psd[np.argmin(np.abs(f_mhz - f_peak_low / 1e6))]
        ax[1].scatter([f_peak_low / 1e6], [pk_psd], s=22, color=PAL["vermilion"],
                      edgecolors="#FFFFFF", linewidths=0.5, zorder=5)
        ax[1].annotate(
            f"Peak\n{f_peak_low/1e6:.1f} MHz",
            xy=(f_peak_low / 1e6, pk_psd),
            xytext=(2.5, 4e-21),
            fontsize=7.5, color=PAL["vermilion"], bbox=_halo(pad=0.06),
            arrowprops=dict(arrowstyle="->,head_length=0.3,head_width=0.18",
                            color=PAL["vermilion"], lw=0.85,
                            connectionstyle="arc3,rad=-0.12"),
        )
        ax[1].set(xlabel=r"Frequency $f$ ($\mathrm{MHz}$)",
                  ylabel=r"$|E(f)|^2$ ($\mathrm{V^2\,m^{-2}\,Hz^{-2}}$)",
                  xlim=(1.0, f_max_plot), ylim=(1e-30, 8e-19))
        _panel_tag(ax[1], "b")

        fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.18, wspace=0.34)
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
    "plume_expansion_factor": "Plume expansion",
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
        fig, ax = plt.subplots(figsize=(STYLE["single_column"], 2.45))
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
        dy = 0.17

        _pgf_grid(ax, axis="x")
        ax.axvline(0.0, color=PAL["slate"], lw=0.55, ls="-", zorder=1)
        xmax = max(sq + se + [0.5])

        # Grayscale-safe redundant encoding: solid stem+circle vs dashed stem+square
        for yi, qv, ev in zip(y, sq, se):
            ax.plot([0.0, qv], [yi + dy, yi + dy], color=PAL["navy"], ls="-", lw=1.5, zorder=2)
            ax.plot([0.0, ev], [yi - dy, yi - dy], color=PAL["vermilion"], ls="--", lw=1.5, zorder=2)
            ax.text(qv + 0.055 * xmax, yi + dy, f"{qv:.2f}", va="center", ha="left",
                    fontsize=7.5, color=PAL["navy"], bbox=_halo(pad=0.04))
            ax.text(ev + 0.055 * xmax, yi - dy, f"{ev:.2f}", va="center", ha="left",
                    fontsize=7.5, color=PAL["vermilion"], bbox=_halo(pad=0.04))

        ax.scatter(sq, y + dy, s=30, marker="o", color=PAL["navy"],
                   edgecolors="#FFFFFF", linewidths=0.5, label=r"Frozen charge $Q$", zorder=4)
        ax.scatter(se, y - dy, s=26, marker="s", color=PAL["vermilion"],
                   edgecolors="#FFFFFF", linewidths=0.5, label=r"$E(916\,\mathrm{MHz})$", zorder=4)

        ax.set_yticks(y)
        ax.set_yticklabels([_SENS_LABELS.get(n, n) for n in names_ord])
        ax.set_xlim(-0.05, xmax * 1.28)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25])
        ax.set_ylim(-0.55, len(names_ord) - 0.45)
        ax.set_xlabel("Span across parameter range (decades)")
        ax.legend(loc="lower right", fontsize=7.5)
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
        ("WarpX (2D-RZ Implicit)", 1e-7,  1e-4,  1e0,    5e3,    "S3b: Coupled M2C->PIC",          "vermilion"),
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

        # Clean 2-zone layout: left/main log-log plot + dedicated top/bottom whitespace
        # so EVERY TikZ callout card sits in 100% empty space (ZERO box/card/arrow collisions!)
        fig, ax = plt.subplots(figsize=(STYLE["double_column"], 4.45))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1.2e-14, 1.2e-2)
        ax.set_ylim(2e-10, 4e6)
        _pgf_grid(ax)

        t_line = np.logspace(-14, -1.8, 300)
        c_light = 2.99792458e8
        ax.fill_between(t_line, c_light * t_line, 1e8,
                        color=_tint(PAL["vermilion"], 0.93), zorder=0)
        ax.loglog(t_line, c_light * t_line, ls="--", color=PAL["vermilion"], lw=0.95, zorder=1)
        ax.text(1.0e-13, 3.0e-4, r"Light cone $r = ct$", rotation=25.5,
                fontsize=7.5, color=PAL["vermilion"], va="bottom", ha="left",
                bbox=_halo(fc=_tint(PAL["vermilion"], 0.93), pad=0.05), zorder=2)

        ax.fill_between(t_line, 1e4 * t_line, 7.2e4 * t_line,
                        color=_tint(PAL["slate"], 0.92), zorder=0)
        ax.loglog(t_line, 5e4 * t_line, ls=":", color=PAL["slate"], lw=0.85, zorder=1)
        # Place cleanly ABOVE the ballistic edge & LAMMPS box in open white corridor!
        ax.text(1.4e-12, 4.5e-7, r"Ballistic ($10$–$72\,\mathrm{km/s}$)",
                rotation=25.5, fontsize=7.5, style="italic", color=PAL["slate"],
                va="bottom", ha="left", bbox=_halo(pad=0.04), zorder=2)

        ax.axhline(0.327, color=PAL["orange"], ls=":", lw=0.75, zorder=1)
        ax.text(2.0e-14, 0.50, r"$\lambda_{916\,\mathrm{MHz}} = 0.33\,\mathrm{m}$",
                fontsize=7.5, color=PAL["orange"], va="bottom", ha="left",
                bbox=_halo(fc=_tint(PAL["vermilion"], 0.93), pad=0.05), zorder=2)

        # Draw solver domain footprints with distinct border styles for grayscale clarity
        ls_map = {"navy": "-", "teal": "--", "blue": "-.", "amber": ":",
                  "purple": "-", "orange": "--", "vermilion": "-"}
        for name, t0, t1, l0, l1, _role, ck in stages:
            col = PAL[ck]
            rect = FancyBboxPatch(
                (t0, l0), t1 - t0, l1 - l0,
                boxstyle="square,pad=0.0",
                facecolor=_tint(col, 0.87), edgecolor=col,
                linewidth=0.95, linestyle=ls_map[ck], zorder=2,
            )
            ax.add_patch(rect)

        # Mathematically disjoint TikZ callout cards in open upper/lower whitespace:
        # Upper row sits at y >= 5e2 (above PIConGPU/Idefix/WarpX);
        # Lower-right ladder sits cleanly below the diagonal in empty space!
        callout_cards = [
            # Upper-left / Top-center / Top-right (ZERO overlap with boxes!)
            ((1.8e-10, 4e-2), (4.0e-12, 3.0e2),  "orange",
             "S3a: PIConGPU (3D3V)\n916 MHz kinetic EMP"),
            ((3.0e-6,  2e2),  (3.0e-8,  3.5e5),  "vermilion",
             "S3b: WarpX (2D-RZ)\nCoupled M2C$\\to$PIC"),
            ((2.0e-4,  4e0),  (1.5e-3,  1.0e4),  "purple",
             "S2b: Idefix (MHD)\nDiamagnetic cavity"),
            # Clean lower/right ladder (staggered in both x & y, ZERO overlap!)
            ((3.0e-11, 5e-9), (8.0e-9,  3.0e-9), "navy",
             "S1a: LAMMPS (MD)\nAtomistic crater"),
            ((6.0e-10, 5e-5), (4.0e-7,  1.2e-7), "teal",
             "S1b: miluphcuda (SPH)\nOblique shock + Saha"),
            ((3.0e-8,  4e-4), (1.5e-5,  4.0e-5), "blue",
             "S1c: M2C (Hydro)\nMulti-material + Saha"),
            ((1.0e-6,  2e-2), (7.0e-4,  4.0e-3), "amber",
             "S2a: hvi_emp (ODE)\nSelf-similar freeze-out"),
        ]
        for (ax_x, ax_y), (cx, cy), ck, label in callout_cards:
            col = PAL[ck]
            ax.scatter([ax_x], [ax_y], s=18, color=col, edgecolors="#FFFFFF",
                       linewidths=0.5, zorder=7)
            ax.annotate(
                label,
                xy=(ax_x, ax_y), xytext=(cx, cy),
                ha="center", va="center", fontsize=7.5, color=PAL["ink"],
                bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.16",
                          facecolor="#FFFFFF", edgecolor=col, linewidth=0.9),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.8,
                                shrinkA=2, shrinkB=2),
                zorder=8,
            )

        # Clean short handoff arrows between adjacent footprints (never near cards or dotted line)
        handoffs = [
            ((1.0e-10, 3.5e-8), (1.0e-10, 8.5e-6), -0.15),   # MD -> SPH
            ((1.1e-7,  2.2e-2), (1.1e-7,  9.0e-1),  0.15),   # M2C -> WarpX
            ((1.1e-5,  2.2e-2), (1.4e-4,  9.0e-2), -0.18),   # ODE -> MHD (outside WarpX box!)
            ((9.2e-9,  1.1e-1), (3.2e-9,  1.1e-1),  0.22),   # ODE -> PIConGPU (below 0.33 m line)
        ]
        for p0, p1, rad in handoffs:
            ax.annotate(
                "", xy=p1, xytext=p0,
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.38,head_width=0.20",
                    color=PAL["ink"], lw=0.85,
                    connectionstyle=f"arc3,rad={rad}",
                ),
                zorder=6,
            )

        ax.set_xlabel(r"Physical timescale $t$ ($\mathrm{s}$)")
        ax.set_ylabel(r"Spatial domain scale $L$ ($\mathrm{m}$)")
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

        fig, ax = plt.subplots(1, 3, figsize=(STYLE["double_column"], 2.85))

        # (a) Velocity scaling — clean upper-left legend headroom + slope triangle below curve
        _pgf_grid(ax[0])
        v_red = np.array([float(r["v_kms"]) for r in v_rows if r["grid"] == "256^3"])
        r_deb = np.array([float(r["red_debye"]) for r in v_rows if r["grid"] == "256^3"])
        r_cal = np.array([float(r["red_calibrated"]) for r in v_rows if r["grid"] == "256^3"])
        r_flt = np.array([float(r["red_fletcher"]) for r in v_rows if r["grid"] == "256^3"])
        bg_gray = _tint(PAL["slate"], 0.89)
        ax[0].fill_between(v_red, r_deb, r_flt, color=bg_gray, zorder=0)
        ax[0].loglog(v_red, r_flt, color=PAL["slate"], lw=0.6, ls=":", zorder=1)
        ax[0].loglog(v_red, r_deb, color=PAL["slate"], lw=0.6, ls=":", zorder=1)
        ax[0].loglog(v_red, r_cal, color=PAL["slate"], ls="--", lw=1.0,
                     label=r"Red. ($\xi=30$)", zorder=2)

        v_grid = np.linspace(26.0, 76.0, 80)
        y_fit = np.exp(int_all) * v_grid**beta_all
        ax[0].loglog(v_grid, y_fit, color=PAL["vermilion"], ls="-", lw=1.2, zorder=3)
        _slope_triangle(ax[0], 34.0, np.exp(int_all) * 34.0**beta_all * 2.2,
                        1.42, beta_all, rf"$\beta={beta_all:.2f}$",
                        PAL["vermilion"], bg=bg_gray, above=True)

        ax[0].loglog(vl, el, "o", ms=5.0, color=PAL["navy"],
                     markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                     label=r"PIC $256^3$", zorder=4)
        if vel_til:
            ax[0].loglog([float(r["v_kms"]) for r in vel_til],
                         [float(r["E_scaled_030m_V_m"]) for r in vel_til],
                         "D", ms=5.2, color=PAL["vermilion"],
                         markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                         label="28 km/s (Til.)", zorder=5)
        r320 = [r for r in v_rows if r["grid"] == "320^3"]
        if r320:
            ax[0].loglog([50.0], [float(r320[0]["E_scaled_030m"])], "s", ms=5.0,
                         color=PAL["teal"], markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                         label=r"50 km/s ($320^3$)", zorder=5)

        ax[0].set_xlim(23.5, 80.0)
        ax[0].set_ylim(3e-5, 80.0)
        ax[0].xaxis.set_major_locator(FixedLocator([28, 32, 40, 50, 60, 72]))
        ax[0].xaxis.set_major_formatter(FixedFormatter(["28", "32", "40", "50", "60", "72"]))
        ax[0].xaxis.set_minor_locator(FixedLocator([]))
        ax[0].set_xlabel(r"Impact speed $v$ ($\mathrm{km/s}$)")
        ax[0].set_ylabel(r"$r\cdot c|\mathbf{B}| / 0.30\,\mathrm{m}$ ($\mathrm{V/m}$)")
        # Place legend cleanly BELOW the lower closure dotted curve (3e-5..1e-2 is 100% open!)
        ax[0].legend(loc="lower right", fontsize=7.5)
        _panel_tag(ax[0], "a")

        # (b) Material sweep — E_perp/cB note cleanly in open upper-left (ZERO stem overlap!)
        _pgf_grid(ax[1], axis="y")
        by_lbl = {r["label"]: r for r in f_rows}
        mat_keys = ["Al->Al 50 km/s", "Fe->Al 50 km/s", "Fe->W 50 km/s"]
        m_rows = [by_lbl[k] for k in mat_keys if k in by_lbl]
        xm = np.arange(len(m_rows))
        em = [float(r["E_scaled_030m_V_m"]) for r in m_rows]
        m_cols = [PAL["teal"], PAL["navy"], PAL["vermilion"]]
        m_mks = ["^", "o", "s"]
        for xi, yi, col, mk in zip(xm, em, m_cols, m_mks):
            ax[1].plot([xi, xi], [0.06, yi], color=col, lw=1.6, zorder=2)
            ax[1].scatter([xi], [yi], s=44, marker=mk, color=col, edgecolors="#FFFFFF",
                          linewidths=0.6, zorder=4)
            ax[1].text(xi, yi * 1.40, f"{yi:.2f}", ha="center", va="bottom",
                       fontsize=7.5, color=col, bbox=_halo(pad=0.05))
        _dim_arrow_v(ax[1], 2.38, em[0], em[2], f"${em[2]/em[0]:.1f}\\times$",
                     PAL["slate"], x_text_offset=0.10, log_y=True)
        ax[1].text(0.05, 0.94, r"$E_\perp / c|\mathbf{B}| = 1.01$",
                   transform=ax[1].transAxes, ha="left", va="top",
                   fontsize=7.5, style="italic", color=PAL["slate"],
                   bbox=_halo(pad=0.06))
        ax[1].set_yscale("log")
        ax[1].set_xticks(xm)
        ax[1].set_xticklabels([r"Al$\to$Al", r"Fe$\to$Al", r"Fe$\to$W"])
        ax[1].set_xlim(-0.48, 3.35)
        ax[1].set_ylim(0.06, 40.0)
        ax[1].set_xlabel(r"Material pair ($50\,\mathrm{km/s}$)")
        ax[1].set_ylabel(r"Field at $0.30\,\mathrm{m}$ ($\mathrm{V/m}$)")
        _panel_tag(ax[1], "b")

        # (c) Oblique paradox — legend cleanly above the plot in upper headroom (ZERO line overlap!)
        _pgf_grid(ax[2], axis="y")
        ax[2].axhline(1.0, color=PAL["ink"], ls="--", lw=0.75, zorder=1)
        x_ang = np.array([0.0, 30.0, 45.0])
        r50_30 = float(by_lbl["Fe->Al 50 km/s (30 deg)"]["E_scaled_030m_V_m"]) / float(by_lbl["Fe->Al 50 km/s"]["E_scaled_030m_V_m"])
        r60_45 = float(by_lbl["Fe->Al 60 km/s (45 deg)"]["E_scaled_030m_V_m"]) / float(by_lbl["Fe->Al 60 km/s"]["E_scaled_030m_V_m"])
        sph_r = _read_csv_rows(CAMPAIGN_DIR / "sph_fletcher_scaling.csv")
        q_n0 = float(sph_r[0]["Q_3d_equiv_mC"])
        q_o30 = float(sph_r[1]["Q_3d_equiv_mC"])

        ax[2].plot([0.0, 30.0], [1.0, q_o30 / q_n0], "o-", color=PAL["teal"], lw=1.4,
                   ms=5.2, markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                   label="2D SPH $Q$", zorder=4)
        ax[2].plot([0.0, 30.0], [1.0, r50_30], "s--", color=PAL["navy"], lw=1.3,
                   ms=4.8, markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                   label="PIC 50 km/s", zorder=4)
        ax[2].plot([0.0, 45.0], [1.0, r60_45], "^:", color=PAL["purple"], lw=1.3,
                   ms=5.2, markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                   label="PIC 60 km/s", zorder=4)

        ax[2].text(32.5, q_o30 / q_n0, "+55%", va="center", ha="left",
                   fontsize=7.5, color=PAL["teal"], bbox=_halo(pad=0.05))
        ax[2].text(28.0, r50_30 - 0.04, "−85%", va="top", ha="right",
                   fontsize=7.5, color=PAL["navy"], bbox=_halo(pad=0.05))
        ax[2].text(45.0, r60_45 + 0.16, "−92%", va="bottom", ha="center",
                   fontsize=7.5, color=PAL["purple"], bbox=_halo(pad=0.05))

        ax[2].set_xticks(x_ang)
        ax[2].set_xticklabels([r"$0^\circ$", r"$30^\circ$", r"$45^\circ$"])
        ax[2].set_xlim(-5.0, 52.0)
        ax[2].set_ylim(-0.08, 2.38)
        ax[2].set_xlabel(r"Impact angle $\theta$")
        ax[2].set_ylabel("Ratio to normal")
        # Upper-left headroom (y = 1.65..2.35) is 100% open white space!
        ax[2].legend(loc="upper left", fontsize=7.5)
        _panel_tag(ax[2], "c")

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

        fig = plt.figure(figsize=(STYLE["double_column"], 2.95))
        gs = GridSpec(2, 3, figure=fig, height_ratios=[1.55, 1.0],
                      hspace=0.10, wspace=0.38,
                      left=0.09, right=0.985, top=0.90, bottom=0.19)

        # (a) Stacked PGFPlots groupplot: radial falloff vs 1/r + impedance |Ez|/cB -> 1
        ax_a1 = fig.add_subplot(gs[0, 0])
        ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)
        r_m = np.array([float(r["probe_r_m"]) for r in emp_rows])
        ez = np.array([float(r["peak_Ez_V_m"]) for r in emp_rows])
        cb = np.array([float(r["peak_cBtheta_V_m"]) for r in emp_rows])
        imp = np.array([float(r["Ez_over_cB"]) for r in emp_rows])

        _pgf_grid(ax_a1)
        r_ref = np.linspace(11.0, 50.0, 60)
        ax_a1.plot(r_ref, cb[0] * r_m[0] / r_ref, color=PAL["slate"], ls=":", lw=0.95,
                   label=r"$\propto 1/r$")
        ax_a1.plot(r_m, cb, "o-", color=PAL["navy"], ms=4.8,
                   markeredgecolor="#FFFFFF", markeredgewidth=0.5, label=r"$c|B_\theta|$")
        ax_a1.plot(r_m, ez, "s--", color=PAL["vermilion"], ms=4.5,
                   markeredgecolor="#FFFFFF", markeredgewidth=0.5, label=r"$|E_z|$")
        ax_a1.set_xlim(8.0, 52.0)
        ax_a1.set_ylim(100.0, 1320.0)
        ax_a1.set_ylabel(r"Field ($\mathrm{V/m}$)")
        ax_a1.tick_params(labelbottom=False)
        ax_a1.legend(loc="upper right", fontsize=7.5)
        _panel_tag(ax_a1, "a")

        _pgf_grid(ax_a2)
        ax_a2.axhline(1.0, color=PAL["ink"], ls="--", lw=0.75)
        ax_a2.plot(r_m, imp, "^-", color=PAL["teal"], ms=4.8,
                   markeredgecolor="#FFFFFF", markeredgewidth=0.5)
        ax_a2.set_ylim(0.50, 1.10)
        ax_a2.set_yticks([0.6, 0.8, 1.0])
        ax_a2.set_xlabel(r"Probe radius $r$ ($\mathrm{m}$)")
        ax_a2.set_ylabel(r"$|E_z|/cB_\theta$")

        # (b) 916 MHz dx / ppc dumbbell — coherent values placed BELOW green dots (ZERO stem overlap!)
        ax_b = fig.add_subplot(gs[:, 1])
        _pgf_grid(ax_b, axis="y")
        x = np.arange(len(c916))
        rms_all = [float(r["rms_cB_24m_V_m"]) for r in c916]
        rms_lo = [float(r["rms_low_lt15MHz_V_m"]) for r in c916]
        ax_b.axhline(0.5 * rms_all[0], color=PAL["vermilion"], ls="--", lw=0.95,
                     label=r"Shot $1/\sqrt{4}$", zorder=1)
        ax_b.axhspan(min(rms_lo) * 0.80, max(rms_lo) * 1.20,
                     color=_tint(PAL["teal"], 0.85), zorder=0)
        for xi, hi_v, lo_v in zip(x, rms_all, rms_lo):
            ax_b.plot([xi, xi], [lo_v, hi_v], color=PAL["slate"], lw=1.0, ls=":", zorder=2)
            ax_b.text(xi, hi_v + 16.0, f"{hi_v:.0f}", ha="center", va="bottom",
                      fontsize=7.5, color=PAL["navy"], bbox=_halo(pad=0.04))
            # Place below the green dot so the vertical stem above NEVER touches the label!
            ax_b.text(xi, lo_v - 16.0, f"{lo_v:.1f}", ha="center", va="top",
                      fontsize=7.5, color=PAL["teal"], bbox=_halo(pad=0.04))
        ax_b.scatter(x, rms_all, s=40, marker="s", color=PAL["navy"],
                     edgecolors="#FFFFFF", linewidths=0.5, label="Total RMS", zorder=4)
        ax_b.scatter(x, rms_lo, s=42, marker="o", color=PAL["teal"],
                     edgecolors="#FFFFFF", linewidths=0.5,
                     label=r"$<15\,\mathrm{MHz}$", zorder=5)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(["Base\n($\\Delta x,8$)", "$4\\times$ ppc\n($\\Delta x,32$)",
                              "$\\Delta x/2$\n($\\Delta x/2,8$)"])
        ax_b.set_xlim(-0.52, 2.52)
        ax_b.set_ylim(-38.0, 415.0)
        ax_b.set_yticks([0, 100, 200, 300, 400])
        ax_b.set_xlabel("916 MHz refinement")
        ax_b.set_ylabel(r"$\mathrm{RMS}(cB_\theta)$ ($\mathrm{V/m}$)")
        ax_b.legend(loc="upper left", fontsize=7.5)
        _panel_tag(ax_b, "b")

        # (c) 29x Debye-resolution check — grayscale-safe hollow vs filled markers + dashed vs solid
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

        x_bridge = np.array([dx_ld_916[1], dx_ld_300[0]])
        y_bridge = np.array([r_lo_916[1], r_lo_300[0]])
        ax_c.loglog(x_bridge, y_bridge, ls=":", color=PAL["teal"], lw=0.95, zorder=1)
        # Parallel to the downward-sloping connector on the inverted x-axis, clear of red squares!
        ax_c.text(280.0, 210.0, r"$\propto R^{-1/2}$", rotation=-40, fontsize=7.5,
                  color=PAL["teal"], ha="center", va="bottom", bbox=_halo(pad=0.04))

        ax_c.loglog(dx_ld_916, r_tot_916, "s-", color=PAL["navy"], ms=5.0,
                    markeredgecolor="#FFFFFF", markeredgewidth=0.5, label="Tot. 916 MHz", zorder=4)
        ax_c.loglog(dx_ld_300, r_tot_300, "s--", color=PAL["vermilion"], ms=5.0,
                    markerfacecolor="#FFFFFF", markeredgewidth=1.1, label="Tot. 300 kHz", zorder=4)
        ax_c.loglog(dx_ld_916, r_lo_916, "o-", color=PAL["teal"], ms=5.2,
                    markeredgecolor="#FFFFFF", markeredgewidth=0.5, label="Coh. 916 MHz", zorder=5)
        ax_c.loglog(dx_ld_300, r_lo_300, "o--", color=PAL["purple"], ms=5.2,
                    markerfacecolor="#FFFFFF", markeredgewidth=1.1, label="Coh. 300 kHz", zorder=5)

        ax_c.text(850.0, r_lo_916.mean() * 1.45, "−4.4%", ha="center", va="bottom",
                  fontsize=7.5, color=PAL["teal"], bbox=_halo(pad=0.04))
        ax_c.text(58.0, r_lo_300.mean() * 1.65, "−6.1%", ha="center", va="bottom",
                  fontsize=7.5, color=PAL["purple"], bbox=_halo(pad=0.04))

        ax_c.invert_xaxis()
        ax_c.set_xlim(2200.0, 26.0)
        ax_c.set_ylim(10.0, 1.5e4)
        ax_c.set_xlabel(r"$\Delta x / \lambda_D$ (finer $\to\!$)")
        ax_c.set_ylabel(r"$r\cdot\mathrm{RMS}(cB_\theta)$ ($\mathrm{V}$)")
        ax_c.legend(loc="lower left", fontsize=7.5, handlelength=1.45, borderpad=0.28)
        _panel_tag(ax_c, "c")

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
        fig, ax = plt.subplots(1, 2, figsize=(STYLE["double_column"], 2.95))

        # (a) Stage 2 Idefix MHD — metric table cleanly RIGHT of Raizer line (ZERO line-crossing!)
        _pgf_grid(ax[0], axis="x")
        labels_m = [r"Ideal 2D ($B_\parallel$)",
                    r"Resistive ($\eta=5$)",
                    r"Ideal 3D ($B_\perp$)"]
        y = np.arange(len(mhd_rows))[::-1]
        rc = [float(r["R_cav_max_R0"]) for r in mhd_rows]
        r_raizer = float(mhd_rows[0]["R_raizer_R0"])
        m_mA = [float(r["m_peak_Am2"]) * 1e3 for r in mhd_rows]
        b_late = [float(r["B_min_late"]) for r in mhd_rows]
        cols_m = [PAL["navy"], PAL["vermilion"], PAL["teal"]]
        mks_m = ["o", "s", "^"]
        lss_m = ["-", "--", "-."]

        ax[0].axvline(r_raizer, color=PAL["ink"], ls="--", lw=0.95, zorder=2)
        ax[0].text(r_raizer - 0.26, 2.70, rf"Raizer $R_B={r_raizer:.2f}\,R_0$",
                   ha="right", va="top", fontsize=7.5, color=PAL["ink"],
                   bbox=_halo(pad=0.05))

        for yi, r_val, m_val, bl, col, mk, ls in zip(y, rc, m_mA, b_late, cols_m, mks_m, lss_m):
            ax[0].plot([0.0, r_val], [yi, yi], color=col, ls=ls, lw=1.6, zorder=2)
            ax[0].plot([r_val, r_raizer], [yi, yi], color=_tint(col, 0.50), lw=0.8, ls=":", zorder=1)
            ax[0].scatter([r_val], [yi], s=44, marker=mk, color=col, edgecolors="#FFFFFF",
                          linewidths=0.55, zorder=4)
            # Short R_c badge strictly inside [4.8, 7.9] -> NEVER crosses Raizer line!
            ax[0].text(r_val + 0.22, yi + 0.12, rf"${r_val:.2f}\,R_0$",
                       ha="left", va="bottom", fontsize=7.5, color=col, bbox=_halo(pad=0.04))
            # Aligned m and B_min metrics strictly to the RIGHT of Raizer line!
            ax[0].text(r_raizer + 0.28, yi + 0.11,
                       rf"$m={m_val:.1f}\,\mathrm{{mA\cdot m^2}}$",
                       ha="left", va="bottom", fontsize=7.5, color=col, bbox=_halo(pad=0.04))
            ax[0].text(r_raizer + 0.28, yi - 0.13,
                       rf"$B_{{\min}}={bl:.3f}B_0$",
                       ha="left", va="top", fontsize=7.5, style="italic",
                       color=PAL["slate"], bbox=_halo(pad=0.04))

        ax[0].set_yticks(y)
        ax[0].set_yticklabels(labels_m)
        ax[0].set_xlim(0.0, 14.3)
        ax[0].set_xticks([0, 2, 4, 6, 8])
        ax[0].set_ylim(-0.62, 2.88)
        ax[0].set_xlabel(r"Perpendicular cavity $R_{c,\max} / R_0$")
        _panel_tag(ax[0], "a")

        # (b) Stage 1 CUDA SPH trajectory — unbroken arrows, >= 7.5 pt labels, zero overlap!
        _pgf_grid(ax[1])
        v_ex = np.array([float(r["v_exp_kms"]) for r in sph_rows])
        q_mc = np.array([float(r["Q_3d_equiv_mC"]) for r in sph_rows])
        t_ev = np.array([float(r["T_eV_mean"]) for r in sph_rows])
        cols_s = [PAL["blue"], PAL["teal"], PAL["vermilion"]]
        mks_s = ["o", "s", "D"]

        ax[1].annotate(
            "", xy=(v_ex[1], q_mc[1]), xytext=(v_ex[0], q_mc[0]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.22",
                            color=PAL["teal"], lw=1.15, shrinkA=7, shrinkB=8,
                            connectionstyle="arc3,rad=-0.20"),
            zorder=3,
        )
        ax[1].annotate(
            "", xy=(v_ex[2], q_mc[2]), xytext=(v_ex[1], q_mc[1]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.22",
                            color=PAL["vermilion"], lw=1.15, shrinkA=8, shrinkB=9,
                            connectionstyle="arc3,rad=-0.16"),
            zorder=3,
        )

        sizes = 36.0 + 16.0 * t_ev
        for xi, yi, sz, col, mk in zip(v_ex, q_mc, sizes, cols_s, mks_s):
            ax[1].scatter([xi], [yi], s=sz, marker=mk, color=col,
                          edgecolors="#FFFFFF", linewidths=0.8, zorder=5)

        ax[1].text(v_ex[0] + 0.12, q_mc[0] - 0.18,
                   r"$30\,\mathrm{km/s},\,0^\circ$" "\n"
                   rf"${q_mc[0]:.2f}\,\mathrm{{mC}},\;{t_ev[0]:.1f}\,\mathrm{{eV}}$",
                   ha="left", va="top", fontsize=7.5, color=PAL["blue"], bbox=_halo(pad=0.05))
        ax[1].text(v_ex[1] + 0.30, q_mc[1] - 0.04,
                   r"$30\,\mathrm{km/s},\,30^\circ$" "\n"
                   rf"${q_mc[1]:.2f}\,\mathrm{{mC}},\;{t_ev[1]:.1f}\,\mathrm{{eV}}$",
                   ha="left", va="top", fontsize=7.5, color=PAL["teal"], bbox=_halo(pad=0.05))
        ax[1].text(v_ex[2] - 0.28, q_mc[2] + 0.14,
                   r"$50\,\mathrm{km/s},\,30^\circ$" "\n"
                   rf"${q_mc[2]:.2f}\,\mathrm{{mC}},\;{t_ev[2]:.1f}\,\mathrm{{eV}}$",
                   ha="right", va="bottom", fontsize=7.5, color=PAL["vermilion"], bbox=_halo(pad=0.05))

        # Place transition labels cleanly ABOVE the curved arrows (arrows 100% unbroken!)
        ax[1].text(3.75, 1.48, "+55% oblique\nshear jet",
                   ha="center", va="bottom", fontsize=7.5, color=PAL["teal"],
                   bbox=_halo(pad=0.05))
        ax[1].text(5.20, 2.30, r"$2.53\times$" "\n" r"($30\to 50$)",
                   ha="center", va="bottom", fontsize=7.5, color=PAL["vermilion"],
                   bbox=_halo(pad=0.05))

        ax[1].set_xlim(2.9, 8.1)
        ax[1].set_ylim(-0.08, 3.65)
        ax[1].set_xlabel(r"Expansion speed $v_{\mathrm{exp}}$ ($\mathrm{km/s}$)")
        ax[1].set_ylabel(r"3D-equivalent charge $Q$ ($\mathrm{mC}$)")
        _panel_tag(ax[1], "b")

        fig.tight_layout(w_pad=1.1)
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
