#!/usr/bin/env python3
"""Render Fletcher Fig. 6 style 3-panel plots from a 2D half-space Idefix run.

Produces side-by-side panels of:
  1. Mass density rho [kg/m^3] (log scale above conducting target wall y = 0)
  2. Inferred plasma electron density n_e [m^-3] with overlaid exact magnetic
     field lines (contours of the magnetic flux function Psi where B = curl(Psi z))
  3. Plasma temperature [eV]

Usage
-----
    python scripts/render_idefix_fig6.py full_chain/idefix_fig6_halfspace
    python scripts/render_idefix_fig6.py full_chain/idefix_fig6_halfspace --movie
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from hvi_emp.constants import EV, K_B, M_ELECTRON
from hvi_emp.ionization import get_table
from hvi_emp.materials import get_material
from hvi_emp.solvers.idefix_stage2 import fletcher_idefix_config, read_idefix_vtk


def magnetic_flux_function(Bx: np.ndarray, By: np.ndarray,
                           x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Integrate Psi(x, y) such that Bx = dPsi/dy and By = -dPsi/dx.

    For divergence-free 2D B(x, y), iso-contours of Psi are exact magnetic
    field lines. Shape of Bx, By is (nx, ny).
    """
    nx, ny = Bx.shape
    dx = np.gradient(x)
    dy = np.gradient(y)
    psi = np.zeros((nx, ny), dtype=np.float64)
    # Integrate along bottom boundary y = 0: dPsi/dx = -By
    psi[1:, 0] = -np.cumsum(0.5 * (By[:-1, 0] + By[1:, 0]) * np.diff(x))
    # Integrate upward in y from each x column: dPsi/dy = +Bx
    psi[:, 1:] = psi[:, :1] + np.cumsum(
        0.5 * (Bx[:, :-1] + Bx[:, 1:]) * np.diff(y)[None, :], axis=1
    )
    return psi


def render_snapshot(vtk_path: str, out_png: str, *, cfg, mat_name: str = "Al",
                    table=None, ne_range: tuple[float, float] = (11.5, 17.0)) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = read_idefix_vtk(vtk_path)
    x = d.x
    y = d.y
    n = cfg.normalised()
    mat = get_material(mat_name)
    if table is None:
        table = get_table(mat)

    rho_code = d.data["RHO"][:, :, 0]
    prs_code = d.data["PRS"][:, :, 0]
    Bx = d.data["BX1"][:, :, 0]
    By = d.data["BX2"][:, :, 0]
    t_code = float(np.squeeze(d.t))

    rho_si = np.maximum(rho_code * n["unit_density"], 1e-30)
    prs_si = np.maximum(prs_code * n["unit_pressure"], 1e-30)
    n_heavy = rho_si / mat.m_atom
    # Single-fluid T estimate [K] from ideal gas P = n_heavy k_B T (iterated once with Zbar)
    T_K = np.clip(prs_si / (np.maximum(n_heavy, 1.0) * K_B), 300.0, 2.0e6)
    Zbar = table.Zbar(n_heavy, T_K)
    T_K = np.clip(prs_si / (np.maximum(n_heavy * (1.0 + Zbar), 1.0) * K_B), 300.0, 2.0e6)
    Zbar = table.Zbar(n_heavy, T_K)
    T_eV = T_K / (EV / K_B)
    n_e = np.maximum(Zbar * n_heavy, 1.0)

    # Mask the tenuous MHD numerical ambient floor (rho <= 10 * rho_amb) when
    # plotting temperature so the low-density ambient pressure floor does not
    # saturate the plume temperature colorbar (matches Fletcher Fig. 6 black
    # vacuum background).
    plume_mask = rho_code > 10.0
    T_plot = np.where(plume_mask, T_eV, 0.0)
    ne_min_log, ne_max_log = ne_range

    psi = magnetic_flux_function(Bx, By, x, y)

    X, Y = np.meshgrid(x, y, indexing="ij")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), dpi=160, facecolor="#090c12")
    fig.suptitle(
        f"Stage 2 Half-Space Oblique MHD (Idefix, {cfg.plume_angle_deg:.0f}° plume, "
        f"horizontal $B_0$)  —  $t = {t_code:.1f}\\,\\tau_A$ "
        f"({t_code * n['unit_time'] * 1e6:.2f} µs)",
        color="white", fontsize=12, fontweight="bold", y=0.98,
    )

    panels = [
        (np.log10(np.maximum(rho_code, 1e-2)), "cividis", 0.0, 5.5,
         r"$\log_{10}(\rho / \rho_{\mathrm{amb}})$", False),
        (np.log10(n_e), "cividis", ne_min_log, ne_max_log,
         r"$\log_{10}(n_e\ [\mathrm{m}^{-3}])$ + $\mathbf{B}$ lines", True),
        (T_plot, "inferno", 0.0, 6.0, "Plume Temperature [eV]", False),
    ]
    for ax, (field, cmap, vmin, vmax, label, draw_b) in zip(axes, panels):
        ax.set_facecolor("#000000")
        im = ax.pcolormesh(X, Y, field, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        if draw_b:
            levels = np.linspace(float(psi.min()), float(psi.max()), 28)
            ax.contour(X, Y, psi, levels=levels, colors="white",
                       linestyles="solid", linewidths=0.75, alpha=0.88)
        ax.axhline(0.0, color="#c8c2b0", lw=2.0)
        ax.set_xlim(-8.0, 10.0)
        ax.set_ylim(0.0, 14.0)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x / R_0$  (target surface at $y = 0$)", color="white", fontsize=9)
        ax.set_ylabel(r"$y / R_0$", color="white", fontsize=9)
        ax.tick_params(colors="white", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#444")
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.14, fraction=0.05)
        cb.set_label(label, color="white", fontsize=9)
        cb.ax.xaxis.set_tick_params(color="white", labelsize=8)
        plt.setp(plt.getp(cb.ax.axes, "xticklabels"), color="white")

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    plt.savefig(out_png, facecolor="#090c12")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", help="Idefix half-space run directory (contains vtk/)")
    ap.add_argument("--material", default="Al")
    ap.add_argument("--movie", action="store_true", help="Render all frames and assemble mp4")
    ap.add_argument("--frame", type=int, default=None, help="Frame index for static snapshot (default: 1/3 through run)")
    ap.add_argument("--ffmpeg", default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    vtks = sorted(glob.glob(str(run_dir / "vtk" / "data.*.vtk")))
    if not vtks:
        raise SystemExit(f"No VTK snapshots found under {run_dir / 'vtk'}")

    cfg = fletcher_idefix_config("fig6_halfspace")
    table = get_table(get_material(args.material))

    if args.movie:
        frames_dir = run_dir / "fig6_frames"
        frames_dir.mkdir(exist_ok=True)
        for i, v in enumerate(vtks):
            render_snapshot(v, str(frames_dir / f"fig6.{i:04d}.png"),
                            cfg=cfg, mat_name=args.material, table=table)
        ffmpeg = args.ffmpeg or "/home/hasan/miniconda3/envs/ffmpeg-env/bin/ffmpeg"
        if not os.path.exists(ffmpeg):
            ffmpeg = "ffmpeg"
        mp4 = run_dir / "idefix_fig6_draping.mp4"
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        subprocess.run([
            ffmpeg, "-y", "-loglevel", "error", "-framerate", "10",
            "-i", str(frames_dir / "fig6.%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4),
        ], env=env, check=True)
        print(f"Wrote {mp4} ({len(vtks)} frames)")
    else:
        idx = args.frame if args.frame is not None else len(vtks) // 3
        mid = vtks[max(0, min(idx, len(vtks) - 1))]
        out = str(run_dir / "idefix_fig6_draping.png")
        render_snapshot(mid, out, cfg=cfg, mat_name=args.material, table=table)
        print(f"Wrote {out} from {os.path.basename(mid)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
