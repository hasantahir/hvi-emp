#!/usr/bin/env python3
"""Synchronized overlapping-timeline multi-scale composite movie renderer.

Unlike sequential chapter-by-chapter composites that cut abruptly between
solvers, this compositor places all available stages on one shared logarithmic
physical timeline (10^-13 s -> 10^-4 s) with simultaneous split-screen panels
during physical overlap windows (M2C <-> PIConGPU at omega_pe = nu_ei, and
M2C <-> Idefix during diamagnetic cavity inflation and pinch).

Examples
--------
    python scripts/render_overlap_composite.py \
        --md-dir full_chain/md \
        --idefix-dir full_chain/idefix_fig6 \
        --pic-dir full_chain/pic/run_ambipolar_256 \
        --out full_chain/overlap_composite
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))


def _find_ffmpeg() -> str | None:
    for cand in (
        os.environ.get("HVI_FFMPEG"),
        shutil.which("ffmpeg"),
        os.path.expanduser("~/.conda/envs/ffmpeg-env/bin/ffmpeg"),
        os.path.expanduser("~/miniconda3/envs/ffmpeg-env/bin/ffmpeg"),
        os.path.expanduser("~/miniforge3/envs/ffmpeg-env/bin/ffmpeg"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _load_md_series(md_dir: Path) -> list[tuple[float, Path]]:
    """Return list of (time_s, png_path) for rendered MD thermal frames."""
    pngs = sorted(md_dir.glob("md_thermal.*.png"))
    if not pngs:
        pngs = sorted(md_dir.glob("*.png"))
    if not pngs:
        return []
    times = []
    pvd = md_dir / "md_atoms.pvd"
    if pvd.is_file():
        try:
            root = ET.parse(pvd).getroot()
            for ds in root.findall(".//DataSet"):
                times.append(float(ds.attrib.get("timestep", "0")))
        except Exception:
            times = []
    if len(times) != len(pngs):
        times = list(np.linspace(0.0, 40e-12, len(pngs)))
    return list(zip(times, pngs))


def _load_idefix_series(idefix_dir: Path, t_offset_s: float = 0.0,
                        t_unit_s: float = 1.9272e-8):
    """Load Idefix 2D spherical VTK snapshots + cavity radius/pinch traces."""
    from hvi_emp.solvers.idefix_stage2 import cavity_radius, read_idefix_vtk

    vtks = sorted(glob.glob(str(idefix_dir / "vtk" / "data.*.vtk")))
    if not vtks:
        return None

    # Parse unit time from idefix.ini header if present
    ini = idefix_dir / "idefix.ini"
    if ini.is_file():
        for line in ini.read_text().splitlines():
            if "time = R0/v_A =" in line:
                try:
                    t_unit_s = float(line.split("=")[-1].strip().split()[0])
                except Exception:
                    pass

    os.environ.setdefault("IDEFIX_DIR", os.path.expanduser("~/src/idefix"))
    frames = []
    for vf in vtks:
        d = read_idefix_vtk(vf)
        r = getattr(d, "r", getattr(d, "x", None))
        th = getattr(d, "theta", getattr(d, "y", None))
        B = np.sqrt(d.data["BX1"][:, :, 0]**2 + d.data["BX2"][:, :, 0]**2
                    + d.data["BX3"][:, :, 0]**2)
        rho = d.data["RHO"][:, :, 0]
        c_eq = cavity_radius(rho, B, r, theta=th, axis_frac=0.5)
        t_s = t_offset_s + float(np.asarray(d.t).flat[0]) * t_unit_s
        frames.append({
            "t_s": t_s, "r": r, "theta": th, "B": B, "rho": rho,
            "R_eq": c_eq["R_cavity"], "B_max": float(B.max()),
            "B_min": c_eq["B_min"],
        })
    return frames


def _load_pic_trace(pic_dir: Path, t_offset_s: float = 1.0e-7):
    """Load PIConGPU field energy or probe E(t) trace."""
    probes = pic_dir / "probes.npz"
    if probes.is_file():
        z = np.load(probes)
        t = np.asarray(z["t"], float)
        E = np.asarray(z["E"], float)
        E_mag = np.linalg.norm(E, axis=-1)
        if E_mag.ndim == 2:
            i_best = int(np.argmax(E_mag.max(axis=1)))
            sig = E_mag[i_best]
        else:
            sig = E_mag
        return {"t_s": t_offset_s + t, "y": sig, "label": "|E_probe| [V/m]"}

    fe = pic_dir / "simOutput" / "fields_energy.dat"
    if not fe.is_file():
        fe = pic_dir / "fields_energy.dat"
    if fe.is_file():
        rows = []
        for ln in fe.read_text().splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            if len(parts) >= 3:
                rows.append((float(parts[0]), float(parts[1])))
        if rows:
            arr = np.array(rows)
            # Normalise step axis to ~ns physical window around t_offset_s
            t_rel = (arr[:, 0] / max(arr[-1, 0], 1.0)) * 2.5e-9
            return {"t_s": t_offset_s + t_rel, "y": arr[:, 1],
                    "label": "PIC EM field energy [J]"}
    return None


def _render_polar_B(ax, fr: dict, r_max_R0: float = 12.0) -> None:
    r = fr["r"]
    th = fr["theta"]
    B = fr["B"]
    mask = r <= r_max_R0
    R, TH = np.meshgrid(r[mask], th, indexing="ij")
    X = R * np.sin(TH)
    Z = R * np.cos(TH)
    B_sub = B[mask, :]
    # Mirror axisymmetric (r, theta) across x = 0 for a full meridian cross-section
    ax.pcolormesh(X, Z, B_sub, shading="auto", cmap="inferno", vmin=0.0, vmax=1.8)
    ax.pcolormesh(-X, Z, B_sub, shading="auto", cmap="inferno", vmin=0.0, vmax=1.8)
    ax.set_aspect("equal")
    ax.set_xlim(-r_max_R0, r_max_R0)
    ax.set_ylim(-r_max_R0, r_max_R0)
    ax.set_xlabel("Equatorial x / R0 (perp B0)", color="white", fontsize=9)
    ax.set_ylabel("Polar z / R0 (along B0)", color="white", fontsize=9)
    ax.set_title(
        f"Idefix MHD Cavity  |  t = {fr['t_s']*1e6:.2f} us  |  "
        f"R_eq = {fr['R_eq']:.2f} R0, B_max = {fr['B_max']:.2f} B0",
        color="#f5c542", fontsize=10, fontweight="bold")
    ax.tick_params(colors="white", labelsize=8)
    ax.set_facecolor("#0b0d14")


def render_composite(args) -> int:
    out_dir = Path(args.out).expanduser().resolve()
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    audit = {}
    if args.audit and Path(args.audit).is_file():
        audit = json.loads(Path(args.audit).read_text())

    md_series = _load_md_series(Path(args.md_dir)) if args.md_dir else []
    t_id_off = float(audit.get("downstream", {}).get("idefix", {}).get("t_start_s", 0.0))
    id_series = _load_idefix_series(Path(args.idefix_dir), t_offset_s=t_id_off) if args.idefix_dir else None
    t_pic_off = float(audit.get("downstream", {}).get("picongpu", {}).get("t_start_s", 1.5e-7))
    pic_trace = _load_pic_trace(Path(args.pic_dir), t_offset_s=t_pic_off) if args.pic_dir else None

    if not md_series and not id_series:
        print("Nothing to render: provide at least --md-dir or --idefix-dir",
              file=sys.stderr)
        return 2

    # Master frame schedule: n_frames smoothly sweeping log10(t) from 1e-13 s to 1.3e-5 s
    n_frames = int(args.frames)
    t_min_log, t_max_log = -13.0, -4.85
    t_grid = 10.0 ** np.linspace(t_min_log, t_max_log, n_frames)

    t_handoff_coll = float(audit.get("source", {}).get("time_s", 2.0e-7))
    t_handoff_mag = max(t_id_off, 5.0e-7)

    # Precompute Idefix time arrays for cursor plots
    if id_series:
        id_t = np.array([f["t_s"] for f in id_series])
        id_req = np.array([f["R_eq"] for f in id_series])
        id_bmax = np.array([f["B_max"] for f in id_series])

    for k, t_cur in enumerate(t_grid):
        fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="#090b10")
        gs = gridspec.GridSpec(3, 2, height_ratios=[3.2, 1.1, 0.9],
                               hspace=0.35, wspace=0.16,
                               left=0.05, right=0.97, top=0.93, bottom=0.06)

        fig.suptitle(
            f"HVI-EMP Multi-Scale Synchronized Timeline  |  t = {t_cur:.2e} s",
            color="white", fontsize=14, fontweight="bold")

        # --- Left panel: LAMMPS MD (crater/ejecta closure) ---
        ax_l = fig.add_subplot(gs[0, 0], facecolor="#0b0d14")
        if md_series:
            md_times = np.array([m[0] for m in md_series])
            idx_md = int(np.argmin(np.abs(md_times - min(t_cur, md_times[-1]))))
            img = plt.imread(str(md_series[idx_md][1]))
            ax_l.imshow(img)
            ax_l.axis("off")
            tag = "ACTIVE" if t_cur <= md_times[-1] * 2.0 else "FINAL STATE (tau=vt/d_p closure)"
            ax_l.set_title(
                f"Stage 1 (Atomistic MD): LAMMPS  |  t = {md_times[idx_md]*1e12:.2f} ps  [{tag}]",
                color="#7fd4ff", fontsize=10, fontweight="bold")
        else:
            ax_l.axis("off")

        # --- Right panel: Idefix MHD diamagnetic cavity ---
        ax_r = fig.add_subplot(gs[0, 1], facecolor="#0b0d14")
        if id_series:
            idx_id = int(np.argmin(np.abs(id_t - t_cur)))
            _render_polar_B(ax_r, id_series[idx_id])
        else:
            ax_r.axis("off")

        # --- Middle row: Dual-band signatures (LF Idefix cavity + UHF PIC EMP) ---
        ax_w1 = fig.add_subplot(gs[1, 0], facecolor="#10131c")
        if pic_trace is not None:
            ax_w1.plot((pic_trace["t_s"] - pic_trace["t_s"][0]) * 1e9,
                       pic_trace["y"], color="#ff7a59", lw=1.6)
            ax_w1.set_title("Stage 3 (Kinetic UHF EMP): PIConGPU", color="#ff7a59", fontsize=9)
            ax_w1.set_xlabel("t - t_handoff [ns]", color="white", fontsize=8)
            ax_w1.set_ylabel(pic_trace["label"], color="white", fontsize=8)
            ax_w1.tick_params(colors="white", labelsize=7)
            ax_w1.grid(alpha=0.2)
        else:
            ax_w1.axis("off")

        ax_w2 = fig.add_subplot(gs[1, 1], facecolor="#10131c")
        if id_series:
            ax_w2.plot(id_t * 1e6, id_req, color="#4cd3c2", lw=1.8, label="R_eq / R0")
            ax_w2.axvline(t_cur * 1e6, color="#f5c542", ls="--", lw=1.2)
            ax_w2.set_title("Stage 2 (LF ~100 kHz Cavity Cycle): Idefix MHD",
                            color="#4cd3c2", fontsize=9)
            ax_w2.set_xlabel("Physical time [us]", color="white", fontsize=8)
            ax_w2.set_ylabel("Equatorial R_cav / R0", color="#4cd3c2", fontsize=8)
            ax_w2.tick_params(colors="white", labelsize=7)
            ax_w2.grid(alpha=0.2)
            ax_b = ax_w2.twinx()
            ax_b.plot(id_t * 1e6, id_bmax, color="#ff5c8a", lw=1.2, alpha=0.8, label="B_max/B0")
            ax_b.set_ylabel("B_max / B0", color="#ff5c8a", fontsize=8)
            ax_b.tick_params(colors="#ff5c8a", labelsize=7)
        else:
            ax_w2.axis("off")

        # --- Bottom row: Shared logarithmic overlap timeline ---
        ax_t = fig.add_subplot(gs[2, :], facecolor="#10131c")
        bars = [
            ("LAMMPS MD (atomistic closure)", -13.0, -10.0, "#7fd4ff"),
            ("M2C Hydro + Non-Ideal Saha",    -10.5,  -4.9, "#a5e887"),
            ("PIConGPU / WarpX (UHF EMP)",    np.log10(max(t_handoff_coll, 1e-9)),
                                              np.log10(max(t_handoff_coll, 1e-9)) + 0.8, "#ff7a59"),
            ("Idefix MHD (Diamagnetic Cavity)", np.log10(max(t_handoff_mag, 1e-8)), -4.9, "#4cd3c2"),
        ]
        for yi, (label, x0, x1, col) in enumerate(bars):
            ax_t.barh(yi, x1 - x0, left=x0, height=0.55, color=col, alpha=0.82)
            ax_t.text(x0 + 0.08, yi, label, color="#090b10", va="center",
                      fontsize=8, fontweight="bold")
        ax_t.axvline(np.log10(t_handoff_coll), color="#ff7a59", ls=":", lw=1.4)
        ax_t.text(np.log10(t_handoff_coll) + 0.05, 3.45, "Handoff 1: w_pe = nu_ei",
                  color="#ff7a59", fontsize=8)
        ax_t.axvline(np.log10(t_handoff_mag), color="#4cd3c2", ls=":", lw=1.4)
        ax_t.text(np.log10(t_handoff_mag) + 0.05, 3.45, "Handoff 2: beta_kin <= 100",
                  color="#4cd3c2", fontsize=8)
        ax_t.axvline(np.log10(t_cur), color="#f5c542", lw=2.2)
        ax_t.set_xlim(t_min_log, t_max_log)
        ax_t.set_ylim(-0.6, 3.85)
        ax_t.set_yticks([])
        ax_t.set_xlabel("log10( Physical Time [s] )   --   Shared Overlapping Multi-Physics Clock",
                        color="white", fontsize=9)
        ax_t.tick_params(colors="white", labelsize=8)
        ax_t.grid(axis="x", alpha=0.2)

        fig.savefig(frames_dir / f"overlap.{k:04d}.png", facecolor=fig.get_facecolor())
        plt.close(fig)

    ffmpeg = _find_ffmpeg()
    mp4 = out_dir / "overlap_composite.mp4"
    if ffmpeg:
        env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps),
             "-i", str(frames_dir / "overlap.%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)],
            env=env, check=True)
        print(f"Wrote {mp4} ({n_frames} frames)")
    else:
        print(f"Wrote {n_frames} frames to {frames_dir} (no ffmpeg found)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--md-dir", help="directory with md_thermal.*.png and md_atoms.pvd")
    ap.add_argument("--idefix-dir", help="Idefix run directory with vtk/data.*.vtk")
    ap.add_argument("--pic-dir", help="PIConGPU run directory with probes.npz or fields_energy.dat")
    ap.add_argument("--audit", help="optional handoff_audit.json for exact handoff timestamps")
    ap.add_argument("--out", default=str(_REPO / "full_chain" / "overlap_composite"))
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args(argv)
    return render_composite(args)


if __name__ == "__main__":
    raise SystemExit(main())
