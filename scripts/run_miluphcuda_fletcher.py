#!/usr/bin/env python3
"""End-to-end Stage 1 CUDA SPH (miluphcuda) + non-ideal Saha + Fletcher Fig. 6 renderer.

Generates a hypervelocity impact SPH deck, executes ``miluphcuda`` on an NVIDIA GPU,
post-processes every snapshot through ``hvi_emp``'s non-ideal Saha ionisation tables
to produce ParaView ``.vtp``/``.pvd`` files, renders Fletcher et al. (2015) Fig. 6
style 3-panel frames + ``.mp4``, and writes ``summary.json`` + ``idefix_handoff.json``
for direct Stage 2 half-space MHD coupling.

Usage
-----
    python scripts/run_miluphcuda_fletcher.py \\
        --velocity-kms 30 --angle-deg 30 --ppr 20 --n-outputs 60 \\
        --outdir runs/sph_fletcher/al30_oblique30_ppr20
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from hvi_emp.solvers.miluphcuda_stage1 import (
    MiluphCUDAConfig,
    load_miluphcuda_ascii,
    postprocess_sph_frame,
    write_problem_directory,
)


def _write_pvd(pvd_path: Path, entries: list[tuple[float, str]]) -> None:
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        '  <Collection>',
    ]
    for t_s, rel_file in entries:
        lines.append(f'    <DataSet timestep="{t_s:.9e}" group="" part="0" file="{rel_file}"/>')
    lines += ['  </Collection>', '</VTKFile>', '']
    pvd_path.write_text("\n".join(lines))


def _render_frame(snap: dict, saha: dict, out_png: Path, *,
                  t_ns: float, cfg: MiluphCUDAConfig,
                  xlim_um: tuple[float, float], ylim_um: tuple[float, float]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_um = snap["pos"][:, 0] * 1e6
    y_um = snap["pos"][:, 1] * 1e6
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9), dpi=160, facecolor="#090c12")
    fig.suptitle(
        f"Stage 1 CUDA SPH (miluphcuda, {cfg.angle_deg:.0f}° "
        f"{cfg.projectile.name}→{cfg.target.name} @ {cfg.velocity/1e3:.0f} km/s)  "
        f"—  t = {t_ns:.2f} ns",
        color="white", fontsize=12, fontweight="bold", y=0.98,
    )
    panels = [
        (snap["rho"], "cividis", 0.0, 3500.0, r"Mass Density [kg/m$^3$]"),
        (np.log10(np.maximum(saha["n_e"], 1.0)), "cividis", 14.0, 29.0,
         r"Inferred $\log_{10}(n_e\ [\mathrm{m}^{-3}])$ (non-ideal Saha)"),
        (saha["T_eV"], "inferno", 0.0, 6.0, "Inferred Temperature [eV]"),
    ]
    pt_size = max(1.2, min(4.5, 28.0 / max(cfg.particles_per_radius, 4)))
    for ax, (val, cmap, vmin, vmax, lbl) in zip(axes, panels):
        ax.set_facecolor("#000000")
        sc = ax.scatter(x_um, y_um, c=val, s=pt_size, cmap=cmap,
                        vmin=vmin, vmax=vmax, linewidths=0)
        ax.set_xlim(*xlim_um)
        ax.set_ylim(*ylim_um)
        ax.set_aspect("equal")
        ax.set_xlabel("x [µm]", color="white", fontsize=9)
        ax.set_ylabel("y [µm]", color="white", fontsize=9)
        ax.tick_params(colors="white", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#444")
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.14, fraction=0.05)
        cb.set_label(lbl, color="white", fontsize=9)
        cb.ax.xaxis.set_tick_params(color="white", labelsize=8)
        plt.setp(plt.getp(cb.ax.axes, "xticklabels"), color="white")
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    plt.savefig(out_png, facecolor="#090c12")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--projectile", default="Al")
    ap.add_argument("--target", default="Al")
    ap.add_argument("--diameter-um", type=float, default=100.0)
    ap.add_argument("--velocity-kms", type=float, default=30.0)
    ap.add_argument("--angle-deg", type=float, default=30.0)
    ap.add_argument("--dim", type=int, default=2, choices=(2, 3))
    ap.add_argument("--ppr", type=int, default=16, help="Particles per projectile radius")
    ap.add_argument("--width-radii", type=float, default=18.0)
    ap.add_argument("--depth-radii", type=float, default=10.0)
    ap.add_argument("--t-end-scale", type=float, default=12.0,
                    help="Stop time in units of projectile transit time D/v")
    ap.add_argument("--n-outputs", type=int, default=50)
    ap.add_argument("--rk-precision", type=float, default=1.0e-4)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--postprocess-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    D = args.diameter_um * 1e-6
    v = args.velocity_kms * 1e3
    t_end = args.t_end_scale * D / v

    cfg = MiluphCUDAConfig(
        projectile=args.projectile,
        target=args.target,
        diameter=D,
        velocity=v,
        angle_deg=args.angle_deg,
        dim=args.dim,
        particles_per_radius=args.ppr,
        target_width_radii=args.width_radii,
        target_depth_radii=args.depth_radii,
        t_end=t_end,
        n_outputs=args.n_outputs,
        rk_precision=args.rk_precision,
    )

    out_dir = Path(args.outdir).resolve()
    est = cfg.estimate_particles()
    print(
        f"miluphcuda Fletcher SPH: {cfg.projectile.name}->{cfg.target.name} "
        f"D={args.diameter_um:.0f} um, v={args.velocity_kms:.1f} km/s, "
        f"angle={args.angle_deg:.0f} deg, dim={cfg.dim}D, ppr={cfg.particles_per_radius} "
        f"(~{est['total']:,} particles, t_end={t_end*1e9:.2f} ns, {cfg.n_outputs} snaps)",
        flush=True,
    )
    if args.dry_run:
        return 0

    if not args.postprocess_only:
        res = write_problem_directory(cfg, str(out_dir))
        print(f"Wrote deck to {out_dir}: {res['particles']}", flush=True)
        # Remove any stale snapshots before a fresh run
        for old in glob.glob(str(out_dir / "impact.[0-9][0-9][0-9][0-9]")):
            if not old.endswith("impact.0000"):
                os.remove(old)
        log_file = out_dir / "miluphcuda.log"
        t0 = time.time()
        print(f"Running ./run.sh (stdout -> {log_file}) ...", flush=True)
        with open(log_file, "w") as lf:
            proc = subprocess.run(
                ["bash", str(out_dir / "run.sh")],
                cwd=str(out_dir),
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        wall_s = time.time() - t0
        if proc.returncode != 0:
            tail = log_file.read_text(errors="replace").splitlines()[-25:]
            print("miluphcuda FAILED; tail of miluphcuda.log:\n" + "\n".join(tail), flush=True)
            return proc.returncode
        print(f"miluphcuda completed in {wall_s:.1f} s ({wall_s/60.0:.2f} min)", flush=True)

    snaps = sorted(glob.glob(str(out_dir / "impact.[0-9][0-9][0-9][0-9]")))
    if len(snaps) < 2:
        print(f"ERROR: expected >= 2 snapshots in {out_dir}, found {len(snaps)}", flush=True)
        return 1

    vtp_dir = out_dir / "vtp"
    frames_dir = out_dir / "frames"
    vtp_dir.mkdir(exist_ok=True)
    frames_dir.mkdir(exist_ok=True)

    dt_out = cfg.t_end / max(cfg.n_outputs, 1)
    R_um = cfg.radius * 1e6
    xlim_um = (-0.42 * cfg.target_width_radii * R_um, 0.62 * cfg.target_width_radii * R_um)
    ylim_um = (-1.05 * cfg.target_depth_radii * R_um, 1.35 * cfg.target_depth_radii * R_um)

    history = []
    pvd_entries = []
    best_idx = len(snaps) - 1
    best_score = -1.0

    for i, spath in enumerate(snaps):
        t_s = i * dt_out
        s = load_miluphcuda_ascii(spath, dim=cfg.dim)
        vtp_rel = f"vtp/sph_{i:04d}.vtp"
        saha = postprocess_sph_frame(
            s["pos"], s["vel"], s["mass"], s["rho"], s["e_int"],
            material=cfg.target.name,
            surface_y=0.0,
            vtp_path=str(out_dir / vtp_rel),
        )
        pvd_entries.append((t_s, vtp_rel))
        # In 2D plane-strain, total_charge_C is per unit z-depth [C/m]; scale by D for 3D equivalent
        q_3d = saha["total_charge_C"] * (cfg.diameter if cfg.dim == 2 else 1.0)
        rec = {
            "frame": i,
            "time_s": t_s,
            "n_plume": saha["n_plume"],
            "total_charge_raw_C_or_C_per_m": saha["total_charge_C"],
            "total_charge_3d_equiv_C": q_3d,
            "T_eV_max": saha["T_eV_max"],
            "T_eV_mean": saha["T_eV_mean"],
            "Zbar_mean": saha["Zbar_mean"],
            "v_expansion_mean_m_s": saha["v_expansion_mean"],
            "omega_pe_max_rad_s": saha["omega_pe_max"],
        }
        history.append(rec)
        # Prefer developed plume frame with both high charge and hot plasma
        score = q_3d * max(saha["T_eV_mean"], 0.1) if i >= len(snaps) // 3 else -1.0
        if score > best_score:
            best_score = score
            best_idx = i

        if cfg.dim == 2:
            _render_frame(
                s, saha, frames_dir / f"fig6_sph.{i:04d}.png",
                t_ns=t_s * 1e9, cfg=cfg, xlim_um=xlim_um, ylim_um=ylim_um,
            )

    _write_pvd(out_dir / "sph.pvd", pvd_entries)

    # Copy headline snapshot and encode mp4
    if cfg.dim == 2:
        hero_src = frames_dir / f"fig6_sph.{best_idx:04d}.png"
        hero_dst = out_dir / "fletcher_sph_fig6.png"
        if hero_src.is_file():
            hero_dst.write_bytes(hero_src.read_bytes())

        ffmpeg = args.ffmpeg or "/home/hasan/miniconda3/envs/ffmpeg-env/bin/ffmpeg"
        if not os.path.exists(ffmpeg):
            ffmpeg = "ffmpeg"
        mp4 = out_dir / "fletcher_sph_fig6.mp4"
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        subprocess.run([
            ffmpeg, "-y", "-loglevel", "error", "-framerate", "12",
            "-i", str(frames_dir / "fig6_sph.%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4),
        ], env=env, check=True)
        print(f"Wrote {mp4} ({len(snaps)} frames) and {hero_dst} (frame {best_idx})", flush=True)

    peak = history[best_idx]
    summary = {
        "config": {
            "projectile": cfg.projectile.name,
            "target": cfg.target.name,
            "diameter_m": cfg.diameter,
            "velocity_m_s": cfg.velocity,
            "angle_deg": cfg.angle_deg,
            "dim": cfg.dim,
            "particles_per_radius": cfg.particles_per_radius,
            "t_end_s": cfg.t_end,
            "n_outputs": cfg.n_outputs,
            "rk_precision": cfg.rk_precision,
        },
        "best_frame": peak,
        "final_frame": history[-1],
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # Stage 1 SPH -> Stage 2 Idefix half-space handoff summary
    handoff = {
        "source": str(out_dir / f"impact.{best_idx:04d}"),
        "time_s": peak["time_s"],
        "material": cfg.target.name,
        "plume_angle_deg": cfg.angle_deg,
        "T_eV_mean": peak["T_eV_mean"],
        "T_eV_max": peak["T_eV_max"],
        "Zbar_mean": peak["Zbar_mean"],
        "v_expansion_m_s": peak["v_expansion_mean_m_s"],
        "total_charge_3d_equiv_C": peak["total_charge_3d_equiv_C"],
        "note": "Non-ideal Saha plasma state inferred per SPH particle (Fletcher 2015 Sec. II.A.2)",
    }
    (out_dir / "idefix_handoff.json").write_text(json.dumps(handoff, indent=2))
    print("Peak plume summary:", json.dumps(peak), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
