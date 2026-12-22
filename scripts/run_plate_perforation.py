#!/usr/bin/env python3
"""End-to-end driver for Fraunhofer-style thin-plate & Whipple-shield HVI perforation.

Supports both complementary physics regimes:
  * ``--mode md``  : nm-scale atomistic Kokkos LAMMPS MD (Option A) with
                     free rear face, perimeter PML clamp, cluster fragmentation,
                     and Fraunhofer side-on ParaView rendering.
  * ``--mode sph`` : mm/cm-scale continuum OpenCourant/OpenRadioss SPH (Option B)
                     with Johnson-Cook strength, Mie-Grueneisen EOS, tensile
                     spall cutoff, and Fraunhofer side-on ParaView rendering.

Example
-------
    # Macroscopic 60x60x2.5 mm Al Whipple shield hit by 5 mm Al sphere at 7 km/s
    python scripts/run_plate_perforation.py --mode sph --whipple \\
        --dx-mm 0.45 --threads 16 --outdir runs/plates/sph_whipple_al

    # Atomistic Al thin-plate perforation on GPU via Kokkos LAMMPS
    python scripts/run_plate_perforation.py --mode md --material Al \\
        --velocity-kms 10 --outdir runs/plates/md_plate_al
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from hvi_emp.solvers.lammps_postprocess import convert_dump
from hvi_emp.solvers.lammps_stage1 import (
    generate_input_deck,
    plate_perforation_config,
)
from hvi_emp.solvers.openradioss_plate import (
    OpenRadiossPlateConfig,
    run_opencourant_plate,
    write_opencourant_scene_script,
    write_plate_deck,
)
from hvi_emp.viz.paraview_scene import write_particle_scene_script


def _find_bin(explicit: str | None, env_name: str, bin_name: str) -> str | None:
    if explicit:
        return explicit
    for root in (
        Path.home() / "miniconda3" / "envs" / env_name / "bin" / bin_name,
        Path.home() / "mambaforge" / "envs" / env_name / "bin" / bin_name,
    ):
        if root.is_file():
            return str(root)
    return shutil.which(bin_name)


def _encode_mp4(frames_dir: Path, pattern: str, mp4_path: Path,
                ffmpeg_bin: str | None, fps: int = 24) -> None:
    if not ffmpeg_bin:
        print(f"  [warn] ffmpeg not found; PNG frames kept in {frames_dir}")
        return
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    cmd = [
        ffmpeg_bin, "-y", "-framerate", str(fps),
        "-i", str(frames_dir / pattern),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(mp4_path),
    ]
    subprocess.run(cmd, env=env, check=True)
    print(f"  wrote {mp4_path}")


def _run_pvbatch(script: Path, pvbatch_bin: str | None) -> None:
    if not pvbatch_bin:
        print(f"  [warn] pvbatch not found; run manually: pvbatch {script}")
        return
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["DISPLAY"] = ""
    subprocess.run([pvbatch_bin, str(script)], env=env, check=True)


def run_md_plate(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    cfg = plate_perforation_config(
        material=args.material,
        velocity=args.velocity_kms * 1e3,
        angle_deg=args.angle_deg,
        whipple=args.whipple,
        t_production=args.t_prod_ps * 1e-12,
    )
    pot_dir = args.potential_dir or str(Path.home() / "src" / "lammps" / "potentials")
    deck = generate_input_deck(cfg, potential_dir=pot_dir)
    deck_path = outdir / "in.plate"
    deck_path.write_text(deck)
    print(f"[md] wrote {deck_path} (material={args.material}, v={args.velocity_kms} km/s, "
          f"whipple={args.whipple}, t_prod={args.t_prod_ps} ps)")

    lmp = args.lmp or str(Path.home() / "src" / "lammps" / "build" / "lmp")
    if not Path(lmp).is_file():
        lmp = shutil.which("lmp") or shutil.which("lmp_mpi") or lmp
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["DISPLAY"] = ""
    cmd = [lmp, "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos",
           "newton", "on", "neigh", "half", "-in", str(deck_path)]
    print("[md] running:", " ".join(cmd))
    subprocess.run(cmd, cwd=outdir, env=env, check=True)

    dump = outdir / cfg.dump_path
    vtk_dir = outdir / "vtk"
    print(f"[md] converting {dump} -> {vtk_dir} (with fragment clustering)")
    conv = convert_dump(
        str(dump), str(vtk_dir),
        material=args.material,
        timestep_fs=cfg.timestep * 1e15,
        atoms=True,
        grid=False,
        fragments=True,
    )
    atoms_pvd = conv["atoms_pvd"]
    pvbatch = _find_bin(args.pvbatch, "paraview-env", "pvbatch")
    ffmpeg = _find_bin(args.ffmpeg, "ffmpeg-env", "ffmpeg")

    for tag, field in (("fragments", "fragment_id"), ("thermal", "T_eV")):
        scene_py = outdir / f"scene_{tag}.py"
        frames_dir = outdir / f"md_{tag}_frames"
        frames_dir.mkdir(exist_ok=True)
        png_stem = frames_dir / f"md_{tag}.png"
        mp4 = outdir / f"md_{tag}.mp4"
        write_particle_scene_script(
            atoms_pvd, str(scene_py),
            colour_by=field, preset="paper", point_size=2.2,
            camera="fraunhofer", movie_path=str(png_stem),
        )
        _run_pvbatch(scene_py, pvbatch)
        if list(frames_dir.glob(f"md_{tag}.*.png")):
            _encode_mp4(frames_dir, f"md_{tag}.%04d.png", mp4, ffmpeg, fps=args.fps)


def run_sph_plate(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    cfg = OpenRadiossPlateConfig(
        plate_material=args.material,
        projectile_material=args.projectile_material or args.material,
        plate_width_mm=args.plate_width_mm,
        plate_thickness_mm=args.plate_thickness_mm,
        projectile_diameter_mm=args.projectile_mm,
        velocity_m_s=args.velocity_kms * 1e3,
        angle_deg=args.angle_deg,
        dx_mm=args.dx_mm,
        whipple=args.whipple,
        rear_gap_mm=args.rear_gap_mm,
        rear_thickness_mm=args.rear_thickness_mm,
        t_end_ms=args.t_end_ms,
        n_frames=args.n_frames,
        run_name=args.run_name,
    )
    info = write_plate_deck(cfg, str(outdir))
    print(f"[sph] wrote deck: {info['n_particles']:,} SPH particles "
          f"(front={info['n_front_plate']:,}, proj={info['n_projectile']:,}, "
          f"rear={info['n_rear_plate']:,}, dx={cfg.dx_mm} mm)")

    res = run_opencourant_plate(str(outdir), run_name=cfg.run_name,
                                threads=args.threads)
    print(f"[sph] OpenCourant finished: {res['anim_count']} VTK frames in {res['vtk_dir']}")

    pvbatch = _find_bin(args.pvbatch, "paraview-env", "pvbatch")
    ffmpeg = _find_bin(args.ffmpeg, "ffmpeg-env", "ffmpeg")
    label = "Whipple Shield" if cfg.whipple else "Thin Plate"
    caption = (
        f"OpenCourant SPH {label}  |  {cfg.projectile_diameter_mm:.1f} mm "
        f"{cfg.projectile_material} -> {cfg.plate_thickness_mm:.1f} mm "
        f"{cfg.plate_material} @ {args.velocity_kms:.1f} km/s"
    )

    for tag, field in (
        ("strain", "SPHELEM_Plastic_Strain"),
        ("energy", "SPHELEM_Specific_Energy"),
    ):
        scene_py = outdir / f"scene_{tag}.py"
        mp4 = outdir / f"sph_{tag}.mp4"
        write_opencourant_scene_script(
            res["vtk_dir"], str(scene_py),
            dx_mm=cfg.dx_mm, colour_by=field,
            movie_path=str(mp4), resolution=(1920, 1080),
            caption=caption,
        )
        _run_pvbatch(scene_py, pvbatch)
        frames_dir = outdir / f"sph_{tag}_frames"
        if frames_dir.is_dir():
            _encode_mp4(frames_dir, "frame.%04d.png", mp4, ffmpeg, fps=args.fps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("md", "sph"), required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--material", default="Al")
    ap.add_argument("--projectile-material", default=None)
    ap.add_argument("--velocity-kms", type=float, default=7.0)
    ap.add_argument("--angle-deg", type=float, default=0.0)
    ap.add_argument("--whipple", action="store_true")
    # MD-specific
    ap.add_argument("--t-prod-ps", type=float, default=20.0)
    ap.add_argument("--potential-dir", default=None)
    ap.add_argument("--lmp", default=None)
    # SPH-specific
    ap.add_argument("--plate-width-mm", type=float, default=60.0)
    ap.add_argument("--plate-thickness-mm", type=float, default=2.5)
    ap.add_argument("--projectile-mm", type=float, default=5.0)
    ap.add_argument("--dx-mm", type=float, default=0.50)
    ap.add_argument("--rear-gap-mm", type=float, default=15.0)
    ap.add_argument("--rear-thickness-mm", type=float, default=2.5)
    ap.add_argument("--t-end-ms", type=float, default=0.014)
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--run-name", default="plate_hvi")
    # Rendering
    ap.add_argument("--pvbatch", default=None)
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--fps", type=int, default=24)

    args = ap.parse_args()
    if args.mode == "md":
        run_md_plate(args)
    else:
        run_sph_plate(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
