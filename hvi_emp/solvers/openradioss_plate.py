"""Macroscopic mm/cm hypervelocity thin-plate & Whipple-shield perforation via
OpenRadioss / OpenCourant SPH (Smoothed Particle Hydrodynamics).

Complements ``lammps_stage1`` (nm-scale atomistic MD): here the target is a
real macroscopic millimetre-to-centimetre metallic plate (or 2-plate Whipple
sandwich) modelled with SPH particles (``/SPHCEL``, ``/PROP/SPH``),
Johnson-Cook elasto-plastic strength with thermal softening (``/MAT/LAW4``),
Mie-Grueneisen shock EOS (``/EOS/GRUNEISEN``), and tensile spall cutoff
``P_min`` -- the continuum constitutive model used in Fraunhofer EMI's
SOPHY/SPH spacecraft plate perforation simulations.

Units in the generated ``.rad`` deck: ``kg, mm, ms``
  * length    : mm
  * time      : ms
  * mass      : kg
  * velocity  : mm/ms == m/s
  * density   : kg/mm^3  (Al 2700 kg/m^3 -> 2.70e-6 kg/mm^3)
  * pressure  : GPa      (kg / (mm * ms^2))

Requires OpenCourant / OpenRadioss Linux64 prebuilt binaries
(``starter_linux64_gf``, ``engine_linux64_gf``, ``anim_to_vtk_linux64_gf``).
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PlateMaterialJC:
    """Johnson-Cook + Mie-Grueneisen parameters in (kg, mm, ms) -> GPa, m/s."""
    name: str
    rho0: float       # kg/mm^3
    E: float          # GPa, Young's modulus
    nu: float         # Poisson ratio
    A: float          # GPa, JC yield stress
    B: float          # GPa, JC hardening modulus
    n: float          # JC hardening exponent
    C: float          # JC strain-rate coefficient
    eps_dot0: float   # 1/ms, reference strain rate
    m: float          # JC thermal softening exponent
    T_melt: float     # K
    T_room: float     # K
    rho_cp: float     # GPa/K  (= rho0 [kg/mm^3] * Cp [mm^2/(ms^2 K)])
    P_min: float      # GPa, tensile spall cutoff (negative)
    c0: float         # m/s (== mm/ms), bulk sound speed
    s1: float         # linear Hugoniot slope
    gamma0: float     # Mie-Grueneisen parameter


JC_MATERIALS: dict[str, PlateMaterialJC] = {
    # Al 6061-T6 (Steinberg 1996 / Johnson-Cook / Lesuer)
    "Al": PlateMaterialJC(
        name="Al6061_T6",
        rho0=2.70e-6,
        E=69.0,
        nu=0.33,
        A=0.324,
        B=0.114,
        n=0.42,
        C=0.002,
        eps_dot0=1.0e-3,
        m=1.34,
        T_melt=925.0,
        T_room=293.0,
        rho_cp=2.42e-3,      # 2700 kg/m^3 * 896 J/(kg K) = 2.42e6 J/(m^3 K) = 2.42e-3 GPa/K
        P_min=-1.20,         # spall strength ~1.2 GPa
        c0=5386.0,
        s1=1.339,
        gamma0=2.0,
    ),
    # Copper OFHC
    "Cu": PlateMaterialJC(
        name="Cu_OFHC",
        rho0=8.96e-6,
        E=124.0,
        nu=0.34,
        A=0.090,
        B=0.292,
        n=0.31,
        C=0.025,
        eps_dot0=1.0e-3,
        m=1.09,
        T_melt=1356.0,
        T_room=293.0,
        rho_cp=3.45e-3,
        P_min=-1.50,
        c0=3940.0,
        s1=1.489,
        gamma0=1.99,
    ),
    # Iron / mild steel
    "Fe": PlateMaterialJC(
        name="Armco_Fe",
        rho0=7.89e-6,
        E=207.0,
        nu=0.29,
        A=0.175,
        B=0.380,
        n=0.32,
        C=0.060,
        eps_dot0=1.0e-3,
        m=0.55,
        T_melt=1811.0,
        T_room=293.0,
        rho_cp=3.57e-3,
        P_min=-2.00,
        c0=4570.0,
        s1=1.49,
        gamma0=1.93,
    ),
}


@dataclass
class OpenRadiossPlateConfig:
    """Macroscopic mm/cm SPH thin-plate (or Whipple shield) perforation setup."""
    plate_material: str = "Al"
    projectile_material: str = "Al"
    plate_width_mm: float = 60.0       # square plate side Lx = Ly [mm]
    plate_thickness_mm: float = 2.5    # front bumper plate thickness [mm]
    projectile_diameter_mm: float = 5.0
    velocity_m_s: float = 7000.0       # 7 km/s classic orbital-debris Whipple speed
    angle_deg: float = 0.0             # incidence from plate normal [deg]
    dx_mm: float = 0.75                # SPH particle spacing [mm]
    whipple: bool = False              # add rear witness plate
    rear_gap_mm: float = 15.0          # gap between bumper and rear plate [mm]
    rear_thickness_mm: float = 2.5     # rear witness plate thickness [mm]
    standoff_mm: float = 2.0           # initial projectile standoff [mm]
    t_end_ms: float = 0.015            # 15 us -> ~105 mm travel at 7 km/s
    n_frames: int = 60                 # /ANIM/DT frames
    clamp_rim_mm: float = 3.0          # clamped perimeter rim width [mm]
    run_name: str = "plate_hvi"

    def plate_mat(self) -> PlateMaterialJC:
        return JC_MATERIALS[self.plate_material]

    def proj_mat(self) -> PlateMaterialJC:
        return JC_MATERIALS[self.projectile_material]


def _f20(val: float) -> str:
    return f"{val:20.6E}"


def _i10(val: int) -> str:
    return f"{val:10d}"


def _build_sph_geometry(cfg: OpenRadiossPlateConfig) -> dict:
    """Generate uniform cubic SPH lattices for plate(s) and spherical projectile."""
    dx = cfg.dx_mm
    half = 0.5 * cfg.plate_width_mm
    xs = np.arange(-half + 0.5 * dx, half, dx)
    ys = np.arange(-half + 0.5 * dx, half, dx)

    # Front bumper plate: z in [0, plate_thickness_mm]
    nz1 = max(int(round(cfg.plate_thickness_mm / dx)), 2)
    zs1 = np.linspace(0.5 * dx, cfg.plate_thickness_mm - 0.5 * dx, nz1)
    gx, gy, gz = np.meshgrid(xs, ys, zs1, indexing="ij")
    p1 = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Optional rear witness plate: z in [-rear_gap - rear_thickness, -rear_gap]
    p3 = np.empty((0, 3), dtype=float)
    if cfg.whipple:
        nz3 = max(int(round(cfg.rear_thickness_mm / dx)), 2)
        z_hi = -cfg.rear_gap_mm - 0.5 * dx
        z_lo = -cfg.rear_gap_mm - cfg.rear_thickness_mm + 0.5 * dx
        zs3 = np.linspace(z_lo, z_hi, nz3)
        gx3, gy3, gz3 = np.meshgrid(xs, ys, zs3, indexing="ij")
        p3 = np.column_stack([gx3.ravel(), gy3.ravel(), gz3.ravel()])

    # Spherical projectile above front plate (+z), shifted uprange if oblique
    r = 0.5 * cfg.projectile_diameter_mm
    zc = cfg.plate_thickness_mm + cfg.standoff_mm + r
    theta = np.deg2rad(cfg.angle_deg)
    xc = -(zc - cfg.plate_thickness_mm) * float(np.tan(theta))
    prange = np.arange(-r + 0.5 * dx, r, dx)
    px, py, pz = np.meshgrid(prange, prange, prange, indexing="ij")
    mask = (px**2 + py**2 + pz**2) <= r**2
    p2 = np.column_stack([px[mask] + xc, py[mask], pz[mask] + zc])

    return {"plate1": p1, "proj": p2, "plate3": p3, "dx": dx}


def _mat_law4_block(mat_id: int, mat: PlateMaterialJC) -> str:
    """Radioss /MAT/LAW4 (HYD_JCOOK) + /EOS/GRUNEISEN in kg-mm-ms."""
    # Bulk modulus C1 = rho0 * c0^2 [GPa]
    c1 = mat.rho0 * mat.c0 * mat.c0
    lines = [
        f"/MAT/LAW4/{mat_id}",
        f"{mat.name}",
        "#              RHO_I               RHO_0",
        f"{_f20(mat.rho0)}{_f20(mat.rho0)}",
        "#                  E                  NU",
        f"{_f20(mat.E)}{_f20(mat.nu)}",
        "#                  A                   B                   n           EPS_MAX_P           SIGMA_MAX",
        f"{_f20(mat.A)}{_f20(mat.B)}{_f20(mat.n)}{_f20(0.0)}{_f20(0.0)}",
        "#              P_MIN",
        f"{_f20(mat.P_min)}",
        "#                  C           EPS_DOT_0                   m              T_MELT               T_MAX",
        f"{_f20(mat.C)}{_f20(mat.eps_dot0)}{_f20(mat.m)}{_f20(mat.T_melt)}{_f20(0.0)}",
        "#              RHOCP",
        f"{_f20(mat.rho_cp)}",
        f"/EOS/GRUNEISEN/{mat_id}",
        f"{mat.name}_EOS",
        "#                  C                  S1                  S2                  S3",
        f"{_f20(mat.c0)}{_f20(mat.s1)}{_f20(0.0)}{_f20(0.0)}",
        "#                 Y0                   a                  E0               RHO_0",
        f"{_f20(mat.gamma0)}{_f20(0.0)}{_f20(0.0)}{_f20(mat.rho0)}",
    ]
    return "\n".join(lines) + "\n"


def _prop_sph_block(prop_id: int, title: str, mp: float, h: float) -> str:
    """Radioss /PROP/SPH (TYPE34)."""
    lines = [
        f"/PROP/TYPE34/{prop_id}",
        f"{title}",
        "#                 Mp                  qa                  qb            Alpha_cs   skew_ID",
        f"{_f20(mp)}{_f20(2.0)}{_f20(1.0)}{_f20(0.05)}{_i10(0)}",
        "#    Order                   h             Xi_Stab",
        f"{_i10(0)}{_f20(h)}{_f20(0.0)}",
    ]
    return "\n".join(lines) + "\n"


def write_plate_deck(cfg: OpenRadiossPlateConfig, directory: str) -> dict:
    """Write Starter (`<name>_0000.rad`) and Engine (`<name>_0001.rad`) files."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    geom = _build_sph_geometry(cfg)
    dx = geom["dx"]
    vol = dx**3
    h = 1.25 * dx

    p_mat = cfg.plate_mat()
    j_mat = cfg.proj_mat()
    mp_plate = p_mat.rho0 * vol
    mp_proj = j_mat.rho0 * vol

    p1, p2, p3 = geom["plate1"], geom["proj"], geom["plate3"]
    n1, n2, n3 = len(p1), len(p2), len(p3)

    # Node IDs: 1..n1 (front plate), n1+1..n1+n2 (proj), n1+n2+1.. (rear plate)
    all_pts = np.vstack([p1, p2] + ([p3] if n3 > 0 else []))
    n_tot = len(all_pts)

    # Rim nodes for perimeter clamping on plate(s)
    rim_lim = 0.5 * cfg.plate_width_mm - cfg.clamp_rim_mm
    rim_ids = []
    for idx, (x, y, _z) in enumerate(p1, start=1):
        if abs(x) >= rim_lim or abs(y) >= rim_lim:
            rim_ids.append(idx)
    if n3 > 0:
        for idx, (x, y, _z) in enumerate(p3, start=n1 + n2 + 1):
            if abs(x) >= rim_lim or abs(y) >= rim_lim:
                rim_ids.append(idx)

    theta = np.deg2rad(cfg.angle_deg)
    vx = cfg.velocity_m_s * float(np.sin(theta))
    vz = -cfg.velocity_m_s * float(np.cos(theta))

    starter_path = out / f"{cfg.run_name}_0000.rad"
    engine_path = out / f"{cfg.run_name}_0001.rad"

    with open(starter_path, "w") as fh:
        fh.write("#RADIOSS STARTER\n")
        fh.write("/BEGIN\n")
        fh.write(f"{cfg.run_name}\n")
        fh.write("      2022         0\n")
        fh.write("                  kg                  mm                  ms\n")
        fh.write("                  kg                  mm                  ms\n")
        fh.write("/TITLE\n")
        fh.write(f"HVI SPH Plate {cfg.plate_material} v={cfg.velocity_m_s:.0f} m/s\n")
        fh.write("/SPHGLO\n")
        fh.write("#         Alpha_sort    Maxsph    Lneigh    Nneigh\n")
        fh.write(f"{_f20(0.25)}{_i10(0)}{_i10(120)}{_i10(240)}\n")

        # Materials
        fh.write(_mat_law4_block(1, p_mat))
        if cfg.projectile_material != cfg.plate_material:
            fh.write(_mat_law4_block(2, j_mat))
            proj_mat_id = 2
        else:
            proj_mat_id = 1

        # Properties
        fh.write(_prop_sph_block(1, "SPH_FrontPlate", mp_plate, h))
        fh.write(_prop_sph_block(2, "SPH_Projectile", mp_proj, h))
        if n3 > 0:
            fh.write(_prop_sph_block(3, "SPH_RearPlate", mp_plate, h))

        # Parts
        fh.write("/PART/1\nFront_Plate\n")
        fh.write(f"{_i10(1)}{_i10(1)}\n")
        fh.write("/PART/2\nProjectile\n")
        fh.write(f"{_i10(2)}{_i10(proj_mat_id)}\n")
        if n3 > 0:
            fh.write("/PART/3\nRear_Witness_Plate\n")
            fh.write(f"{_i10(3)}{_i10(1)}\n")

        # Nodes
        fh.write("/NODE\n")
        for nid, (x, y, z) in enumerate(all_pts, start=1):
            fh.write(f"{nid:10d}{x:20.6E}{y:20.6E}{z:20.6E}\n")

        # SPH cells: column 1 = node_ID, column 2 = Flag (0 = inherit Mp from /PROP/TYPE34)
        fh.write("/SPHCEL/1\n")
        for nid in range(1, n1 + 1):
            fh.write(f"{nid:10d}{0:10d}\n")
        fh.write("/SPHCEL/2\n")
        for nid in range(n1 + 1, n1 + n2 + 1):
            fh.write(f"{nid:10d}{0:10d}\n")
        if n3 > 0:
            fh.write("/SPHCEL/3\n")
            for nid in range(n1 + n2 + 1, n_tot + 1):
                fh.write(f"{nid:10d}{0:10d}\n")

        # Node groups & initial velocity / perimeter clamp
        fh.write("/GRNOD/PART/1\nProjectile_Nodes\n")
        fh.write(f"{_i10(2)}\n")
        fh.write("/INIVEL/TRA/1\nProjectile_Velocity\n")
        fh.write(f"{_f20(vx)}{_f20(0.0)}{_f20(vz)}{_i10(1)}\n")

        if rim_ids:
            fh.write("/GRNOD/NODE/2\nClamped_Rim_Nodes\n")
            for k in range(0, len(rim_ids), 10):
                fh.write("".join(f"{nid:10d}" for nid in rim_ids[k:k + 10]) + "\n")
            fh.write("/BCS/1\nPerimeter_Clamp\n")
            fh.write("#  Tra rot   skew_ID  grnod_ID\n")
            fh.write(f"   111 111{_i10(0)}{_i10(2)}\n")

        fh.write("/END\n")

    dt_anim = cfg.t_end_ms / max(cfg.n_frames, 1)
    engine_text = "\n".join([
        "#RADIOSS ENGINE",
        f"/RUN/{cfg.run_name}/1/",
        f"{cfg.t_end_ms:.6E}",
        "/VERS/2022",
        "/PRINT/-200",
        "/ANIM/DT",
        f"0.0  {dt_anim:.6E}",
        "/ANIM/VECT/VEL",
        "/ANIM/ELEM/EPSP",
        "/ANIM/ELEM/ENER",
        "/ANIM/ELEM/P",
        "/ANIM/ELEM/VONM",
        "/END",
        "",
    ])
    engine_path.write_text(engine_text)

    return {
        "starter": str(starter_path),
        "engine": str(engine_path),
        "n_particles": n_tot,
        "n_front_plate": n1,
        "n_projectile": n2,
        "n_rear_plate": n3,
        "dx_mm": dx,
    }


def find_opencourant() -> Path | None:
    """Locate an OpenCourant / OpenRadioss installation containing exec/."""
    for env_var in ("OPENCOURANT_PATH", "OPENRADIOSS_PATH"):
        val = os.environ.get(env_var)
        if val:
            p = Path(val)
            if (p / "exec" / "starter_linux64_gf").is_file():
                return p
            if (p / "OpenCourant" / "exec" / "starter_linux64_gf").is_file():
                return p / "OpenCourant"
    for cand in (
        Path.home() / "src" / "OpenCourant" / "OpenCourant",
        Path.home() / "src" / "OpenCourant",
        Path.home() / "src" / "OpenRadioss",
    ):
        if (cand / "exec" / "starter_linux64_gf").is_file():
            return cand
    return None


def run_opencourant_plate(directory: str, run_name: str = "plate_hvi",
                          threads: int = 16,
                          opencourant_root: str | None = None) -> dict:
    """Run Starter, SMP Engine, and convert all animation frames to VTK."""
    root = Path(opencourant_root) if opencourant_root else find_opencourant()
    if root is None:
        raise FileNotFoundError(
            "OpenCourant/OpenRadioss not found. Set OPENCOURANT_PATH to the "
            "directory containing exec/starter_linux64_gf.")
    exec_dir = root / "exec"
    env = os.environ.copy()
    env["OPENCOURANT_PATH"] = str(root)
    env["RAD_CFG_PATH"] = str(root / "hm_cfg_files")
    env["OMP_NUM_THREADS"] = str(threads)
    extra_lib = f"{root}/extlib/hm_reader/linux64:{root}/extlib/h3d/lib/linux64"
    env["LD_LIBRARY_PATH"] = (
        f"{extra_lib}:{env['LD_LIBRARY_PATH']}"
        if env.get("LD_LIBRARY_PATH") else extra_lib
    )

    work = Path(directory).resolve()
    subprocess.run(
        [str(exec_dir / "starter_linux64_gf"), "-i", f"{run_name}_0000.rad",
         "-nt", str(threads)],
        cwd=work, env=env, check=True,
    )
    subprocess.run(
        [str(exec_dir / "engine_linux64_gf"), "-i", f"{run_name}_0001.rad",
         "-nt", str(threads)],
        cwd=work, env=env, check=True,
    )

    # Convert every animation file (<run_name>A001, A002, ...) to VTK
    vtk_dir = work / "vtk"
    vtk_dir.mkdir(exist_ok=True)
    anim_files = sorted(work.glob(f"{run_name}A[0-9][0-9][0-9]*"))
    vtk_files = []
    conv = exec_dir / "anim_to_vtk_linux64_gf"
    for af in anim_files:
        out_vtk = vtk_dir / f"{af.name}.vtk"
        with open(out_vtk, "wb") as out_fh:
            subprocess.run([str(conv), str(af)], cwd=work, env=env,
                           stdout=out_fh, check=True)
        vtk_files.append(str(out_vtk))
    return {"anim_count": len(anim_files), "vtk_dir": str(vtk_dir), "vtk_files": vtk_files}


_OC_COLOUR_STYLES = {
    "SPHELEM_Specific_Energy": ("Black-Body Radiation", "Specific Energy [kJ/kg]", False),
    "SPHELEM_Plastic_Strain": ("Turbo", "Plastic Strain", False),
    "SPHELEM_Von_Mises": ("Black-Body Radiation", "Von Mises Stress [GPa]", False),
    "SPHELEM_Pressure": ("Cool to Warm", "Pressure [GPa]", False),
    "Velocity": ("Plasma (matplotlib)", "Speed [m/s]", False),
    "PART_ID": ("Turbo", "Part ID", False),
}


def write_opencourant_scene_script(
    vtk_dir: str,
    out_path: str,
    dx_mm: float = 0.75,
    colour_by: str = "SPHELEM_Specific_Energy",
    movie_path: str | None = None,
    resolution: tuple[int, int] = (1920, 1080),
    caption: str = "OpenCourant SPH  |  Johnson-Cook + Mie-Grueneisen",
) -> str:
    """Write a Fraunhofer-EMI side-on ParaView script for OpenCourant SPH .vtk frames.

    Places the thin plate vertically down the centre of a pure jet-black 16:9
    frame (front ejecta spraying left, rear perforation debris cloud exploding
    right) using ``LegacyVTKReader`` + ``CellDatatoPointData`` + spherical
    ``Point Gaussian`` particles.
    """
    preset_name, bar_title, _ = _OC_COLOUR_STYLES.get(
        colour_by, ("Black-Body Radiation", colour_by, False)
    )
    here = os.path.dirname(os.path.abspath(out_path)) or "."
    vtk_rel = os.path.relpath(vtk_dir, here)
    frames_dir = os.path.splitext(os.path.basename(movie_path or "sph_plate.mp4"))[0] + "_frames"
    radius = 0.62 * float(dx_mm)

    movie_code = ""
    if movie_path:
        movie_rel = os.path.relpath(movie_path, here)
        movie_code = f'''
OUT_DIR = os.path.join(HERE, {frames_dir!r})
os.makedirs(OUT_DIR, exist_ok=True)
for idx, t in enumerate(times):
    scene.AnimationTime = t
    Render()
    SaveScreenshot(os.path.join(OUT_DIR, "frame.%04d.png" % idx), view,
                   ImageResolution=[{resolution[0]}, {resolution[1]}])
print("rendered %d PNG frames to %s (encode to %s with ffmpeg)" % (len(times), OUT_DIR, {movie_rel!r}))
'''

    script = f'''#!/usr/bin/env pvpython
"""Fraunhofer-EMI style side-on SPH perforation render for OpenCourant .vtk output."""
import glob
import os
import sys

from paraview.simple import *  # noqa: F401,F403

HERE = os.path.dirname(os.path.abspath(__file__))
VTK_DIR = os.path.join(HERE, {vtk_rel!r}) if not os.path.isabs({vtk_rel!r}) else {vtk_rel!r}
vtk_files = sorted(glob.glob(os.path.join(VTK_DIR, "*.vtk")))
if not vtk_files:
    sys.exit("no .vtk files found in %s" % VTK_DIR)

paraview.simple._DisableFirstRenderCameraReset()

raw = LegacyVTKReader(registrationName="sph_raw", FileNames=vtk_files)
raw.UpdatePipeline()
pts = CellDatatoPointData(registrationName="sph_pts", Input=raw)
pts.UpdatePipeline()

scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
times = list(raw.TimestepValues) if raw.TimestepValues else list(range(len(vtk_files)))

view = GetActiveViewOrCreate("RenderView")
view.ViewSize = [{resolution[0]}, {resolution[1]}]
view.Background = [0.0, 0.0, 0.0]
view.UseColorPaletteForBackground = 0
view.OrientationAxesVisibility = 0

disp = Show(pts, view, "UnstructuredGridRepresentation")
disp.Representation = "Point Gaussian"
disp.GaussianRadius = {radius:.5f}
disp.ShaderPreset = "Sphere"

COLOUR_BY = {colour_by!r}
pinfo = pts.GetPointDataInformation()
avail = [pinfo.GetArray(i).GetName() for i in range(pinfo.GetNumberOfArrays())]
if COLOUR_BY not in avail and avail:
    print("warning: %r not in %s; falling back to %r" % (COLOUR_BY, avail, avail[0]))
    COLOUR_BY = avail[0]

if COLOUR_BY == "Velocity":
    ColorBy(disp, ("POINTS", "Velocity", "Magnitude"))
else:
    ColorBy(disp, ("POINTS", COLOUR_BY))

# Compute robust color range at ~75% through perforation so debris stays vibrant
scene.AnimationTime = times[int(0.75 * (len(times) - 1))]
pts.UpdatePipeline()
arr = pts.GetPointDataInformation().GetArray(COLOUR_BY)
lut = GetColorTransferFunction(COLOUR_BY)
for _preset in ({preset_name!r}, "Black-Body Radiation", "Plasma (matplotlib)", "Turbo", "Cool to Warm"):
    try:
        if lut.ApplyPreset(_preset, True):
            break
    except RuntimeError:
        continue
if arr is not None:
    lo, hi = arr.GetRange(-1 if COLOUR_BY == "Velocity" else 0)
    if hi <= lo:
        hi = lo + 1.0
    if COLOUR_BY == "SPHELEM_Specific_Energy":
        lut.RescaleTransferFunction(0.0, max(hi * 0.65, 1e-3))
    elif COLOUR_BY == "SPHELEM_Plastic_Strain":
        lut.RescaleTransferFunction(0.0, min(max(hi * 0.8, 0.2), 2.5))
    else:
        lut.RescaleTransferFunction(lo, hi)

disp.SetScalarBarVisibility(view, 1)
bar = GetScalarBar(lut, view)
bar.Title = {bar_title!r}
bar.ComponentTitle = ""
bar.TitleFontSize = 18
bar.LabelFontSize = 14
bar.TitleColor = [1.0, 1.0, 1.0]
bar.LabelColor = [1.0, 1.0, 1.0]

note = Text(registrationName="caption")
note.Text = {caption!r}
noted = Show(note, view, "TextSourceRepresentation")
noted.FontSize = 16
noted.Color = [0.80, 0.82, 0.88]
noted.WindowLocation = "Lower Left Corner"

# Fraunhofer side-on vertical-plate telephoto camera (high-speed framing look):
# measure final bounds so full plate height, front ejecta (+z left), and rear
# perforation debris cloud (-z right) fit with generous jet-black margin.
scene.AnimationTime = times[-1]
pts.UpdatePipeline()
b = pts.GetDataInformation().GetBounds()
cx, cy, cz = 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])
reach = max(b[1] - b[0], b[3] - b[2], b[5] - b[4], 1.0)
view.CameraViewAngle = 25.0
view.CameraFocalPoint = [cx, cy, cz]
view.CameraPosition = [cx, cy - 2.60 * reach, cz]
view.CameraViewUp = [1.0, 0.0, 0.0]
ResetCamera()
view.CameraFocalPoint = [cx, cy, cz]
view.CameraPosition = [cx, cy - 2.60 * reach, cz]
try:
    view.ResetCameraClippingRange()
except AttributeError:
    pass

scene.AnimationTime = times[0]
Render()
{movie_code}
print("done.")
'''
    os.makedirs(here, exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(script)
    os.chmod(out_path, 0o755)
    return script


__all__ = [
    "PlateMaterialJC",
    "JC_MATERIALS",
    "OpenRadiossPlateConfig",
    "write_plate_deck",
    "find_opencourant",
    "run_opencourant_plate",
    "write_opencourant_scene_script",
]
