"""Stage 1 on miluphcuda: GPU-native CUDA SPH for hypervelocity impacts.

`miluphcuda` (Schaefer et al., A&A 590, A19, 2016;
https://github.com/christophmschaefer/miluphcuda) is an open-source 2D/3D
CUDA Smoothed Particle Hydrodynamics (SPH) code built for hypervelocity
impacts and planetary collisions on NVIDIA GPUs.

Why miluphcuda alongside M2C for Stage 1
----------------------------------------
* **True vacuum free boundary.** Eulerian grid hydrocodes (M2C) require an
  artificial ambient gas floor (e.g. 100 Pa) because finite-volume solvers
  cannot evolve a 1e12 solid-to-vacuum jump. SPH particles expand freely into
  zero-density vacuum, matching Fletcher, Close & Mathias (Phys. Plasmas 22,
  093504, 2015).
* **Natural 3D oblique cratering & solid strength.** Tracks elastic-plastic
  deviatoric stress (Jaumann rate + von Mises yield) and oblique specular
  ejecta plumes without massive empty vacuum grid padding.
* **Native Tillotson EOS in SI units.** Uses the exact verified Tillotson
  constant sets from `hvi_emp.solvers.m2c_stage1.TILLOTSON`.

What miluphcuda does *not* include natively
-------------------------------------------
* **Non-ideal Saha ionisation** (Griem continuum lowering) and **MHD** are
  not built into upstream `miluphcuda`. `postprocess_sph_frame()` applies
  `hvi_emp`'s non-ideal Saha tables per particle (consistent with Fletcher
  2015 Sec. II.A.2, where ionisation is evaluated locally per particle) and
  exports ParaView `.vtp` plus summary metrics for handoff into Stage 2
  Idefix MHD (`fig6_halfspace`) and Stage 3 PIConGPU / WarpX.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..constants import E_CHARGE, EV, K_B
from ..ionization import get_table, plasma_frequency
from ..materials import Material, get_material
from ..viz.vti import write_vtp
from .m2c_stage1 import TILLOTSON, TillotsonParams

# Default elastic-plastic mechanical constants [Pa] for common aerospace metals
# (Steinberg 1996, LLNL UCRL-MA-106439).
SOLID_STRENGTH_PA = {
    "Al": {"shear_modulus": 27.6e9, "yield_stress": 0.29e9},
    "Fe": {"shear_modulus": 77.5e9, "yield_stress": 0.68e9},
    "Cu": {"shear_modulus": 47.7e9, "yield_stress": 0.12e9},
    "W":  {"shear_modulus": 160.0e9, "yield_stress": 2.20e9},
}


@dataclass
class MiluphCUDAConfig:
    """Hypervelocity impact problem for miluphcuda, in SI units throughout.

    Parameters
    ----------
    projectile, target : Material or str
        Must have verified Tillotson constants in ``m2c_stage1.TILLOTSON``.
    diameter : float
        Projectile diameter [m]. Default 100 um (micro-meteoroid / Fletcher).
    velocity : float
        Impact speed [m/s]. Default 30 km/s (Fletcher Fig. 6).
    angle_deg : float
        Incidence angle measured from target surface normal [deg].
        0 = normal impact, 30 = Fletcher Fig. 6 oblique Al->Al.
    dim : int
        2 (2D plane-strain cross-section, fast) or 3 (full 3D).
    particles_per_radius : int
        Initial SPH particles across one projectile radius.
    target_width_radii, target_depth_radii : float
        Target slab dimensions in units of projectile radius.
    t_end : float, optional
        Stop time [s]. Default is ``15 * diameter / velocity``.
    n_outputs : int
        Number of output snapshots.
    """
    projectile: Material | str = "Al"
    target: Material | str = "Al"
    diameter: float = 1.0e-4
    velocity: float = 30.0e3
    angle_deg: float = 30.0
    dim: int = 2
    particles_per_radius: int = 12
    target_width_radii: float = 20.0
    target_depth_radii: float = 10.0
    t_end: float | None = None
    n_outputs: int = 60
    artificial_alpha: float = 1.0
    artificial_beta: float = 2.0
    rk_precision: float = 1.0e-4
    gpu_arch: str = "sm_120"
    notes: list = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.projectile, str):
            self.projectile = get_material(self.projectile)
        if isinstance(self.target, str):
            self.target = get_material(self.target)
        if self.dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {self.dim}")
        if not (0.0 <= self.angle_deg < 80.0):
            raise ValueError(f"angle_deg must lie in [0, 80), got {self.angle_deg}")
        if self.diameter <= 0 or self.velocity <= 0:
            raise ValueError("diameter and velocity must be positive")
        if self.particles_per_radius < 2:
            raise ValueError("particles_per_radius must be >= 2")
        if self.t_end is None:
            self.t_end = 15.0 * self.diameter / self.velocity

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def spacing(self) -> float:
        """Initial inter-particle spacing dx [m]."""
        return self.radius / float(self.particles_per_radius)

    @property
    def smoothing_length(self) -> float:
        """Initial SPH smoothing length h = 1.3 * dx [m]."""
        return 1.3 * self.spacing

    def tillotson_for(self, mat: Material) -> TillotsonParams:
        for key, params in TILLOTSON.items():
            if key.lower() == mat.name.lower():
                return params
        raise KeyError(
            f"No verified Tillotson constants for {mat.name!r} in "
            f"m2c_stage1.TILLOTSON (available: {sorted(TILLOTSON)}). "
            "Register one with register_tillotson() before generating a deck."
        )

    def estimate_particles(self) -> dict:
        dx = self.spacing
        R = self.radius
        if self.dim == 2:
            n_proj = int(np.pi * (R / dx) ** 2)
            n_targ = int((self.target_width_radii * R / dx)
                         * (self.target_depth_radii * R / dx))
        else:
            n_proj = int((4.0 / 3.0) * np.pi * (R / dx) ** 3)
            n_targ = int((self.target_width_radii * R / dx) ** 2
                         * (self.target_depth_radii * R / dx))
        return {"projectile": n_proj, "target": n_targ, "total": n_proj + n_targ,
                "dx_m": dx, "h_m": self.smoothing_length}


def _material_block(mat_id: int, mat: Material, til: TillotsonParams,
                    cfg: MiluphCUDAConfig) -> str:
    strength = SOLID_STRENGTH_PA.get(
        mat.name, {"shear_modulus": 30.0e9, "yield_stress": 0.3e9}
    )
    return f"""    {{
        ID = {mat_id};
        name = "{mat.name}";
        # Verified Tillotson EOS ({til.source})
        sml = {cfg.smoothing_length:.6e};
        interactions = 30;
        artificial_viscosity = {{ alpha = {cfg.artificial_alpha:.3g}; beta = {cfg.artificial_beta:.3g}; }};
        eos = {{
            type = 2;   # Tillotson EOS in miluphcuda (SI units)
            shear_modulus = {strength['shear_modulus']:.6e};
            bulk_modulus = {til.A:.6e};
            yield_stress = {strength['yield_stress']:.6e};
            till_rho_0 = {til.rho0:.6e};
            till_A = {til.A:.6e};
            till_B = {til.B:.6e};
            till_E_0 = {til.E0:.6e};
            till_E_iv = {til.E_iv:.6e};
            till_E_cv = {til.E_cv:.6e};
            till_a = {til.a:.6g};
            till_b = {til.b:.6g};
            till_alpha = {til.alpha:.6g};
            till_beta = {til.beta:.6g};
            rho_limit = 0.0;
        }};
    }}"""


def write_material_cfg(cfg: MiluphCUDAConfig, path: str | None = None) -> str:
    """Write miluphcuda's libconfig ``material.cfg`` in SI units."""
    til_t = cfg.tillotson_for(cfg.target)
    til_p = cfg.tillotson_for(cfg.projectile)
    blocks = [_material_block(0, cfg.target, til_t, cfg)]
    if cfg.projectile.name.lower() != cfg.target.name.lower():
        blocks.append(_material_block(1, cfg.projectile, til_p, cfg))
    else:
        # Keep material ID 1 distinct so projectile & target particles can be
        # tracked separately in post-processing, with identical EOS parameters.
        blocks.append(_material_block(1, cfg.projectile, til_p, cfg))

    text = (
        "# Generated by hvi_emp.solvers.miluphcuda_stage1\n"
        "# Units: SI (m, kg, s, Pa, J/kg)\n"
        "materials = (\n"
        + ",\n".join(blocks)
        + "\n);\n"
    )
    if path:
        with open(path, "w") as fh:
            fh.write(text)
    return text


def generate_initial_particles(cfg: MiluphCUDAConfig,
                               path: str | None = None) -> dict:
    """Generate target slab (y <= 0) + oblique projectile (y > 0) SPH particles.

    Target surface sits at y = 0 with solid target occupying y in [-depth, 0]
    and vacuum above y > 0. The projectile starts at a 0.5*R standoff above
    the surface, shifted uprange so its velocity vector
    ``v = (v*sin(theta), -v*cos(theta), 0)`` strikes the origin ``(0, 0)``.

    Columns written in ``miluphcuda`` ASCII input format (``SOLID=1``,
    ``INTEGRATE_DENSITY=1``, ``INTEGRATE_ENERGY=1``,
    ``READ_INITIAL_SML_FROM_PARTICLE_FILE=1``, verified against ``src/io.cu``):
      2D (13 cols): ``x y vx vy mass rho e sml mat_id Sxx Sxy Syx Syy``
      3D (20 cols): ``x y z vx vy vz mass rho e sml mat_id Sxx ... Szz``
    """
    dx = cfg.spacing
    h = cfg.smoothing_length
    R = cfg.radius
    theta = np.deg2rad(cfg.angle_deg)

    # Target slab (mat_id = 0): x in [-0.4*W, 0.6*W] (extra downrange room)
    x_lo = -0.4 * cfg.target_width_radii * R
    x_hi = 0.6 * cfg.target_width_radii * R
    y_lo = -cfg.target_depth_radii * R
    y_hi = -0.5 * dx
    xs = np.arange(x_lo, x_hi + 0.5 * dx, dx)
    ys = np.arange(y_lo, y_hi + 0.25 * dx, dx)

    if cfg.dim == 2:
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        t_pos = np.column_stack([XX.ravel(), YY.ravel()])
        cell_vol = dx * dx
    else:
        z_half = 0.4 * cfg.target_width_radii * R
        zs = np.arange(-z_half, z_half + 0.5 * dx, dx)
        XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
        t_pos = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])
        cell_vol = dx * dx * dx

    n_t = t_pos.shape[0]
    t_vel = np.zeros_like(t_pos)
    t_rho = np.full(n_t, cfg.target.rho0, dtype=np.float64)
    t_mass = t_rho * cell_vol
    t_e = np.full(n_t, 1.0e4, dtype=np.float64)   # ~300 K cold solid internal energy
    t_mat = np.zeros(n_t, dtype=np.int32)

    # Projectile sphere/disk (mat_id = 1) aimed at (0, 0) along angle_deg
    standoff = 0.5 * R
    yc = R + standoff
    xc = -yc * float(np.tan(theta))
    p_grid = np.arange(-R, R + 0.5 * dx, dx)
    if cfg.dim == 2:
        PX, PY = np.meshgrid(p_grid, p_grid, indexing="ij")
        mask = (PX * PX + PY * PY) <= R * R
        p_pos = np.column_stack([xc + PX[mask], yc + PY[mask]])
    else:
        PX, PY, PZ = np.meshgrid(p_grid, p_grid, p_grid, indexing="ij")
        mask = (PX * PX + PY * PY + PZ * PZ) <= R * R
        p_pos = np.column_stack([xc + PX[mask], yc + PY[mask], PZ[mask]])

    n_p = p_pos.shape[0]
    p_vel = np.zeros_like(p_pos)
    p_vel[:, 0] = cfg.velocity * float(np.sin(theta))
    p_vel[:, 1] = -cfg.velocity * float(np.cos(theta))
    p_rho = np.full(n_p, cfg.projectile.rho0, dtype=np.float64)
    p_mass = p_rho * cell_vol
    p_e = np.full(n_p, 1.0e4, dtype=np.float64)
    p_mat = np.ones(n_p, dtype=np.int32)

    pos = np.vstack([t_pos, p_pos])
    vel = np.vstack([t_vel, p_vel])
    mass = np.concatenate([t_mass, p_mass])
    rho = np.concatenate([t_rho, p_rho])
    e_int = np.concatenate([t_e, p_e])
    mat_id = np.concatenate([t_mat, p_mat])
    sml = np.full(pos.shape[0], h, dtype=np.float64)

    if path:
        n_stress = cfg.dim * cfg.dim
        stress_zeros = np.zeros((pos.shape[0], n_stress), dtype=np.float64)
        cols = np.column_stack([pos, vel, mass, rho, e_int, sml, mat_id, stress_zeros])
        fmt = (["%.8e"] * (2 * cfg.dim)
               + ["%.8e", "%.8e", "%.8e", "%.8e", "%d"]
               + ["%.1f"] * n_stress)
        np.savetxt(path, cols, fmt=" ".join(fmt))

    return {
        "n_target": n_t,
        "n_projectile": n_p,
        "n_total": pos.shape[0],
        "projectile_mass_kg": float(p_mass.sum()),
        "pos": pos,
        "vel": vel,
        "mass": mass,
        "rho": rho,
        "e_int": e_int,
        "mat_id": mat_id,
        "sml": sml,
    }


def write_problem_directory(cfg: MiluphCUDAConfig, directory: str) -> dict:
    """Write a complete runnable miluphcuda problem directory."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    mat_cfg = d / "material.cfg"
    init_file = d / "impact.0000"
    run_sh = d / "run.sh"
    readme = d / "README.txt"

    write_material_cfg(cfg, str(mat_cfg))
    parts = generate_initial_particles(cfg, str(init_file))
    dt_out = cfg.t_end / max(cfg.n_outputs, 1)

    run_script = f"""#!/usr/bin/env bash
set -euo pipefail
MILUPH="${{MILUPHCUDA_BIN:-$HOME/src/miluphcuda/miluphcuda}}"
if [[ ! -x "$MILUPH" && -x "$HOME/src/miluphcuda/build/miluphcuda" ]]; then
    MILUPH="$HOME/src/miluphcuda/build/miluphcuda"
fi
if [[ ! -x "$MILUPH" ]]; then
    echo "miluphcuda binary not found at $MILUPH (run scripts/install_miluphcuda.sh)" >&2
    exit 1
fi
"$MILUPH" -v -I rk2_adaptive -Q {cfg.rk_precision:.2e} -n {cfg.n_outputs} -t {dt_out:.6e} \\
    -f impact.0000 -m material.cfg
"""
    run_sh.write_text(run_script)
    os.chmod(run_sh, 0o755)

    readme.write_text(
        f"miluphcuda CUDA SPH hypervelocity impact deck\n"
        f"=============================================\n"
        f"Projectile : {cfg.projectile.name}, D = {cfg.diameter*1e6:.1f} um, "
        f"v = {cfg.velocity/1e3:.1f} km/s, angle = {cfg.angle_deg:.1f} deg\n"
        f"Target     : {cfg.target.name} (y <= 0; true vacuum y > 0)\n"
        f"Particles  : {parts['n_total']:,} ({parts['n_projectile']:,} proj + "
        f"{parts['n_target']:,} target), dim = {cfg.dim}D, dx = {cfg.spacing*1e6:.2f} um\n"
        f"Time       : t_end = {cfg.t_end*1e9:.2f} ns ({cfg.n_outputs} snapshots)\n"
        f"GPU target : {cfg.gpu_arch}\n\n"
        f"Run:\n  cd {d.resolve()} && ./run.sh\n"
    )
    return {
        "paths": {
            "material.cfg": str(mat_cfg),
            "impact.0000": str(init_file),
            "run.sh": str(run_sh),
            "README.txt": str(readme),
        },
        "particles": {k: parts[k] for k in ("n_target", "n_projectile", "n_total", "projectile_mass_kg")},
    }


def _saha_temperature(table, n_heavy: np.ndarray, u_atom: np.ndarray,
                      chunk: int = 20000) -> np.ndarray:
    """Vectorised `IonisationTable.temperature` for arrays of particles [K].

    Clamps to the table's temperature range at both ends.
    """
    logn, logT, grid = table.logn, table.logT, table.log_u_grid
    ln = np.clip(np.log10(n_heavy), logn[0], logn[-1])
    i = np.clip(np.searchsorted(logn, ln, side="right") - 1, 0, len(logn) - 2)
    w = (ln - logn[i]) / (logn[i + 1] - logn[i])
    out = np.empty(len(ln))
    for a in range(0, len(ln), chunk):
        s = slice(a, a + chunk)
        ii, ww = i[s], w[s, None]
        col = (1.0 - ww) * grid[ii] + ww * grid[ii + 1]
        lu = np.clip(np.log(u_atom[s]), col[:, 0], col[:, -1])
        j = np.clip((col <= lu[:, None]).sum(axis=1) - 1, 0, len(logT) - 2)
        row = np.arange(len(lu))
        f = (lu - col[row, j]) / (col[row, j + 1] - col[row, j])
        out[s] = 10.0 ** (logT[j] + f * (logT[j + 1] - logT[j]))
    return out


def postprocess_sph_frame(pos: np.ndarray, vel: np.ndarray, mass: np.ndarray,
                          rho: np.ndarray, e_int: np.ndarray,
                          material: Material | str = "Al",
                          surface_y: float = 0.0,
                          vtp_path: str | None = None) -> dict:
    """Infer non-ideal Saha plasma state per SPH particle and optionally write VTP.

    Uses `hvi_emp`'s non-ideal Saha table (Griem/Ebeling continuum lowering)
    applied locally to each SPH particle's density ``rho`` and internal energy
    ``e_int``. Temperature is found by inverting the table's u(n, T), so
    ``E_sublimation + u(n, T) / m_atom`` returns ``e_int`` for every particle
    above the boiling point, ionisation energy included.
    """
    mat = get_material(material) if isinstance(material, str) else material
    table = get_table(mat)

    rho = np.asarray(rho, dtype=np.float64)
    e_int = np.asarray(e_int, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    vel = np.asarray(vel, dtype=np.float64)

    n_heavy = np.maximum(rho / mat.m_atom, 1.0)
    # Energy above free atoms is shared between translation, excitation and
    # ionisation by the Saha table. Between E_sublimation and that of vapour at
    # T_vap the material is two-phase, and stays at T_vap; so does condensed
    # material hot enough to boil.
    T_K = np.minimum(e_int / max(mat.cv_solid, 100.0), mat.T_vap)
    hot = e_int > mat.E_sublimation
    if np.any(hot):
        u_atom = (e_int[hot] - mat.E_sublimation) * mat.m_atom
        T_K[hot] = np.maximum(_saha_temperature(table, n_heavy[hot], u_atom),
                              mat.T_vap)
    T_K = np.maximum(T_K, 1.0)
    Zbar = table.Zbar(n_heavy, T_K)
    T_eV = T_K / (EV / K_B)
    n_e = np.maximum(Zbar * n_heavy, 0.0)

    # Plume mask: material expanding above the target surface (y > surface_y)
    plume = pos[:, 1] > surface_y
    n_plume = int(plume.sum())
    vol = mass / np.maximum(rho, 1e-30)
    total_charge_C = float(np.sum(E_CHARGE * n_e[plume] * vol[plume])) if n_plume else 0.0
    speed = np.linalg.norm(vel, axis=-1)

    if vtp_path is not None:
        pos3 = pos if pos.shape[1] == 3 else np.column_stack([pos, np.zeros(pos.shape[0])])
        write_vtp(
            vtp_path,
            pos3.astype(np.float32),
            {
                "rho": rho.astype(np.float32),
                "T_eV": T_eV.astype(np.float32),
                "Zbar": Zbar.astype(np.float32),
                "n_e": n_e.astype(np.float32),
                "log10_n_e": np.log10(np.maximum(n_e, 1.0)).astype(np.float32),
                "speed": speed.astype(np.float32),
            },
            compress=True,
        )

    return {
        "n_plume": n_plume,
        "total_charge_C": total_charge_C,
        "T_eV_max": float(T_eV[plume].max()) if n_plume else 0.0,
        "T_eV_mean": float(np.average(T_eV[plume], weights=np.maximum(n_e[plume] * vol[plume], 1e-30)))
                     if n_plume and np.any(n_e[plume] > 0) else 0.0,
        "Zbar_mean": float(np.average(Zbar[plume], weights=mass[plume])) if n_plume else 0.0,
        "v_expansion_mean": float(np.average(speed[plume], weights=mass[plume])) if n_plume else 0.0,
        "omega_pe_max": float(plasma_frequency(float(n_e[plume].max()))) if n_plume and n_e[plume].max() > 0 else 0.0,
        "T_eV": T_eV,
        "Zbar": Zbar,
        "n_e": n_e,
    }


def load_miluphcuda_ascii(path: str, dim: int = 2) -> dict:
    """Load a ``miluphcuda`` ASCII output snapshot (``impact.0001`` ...).

    Matches ``write_particles_to_file`` in ``src/io.cu`` for ``SOLID=1``,
    ``INTEGRATE_ENERGY=1``:
      ``x [y [z]] vx [vy [vz]] m rho e h noi materialId p local_strain S...``
    """
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    d = int(dim)
    pos = arr[:, 0:d]
    vel = arr[:, d:2 * d]
    mass = arr[:, 2 * d]
    rho = arr[:, 2 * d + 1]
    e_int = arr[:, 2 * d + 2]
    sml = arr[:, 2 * d + 3]
    noi = arr[:, 2 * d + 4].astype(np.int32)
    mat_id = arr[:, 2 * d + 5].astype(np.int32)
    p = arr[:, 2 * d + 6] if arr.shape[1] > 2 * d + 6 else np.zeros_like(rho)
    return {
        "pos": pos, "vel": vel, "mass": mass, "rho": rho, "e_int": e_int,
        "sml": sml, "noi": noi, "mat_id": mat_id, "pressure": p,
    }


__all__ = [
    "MiluphCUDAConfig",
    "SOLID_STRENGTH_PA",
    "write_material_cfg",
    "generate_initial_particles",
    "write_problem_directory",
    "load_miluphcuda_ascii",
    "postprocess_sph_frame",
]
