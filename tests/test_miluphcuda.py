"""Tests for the miluphcuda CUDA SPH Stage 1 bridge (sph branch)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hvi_emp.solvers.miluphcuda_stage1 import (
    MiluphCUDAConfig,
    generate_initial_particles,
    load_miluphcuda_ascii,
    postprocess_sph_frame,
    write_material_cfg,
    write_problem_directory,
)


def test_miluphcuda_material_cfg_uses_verified_tillotson_al():
    cfg = MiluphCUDAConfig(projectile="Al", target="Al", velocity=30e3, angle_deg=30.0)
    text = write_material_cfg(cfg)
    assert "type = 2;" in text
    assert "till_rho_0 = 2.700000e+03;" in text
    assert "till_A = 7.520000e+10;" in text
    assert "yield_stress =" in text


def test_miluphcuda_rejects_unverified_tillotson_material():
    cfg = MiluphCUDAConfig(projectile="W", target="Al")
    with pytest.raises(KeyError, match="Tillotson"):
        write_material_cfg(cfg)


def test_miluphcuda_oblique_particles_geometry_and_velocity():
    cfg = MiluphCUDAConfig(
        projectile="Al", target="Al", diameter=1e-4, velocity=30e3,
        angle_deg=30.0, dim=2, particles_per_radius=6,
        target_width_radii=10.0, target_depth_radii=5.0,
    )
    parts = generate_initial_particles(cfg)
    assert parts["n_projectile"] > 50
    assert parts["n_target"] > 500
    assert parts["n_total"] == parts["n_projectile"] + parts["n_target"]

    # Target strictly at y <= 0; projectile strictly at y > 0 (no overlap)
    t_mask = parts["mat_id"] == 0
    p_mask = parts["mat_id"] == 1
    assert np.all(parts["pos"][t_mask, 1] <= 0.0)
    assert np.all(parts["pos"][p_mask, 1] > 0.0)

    # Projectile velocity tilted at 30 deg from downward normal
    vx = parts["vel"][p_mask, 0]
    vy = parts["vel"][p_mask, 1]
    assert np.allclose(vx, 30e3 * np.sin(np.deg2rad(30.0)))
    assert np.allclose(vy, -30e3 * np.cos(np.deg2rad(30.0)))

    # Projectile starts uprange (x < 0) so trajectory strikes (0, 0)
    assert float(parts["pos"][p_mask, 0].mean()) < 0.0


def test_miluphcuda_write_problem_directory(tmp_path):
    cfg = MiluphCUDAConfig(
        projectile="Al", target="Al", diameter=1e-4, velocity=30e3,
        angle_deg=30.0, dim=2, particles_per_radius=5,
        target_width_radii=8.0, target_depth_radii=4.0,
    )
    res = write_problem_directory(cfg, str(tmp_path / "sph_al30"))
    for name in ("material.cfg", "impact.0000", "run.sh", "README.txt"):
        p = Path(res["paths"][name])
        assert p.is_file() and p.stat().st_size > 0, name
    # Verify exact miluphcuda 2D SOLID ASCII column layout (13 cols: x y vx vy m rho e h mat_id S[4])
    arr = np.loadtxt(res["paths"]["impact.0000"])
    assert arr.shape == (res["particles"]["n_total"], 13)
    assert set(arr[:, 8].astype(int).tolist()) == {0, 1}
    assert "-Q 1.00e-04" in Path(res["paths"]["run.sh"]).read_text()


def test_miluphcuda_load_ascii(tmp_path):
    # Synthetic 2D output line: x y vx vy m rho e h noi mat_id p local_strain S[4]
    row = [1e-5, 2e-5, 1.5e4, 2.5e4, 1e-12, 10.0, 4e7, 5e-6, 28, 1, 1e7, 0.1, 0, 0, 0, 0]
    p = tmp_path / "impact.0001"
    p.write_text(" ".join(str(x) for x in row) + "\n")
    snap = load_miluphcuda_ascii(str(p), dim=2)
    assert snap["pos"].shape == (1, 2)
    assert np.isclose(snap["rho"][0], 10.0)
    assert np.isclose(snap["e_int"][0], 4e7)
    assert snap["noi"][0] == 28 and snap["mat_id"][0] == 1


def test_miluphcuda_postprocess_infers_plasma_and_writes_vtp(tmp_path):
    # Synthetic expanding hot Al plume above y = 0 + cold solid target below
    pos = np.array([
        [0.0, -1e-5],
        [1e-5, 2e-5],
        [2e-5, 4e-5],
    ])
    vel = np.array([
        [0.0, 0.0],
        [1.5e4, 2.5e4],
        [1.2e4, 2.0e4],
    ])
    rho = np.array([2700.0, 10.0, 1.0])
    mass = np.array([1e-12, 1e-12, 1e-12])
    # Cold solid vs ~30 MJ/kg shock-heated Al vapor/plasma
    e_int = np.array([1e4, 4.0e7, 6.0e7])

    vtp = tmp_path / "sph_frame.vtp"
    out = postprocess_sph_frame(pos, vel, mass, rho, e_int,
                                material="Al", vtp_path=str(vtp))
    assert out["n_plume"] == 2
    assert out["T_eV_max"] > 0.5
    assert out["Zbar_mean"] > 0.0
    assert out["total_charge_C"] > 0.0
    assert vtp.is_file() and vtp.stat().st_size > 100


def test_miluphcuda_postprocess_conserves_energy():
    """E_sub + u(n, T) must give back e_int.

    Regression: a two-pass estimate ignored ionisation energy and credited
    half the sublimation energy to the gas, so Al at 15 MJ/kg and 10 kg/m3
    came out at 1.66 eV and Zbar 0.46 instead of 0.52 eV and 0.005.
    """
    from hvi_emp.constants import EV, K_B
    from hvi_emp.ionization import get_table
    from hvi_emp.materials import get_material
    al = get_material("Al")
    table = get_table(al)
    rho = np.array([10.0, 1.0, 100.0, 0.01, 10.0])
    e_int = np.array([1.5e7, 6.0e7, 3.0e8, 5.0e7, 1.0e8])
    pos = np.column_stack([np.zeros(5), np.ones(5)])
    out = postprocess_sph_frame(pos, np.zeros((5, 2)), np.ones(5), rho, e_int)
    T_K = out["T_eV"] * EV / K_B
    back = [al.E_sublimation + table.u(r / al.m_atom, T) / al.m_atom
            for r, T in zip(rho, T_K)]
    assert np.allclose(back, e_int, rtol=1e-6)
    # vectorised inversion agrees with the scalar one
    ref = [table.temperature(r / al.m_atom, (e - al.E_sublimation) * al.m_atom)
           for r, e in zip(rho, e_int)]
    assert np.allclose(T_K, ref, rtol=1e-9)


def test_miluphcuda_temperature_is_monotone_in_energy():
    from hvi_emp.constants import EV, K_B
    from hvi_emp.materials import get_material
    al = get_material("Al")
    e_int = np.linspace(1e4, 1e8, 400)
    n = len(e_int)
    out = postprocess_sph_frame(np.ones((n, 2)), np.zeros((n, 2)), np.ones(n),
                                np.full(n, 10.0), e_int)
    assert np.all(np.diff(out["T_eV"]) >= -1e-12)
    cold = e_int <= al.E_sublimation
    assert out["T_eV"][cold].max() <= al.T_vap * K_B / EV * (1 + 1e-12)
