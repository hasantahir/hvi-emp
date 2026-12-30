"""Plume-scaling runs for WarpX.

WarpX itself is not needed: what is tested is the physics of the start state,
the scaling of the run plan, and that the analysis recovers a known xi.
"""

import json
import py_compile
import sys
from dataclasses import replace

import numpy as np
import pytest

from hvi_emp import run_scenario
from hvi_emp.constants import E_CHARGE, EPS_0, M_ELECTRON
from hvi_emp.emp import dipole_field, resonant_density
from hvi_emp.ionization import debye_length
from hvi_emp.solvers.warpx_scaling import (
    RUN_SETS, ScalingCase, analyse, case_from_expansion, demodulate,
    expected_gaussian_expansion, fit_power_law, gpu_hours, load_run,
    make_particles, plan, run_set, write_case)

SMALL = ScalingCase("small", N=60, U=0.05, n_particles=200_000)


# --------------------------------------------------------------------------
# start state
# --------------------------------------------------------------------------

def test_plan_reproduces_the_dimensionless_numbers():
    p = plan(SMALL)
    assert p["R_r"] / p["lambda_D"] == pytest.approx(60)
    assert p["v_r"] / p["v_te"] == pytest.approx(0.05)
    assert p["dt"] * p["omega_pe"] == pytest.approx(0.1)
    # lambda_D omega_pe = v_te ties the plasma frequency's units down
    assert p["lambda_D"] * p["omega_pe"] == pytest.approx(p["v_te"], rel=1e-4)
    assert p["n0"] / resonant_density(916e6) == pytest.approx(10)


def test_plume_density_passes_resonance_inside_the_run():
    p = plan(SMALL)
    grow = 1 + p["t_res"] / p["tau_exp"]
    assert grow**-3 * p["n0"] == pytest.approx(resonant_density(916e6))
    assert p["t_res"] < p["t_end"]


def test_no_charge_separation_or_drift_is_imposed():
    p = plan(SMALL)
    q = make_particles(SMALL, p)
    for a in "xyz":
        assert np.array_equal(q[f"electrons_{a}"], q[f"ions_{a}"])
        drift = np.mean(q[f"electrons_u{a}"] - q[f"ions_u{a}"])
        assert abs(drift) < 5 * p["v_te"] / np.sqrt(len(q["w"]))
    assert q["ions_z"].min() >= 0


def test_start_density_and_temperature():
    p = plan(SMALL)
    q = make_particles(SMALL, p)
    s2 = ((q["ions_x"]**2 + q["ions_y"]**2) / p["R_r"]**2
          + q["ions_z"]**2 / p["R_z"]**2)
    core = s2 < 0.3**2
    vol = 2 / 3 * np.pi * 0.3**3 * p["R_r"]**2 * p["R_z"]
    assert core.sum() * p["weight"] / vol == pytest.approx(
        p["n0"] * 0.973, rel=0.05)
    u = q["electrons_ux"] - p["v_r"] / p["R_r"] * q["electrons_x"]
    assert M_ELECTRON * u.var() / E_CHARGE == pytest.approx(SMALL.T_eV,
                                                            rel=0.02)


def test_smooth_start_displacement_is_outward_and_below_a_debye_length():
    c = replace(SMALL, smooth_start=True)
    p, q = plan(c), make_particles(c)
    d = np.stack([q[f"electrons_{a}"] - q[f"ions_{a}"] for a in "xyz"])
    r = np.stack([q[f"ions_{a}"] for a in "xyz"])
    assert np.all(np.sum(d * r, axis=0) >= 0)
    s2 = np.sum(r**2, axis=0) / p["R_r"]**2
    lam = p["lambda_D"] * np.exp(0.25 * s2)
    assert np.all(np.linalg.norm(d, axis=0) <= lam * (1 + 1e-9))


def test_case_from_a_stage2_plume():
    exp = run_scenario("Fe", "W", mass=1e-18, velocity=50e3,
                       expansion_model="2T").expansion
    c = case_from_expansion("w_1fg", exp, target_field=6e3)
    p = plan(c)
    assert 30 < c.N < 120 and 0.02 < c.U < 0.08
    assert p["E0"] == pytest.approx(6e3)
    assert p["v_r"] == pytest.approx(
        exp.v_r[np.argmin(np.abs(np.log(exp.n_e / p["n0"])))])
    assert p["weight"] >= 1.0, "more macroparticles than electrons"


# --------------------------------------------------------------------------
# run sets and files
# --------------------------------------------------------------------------

def test_run_sets_are_the_planned_ones():
    n = {s: len(run_set(s)) for s in RUN_SETS}
    assert n == {"A": 3, "B": 8, "C": 30, "D": 8, "F": 2}
    names = [c.name for s in RUN_SETS for c in run_set(s)]
    assert len(set(names)) == len(names)
    for s in RUN_SETS:
        for c in run_set(s):
            assert gpu_hours(plan(c)) < 24


def test_earlier_start_is_the_same_plume():
    """The 30x and 100x starts must pass through the 10x start state."""
    base, *_ = [c for c in run_set("D") if c.name == "D_smooth_start"]
    b = plan(base)
    for c in run_set("D"):
        if c.name.startswith("D_start_"):
            p = plan(c)
            grow = (c.start_ratio / 10.0) ** (1 / 3)
            assert p["R_r"] * grow == pytest.approx(b["R_r"], rel=1e-6)
            assert p["v_r"] == pytest.approx(b["v_r"], rel=1e-6)


def test_written_case_round_trips_and_compiles(tmp_path):
    d = write_case(SMALL, tmp_path)
    py_compile.compile(str(d / "run.py"), doraise=True)
    doc = json.loads((d / "case.json").read_text())
    assert ScalingCase(**doc["case"]) == SMALL


@pytest.mark.parametrize("kw", [dict(geometry="cube"), dict(U=0.0),
                                dict(geometry="open", bias=1.0),
                                dict(omega_dt=0.5), dict(solver="x")])
def test_bad_cases_are_refused(kw):
    with pytest.raises(ValueError):
        ScalingCase("bad", **kw)


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------

def _synthetic_run(xi_rf, xi_slow, noise=0.0, c=SMALL):
    """A plume that follows the plan exactly, carrying a known dipole."""
    p = plan(c)
    t = np.arange(0.0, p["t_end"], p["diag_period"] * p["dt"])
    g = 1 + t / p["tau_exp"]
    T = c.T_eV * g**-2
    A = 2 * np.pi * p["R_r"] * p["R_z"] * g**2
    unit = EPS_0 * A * T
    dip = unit * (xi_slow + xi_rf * np.cos(2 * np.pi * c.f_Hz * t + 0.3))
    # start-up ringing at the initial plasma frequency must not leak in
    dip = dip + unit * 5.0 * np.cos(p["omega_pe"] * t)
    dip = dip + noise * unit * np.random.default_rng(0).standard_normal(len(t))
    th = {"t": t, "R_r": p["R_r"] * g, "R_z": p["R_z"] * g, "T_i": T,
          "T_e": T, "n_i": p["n0"] / g**3, "n_e": p["n0"] / g**3}
    q = np.full(len(t), 1.0)
    return {"case": c, "plan": p, "t": t, "p": dip, "thermal": th,
            "q_electrons": q, "q_ions": q, "timing": None}


@pytest.mark.parametrize("xi_rf,xi_slow", [(1.0, 1.0), (0.05, 3.0)])
def test_analysis_recovers_a_known_xi_to_one_percent(xi_rf, xi_slow):
    r = analyse(_synthetic_run(xi_rf, xi_slow))
    assert r["xi_rf"] == pytest.approx(xi_rf, rel=0.01)
    assert r["xi_slow"] == pytest.approx(xi_slow, rel=0.01)
    assert r["cooling_exponent"] == pytest.approx(2 / 3, abs=1e-6)


def test_field_is_the_exact_dipole_with_its_image():
    r = analyse(_synthetic_run(1.0, 0.0))
    e = dipole_field(r["p_rf_C_m"], 2 * np.pi * 916e6, 0.30)["E"]
    assert r["E_rf_V_m"] == pytest.approx(2 * e)


def test_xi_matches_the_reduced_models_definition():
    """xi = 1 here must mean closure='debye', xi = 1 there."""
    from hvi_emp.emp import separation_from_shell
    n, T, A = 1.04e16, 0.007, 2 * np.pi * (1e-3)**2
    cs = separation_from_shell(n, T, A, 1e6, 1e-3)
    assert cs.p0 == pytest.approx(EPS_0 * A * T, rel=1e-6)


def test_demodulate_rejects_undersampled_and_short_traces():
    with pytest.raises(ValueError, match="samples"):
        demodulate(np.arange(100) * 1e-9, np.zeros(100), 916e6)
    with pytest.raises(ValueError, match="shorter"):
        demodulate(np.arange(100) * 1e-11, np.zeros(100), 916e6)


def test_exact_expansion_conserves_phase_space_volume():
    s, T = expected_gaussian_expansion(np.linspace(0, 1e-6, 5), 1e-4, 0.01,
                                       1e-28)
    assert np.allclose(s**2 * T, 1e-8 * 0.01)
    assert debye_length(1e16, 0.01) < 1e-4


def test_scan_never_exceeds_the_real_electron_count():
    for c in run_set("C") + run_set("D"):
        assert c.n_particles <= plan(c)["n_real_electrons"]


def test_power_law_fit():
    rows = [{"bias": 0.0, "N": N, "U": U, "xi_rf": 0.4 * N**0.5 * U**-1.0}
            for N in (30, 60, 120) for U in (0.03, 0.05)]
    f = fit_power_law(rows)
    assert (f["C"], f["a_N"], f["b_U"]) == pytest.approx((0.4, 0.5, -1.0))
    with pytest.raises(ValueError):
        fit_power_law(rows[:3])


def test_load_run_reads_warpx_columns(tmp_path):
    d = write_case(SMALL, tmp_path)
    red = d / "diags" / "reducedfiles"
    red.mkdir(parents=True)
    head = "#[0]step() [1]time(s) [2]z_mean(m) [3]charge(C)\n0 0 0 0\n"
    (red / "moments_electrons.txt").write_text(
        head + "5 1e-9 3e-6 -2e-12\n10 2e-9 4e-6 -1e-12\n")
    (red / "moments_ions.txt").write_text(
        head + "5 1e-9 1e-6 2e-12\n10 2e-9 1e-6 2e-12\n")
    np.savetxt(d / "thermal.txt", np.ones((2, 12)))
    r = load_run(d)
    assert r["p"] == pytest.approx([-4e-18, -2e-18])


def test_shots_table_becomes_run_directories(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / "scripts" / "warpx_scaling.py"
    spec = importlib.util.spec_from_file_location("warpx_scaling_cli", f)
    cli = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, cli)    # for pickling _shot
    spec.loader.exec_module(cli)
    t = tmp_path / "shots.csv"
    t.write_text("speed_km_s,mass_fg,target,bias_V\n35.3,3.9,bare tungsten,-1000\n"
                 "6.4,148,bare tungsten,-1000\n")     # too slow to ionise
    assert cli.main(["shots", str(t), "--out", str(tmp_path / "r")]) == 0
    d, = (tmp_path / "r").iterdir()
    doc = json.loads((d / "case.json").read_text())
    assert doc["plan"]["E0"] == pytest.approx(1000 / 0.065)
    assert doc["plan"]["target_V"] < 0
