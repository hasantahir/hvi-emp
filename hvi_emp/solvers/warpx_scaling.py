"""Kinetic scaling runs: what sets xi and electron cooling in an impact plume.

The reduced Stage 3 needs two numbers it cannot derive: the charge separation
``xi`` (in Debye lengths) and the late electron temperature.  Its dipole is

    p = eps0 A xi k T_e / e,        A = 2 pi R_r R_z,

so one measured amplitude fixes only their product.  This module writes RZ
electrostatic WarpX runs in which both emerge, and reads them back.

A run follows a half-Gaussian plume on (or off) a conducting target while its
peak density falls through the value resonant with the receiver (916 MHz).
Electrons start on top of ions, with the same bulk velocity: nothing about the
charge separation is imposed.  A run is defined by three numbers *at the start*:

    N    plume radius / electron Debye length
    U    expansion speed of the plume edge / electron thermal speed sqrt(kT/m)
    bias external field at the target / (k T_e / e lambda_D)

Two values of xi come out.  ``xi_slow`` is the quasi-static separation.
``xi_rf`` is the part oscillating at the receiver frequency; only that radiates
in band.  Ion charge is taken as one: neutrals do not take part.

What it does not contain: radiation (the wave is computed from the dipole; a
33 cm wave does not fit in a millimetre box), three-body recombination and its
heating, and ionisation.  Electrons that reach the far wall leave the dipole
sum, and with bias the box height sets the total voltage, so both must be shown
not to matter by repeating a case in a bigger box (`box_radii`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ..constants import AMU, E_CHARGE, EPS_0, M_ELECTRON
from ..emp import dipole_field, resonant_density
from ..ionization import debye_length, plasma_frequency

__all__ = ["ScalingCase", "plan", "make_particles", "write_case", "run_set",
           "RUN_SETS", "case_from_expansion", "load_run", "demodulate",
           "analyse", "expected_gaussian_expansion", "fit_power_law"]

#: Electron temperature [eV] at 10x the 916 MHz density, 1-100 fg Fe on W at
#: 50 km/s, two-temperature model. It only sets the absolute scale of a run.
T_START_EV = 0.013
#: T_e ~ n^0.3 in the same model; used to start the same plume earlier.
T_EXPONENT = 0.3


@dataclass(frozen=True)
class ScalingCase:
    """One run. Lengths, times and fields follow from these."""
    name: str
    N: float = 60.0
    U: float = 0.06
    bias: float = 0.0
    geometry: str = "target"        # "target" | "open" | "sphere"
    collisions: bool = True
    smooth_start: bool = False      # electrons pre-displaced to force balance
    start_ratio: float = 10.0       # peak density at start / resonant density
    end_radius: float = 1.5         # stop at this multiple of resonant radius
    aspect: float = 1.0             # R_z / R_r at the start
    f_Hz: float = 916e6
    T_eV: float = T_START_EV
    ion_mass_amu: float = 183.84
    n_particles: int = 10_000_000   # per species
    cells_per_debye: float = 1.0
    omega_dt: float = 0.1
    box_radii: float = 4.0          # box size / final plume radius
    poisson_tol: float = 1e-5
    seed: int = 1
    solver: str = "electrostatic"   # "electrostatic" | "electromagnetic"
    max_periods: float | None = None    # stop early, in plasma periods
    expansion_times: float | None = None    # "sphere": length in tau_exp

    def __post_init__(self):
        if self.geometry not in ("target", "open", "sphere"):
            raise ValueError(f"unknown geometry {self.geometry!r}")
        if self.solver not in ("electrostatic", "electromagnetic"):
            raise ValueError(f"unknown solver {self.solver!r}")
        if self.bias and (self.geometry != "target"
                          or self.solver != "electrostatic"):
            raise ValueError("bias needs a target and the electrostatic solver")
        if self.U <= 0 and self.geometry != "sphere":
            raise ValueError("U must be positive: the plume would not expand")
        if self.omega_dt > 0.2:
            raise ValueError("omega_dt > 0.2 is not accurate for explicit PIC")


def plan(c: ScalingCase) -> dict:
    """Physical and numerical parameters of a case (SI)."""
    n0 = c.start_ratio * resonant_density(c.f_Hz)
    lam = debye_length(n0, c.T_eV)
    w_pe = plasma_frequency(n0)                            # rad/s
    v_te = np.sqrt(c.T_eV * E_CHARGE / M_ELECTRON)
    m_i = c.ion_mass_amu * AMU
    R_r = c.N * lam
    R_z = R_r * c.aspect
    v_r = c.U * v_te
    # Same expansion time in both directions: the shape is preserved.
    tau = R_r / v_r if c.U > 0 else np.inf
    grow_res = c.start_ratio ** (1.0 / 3.0)
    if c.geometry == "sphere":
        # Released from rest; tau is the acoustic expansion time.
        tau = np.sqrt(m_i * R_r**2 / (2.0 * c.T_eV * E_CHARGE))
        x = c.expansion_times or 1.0
        t_end, t_res = x * tau, None
        grow_end = np.sqrt(1.0 + x**2)
    else:
        t_res = (grow_res - 1.0) * tau
        grow_end = c.end_radius * grow_res
        t_end = (grow_end - 1.0) * tau
    if c.max_periods is not None:
        t_end = min(t_end, 2.0 * np.pi * c.max_periods / w_pe)

    dx = lam / c.cells_per_debye
    L = c.box_radii * grow_end * max(R_r, R_z)

    def cells(length):
        return int(np.ceil(length / dx / 64.0)) * 64       # multigrid-friendly
    nr = cells(L)
    nz = cells(L) if c.geometry == "target" else 2 * cells(L)
    H = nz * dx if c.geometry == "target" else 0.5 * nz * dx

    dt = c.omega_dt / w_pe
    if c.solver == "electromagnetic":
        dt = 0.9 * dx / (np.sqrt(2.0) * 2.99792458e8)
    steps = int(np.ceil(t_end / dt))
    E0 = c.bias * c.T_eV / lam                              # V/m
    # Plume electrons: Gaussian n0 exp(-xi^2/2), half of it for z > 0.
    vol = (2.0 * np.pi) ** 1.5 * R_r**2 * R_z
    n_real = n0 * vol * (1.0 if c.geometry == "sphere" else 0.5)
    return {
        "n0": n0, "lambda_D": lam, "omega_pe": w_pe, "v_te": v_te,
        "m_ion": m_i, "R_r": R_r, "R_z": R_z, "v_r": v_r,
        "v_z": v_r * c.aspect, "tau_exp": tau, "t_res": t_res,
        "t_end": t_end, "dx": dx, "nr": nr, "nz": nz, "r_hi": nr * dx,
        "z_lo": 0.0 if c.geometry == "target" else -H, "z_hi": H,
        "dt": dt, "n_steps": steps, "E0": E0, "target_V": -E0 * H,
        "n_real_electrons": n_real, "weight": n_real / c.n_particles,
        "particle_steps": 2.0 * c.n_particles * steps,
        "cell_steps": float(nr) * nz * steps,
        # At least 12 samples per receiver period, and per plasma period.
        "diag_period": max(1, int(min(1.0 / c.f_Hz, 2 * np.pi / w_pe)
                                  / 12.0 / dt)),
        "snapshots": 40,
    }


def gpu_hours(p: dict, ns_particle: float = 3.0, ns_cell: float = 5.0) -> float:
    """Estimate; both rates are guesses until a pilot run is timed."""
    return (p["particle_steps"] * ns_particle
            + p["cell_steps"] * ns_cell) * 1e-9 / 3600.0


def make_particles(c: ScalingCase, p: dict | None = None) -> dict:
    """Macroparticles, equal weights. Each electron starts on an ion."""
    p = p or plan(c)
    rng = np.random.default_rng(c.seed)
    n = c.n_particles
    x = rng.standard_normal(n) * p["R_r"]
    y = rng.standard_normal(n) * p["R_r"]
    z = rng.standard_normal(n) * p["R_z"]
    if c.geometry != "sphere":
        z = np.abs(z)
    inside = (np.hypot(x, y) < p["r_hi"]) & (np.abs(z) < p["z_hi"])
    x, y, z = x[inside], y[inside], z[inside]
    n = len(x)
    ion = {"x": x, "y": y, "z": z}
    out = {"w": np.full(n, p["weight"])}
    T_J = c.T_eV * E_CHARGE
    ve, vi = np.sqrt(T_J / M_ELECTRON), np.sqrt(T_J / p["m_ion"])
    k = 0.0 if c.geometry == "sphere" else p["v_r"] / p["R_r"]

    ele = dict(ion)
    if c.smooth_start:
        # Displacement whose space charge balances the electron pressure,
        # n e D = eps0 E with E = (kT/e) r / R^2, so no plasma oscillation is
        # launched. Limited to one local Debye length in the thin edge.
        s2 = (x**2 + y**2) / p["R_r"]**2 + z**2 / p["R_z"]**2
        lam2 = p["lambda_D"]**2 * np.exp(0.5 * s2)
        D = {"x": lam2 * x / p["R_r"]**2, "y": lam2 * y / p["R_r"]**2,
             "z": lam2 * z / p["R_z"]**2}
        mag = np.sqrt(sum(d**2 for d in D.values()))
        f = np.minimum(1.0, np.sqrt(lam2) / np.maximum(mag, 1e-300))
        ele = {a: ion[a] + f * D[a] for a in "xyz"}
    for a in "xyz":
        flow = k * ion[a]
        out[f"ions_{a}"] = ion[a]
        out[f"electrons_{a}"] = ele[a]
        out[f"ions_u{a}"] = flow + vi * rng.standard_normal(n)
        out[f"electrons_u{a}"] = flow + ve * rng.standard_normal(n)
    return out


def write_case(c: ScalingCase, outdir: str | Path) -> Path:
    """Write ``case.json`` and ``run.py``. Particles are made by ``run.py``."""
    d = Path(outdir) / c.name
    d.mkdir(parents=True, exist_ok=True)
    doc = {"case": asdict(c), "plan": plan(c)}
    (d / "case.json").write_text(json.dumps(doc, indent=2) + "\n",
                                 encoding="utf-8")
    (d / "run.py").write_text(_RUNNER, encoding="utf-8")
    return d


_RUNNER = '''#!/usr/bin/env python3
"""WarpX RZ plume-scaling run. Generated by hvi_emp.solvers.warpx_scaling.

    python run.py            (one GPU, or mpirun -np N python run.py)

Needs pywarpx built for RZ in double precision, and hvi_emp importable.
"""
import json
import time

import numpy as np
from pywarpx import callbacks, particle_containers, picmi

from hvi_emp.solvers.warpx_scaling import ScalingCase, make_particles

doc = json.load(open("case.json"))
case, p = ScalingCase(**doc["case"]), doc["plan"]
target = case.geometry == "target"
em = case.solver == "electromagnetic"

wall = "dirichlet"
grid = picmi.CylindricalGrid(
    number_of_cells=[p["nr"], p["nz"]], n_azimuthal_modes=1,
    lower_bound=[0.0, p["z_lo"]], upper_bound=[p["r_hi"], p["z_hi"]],
    lower_boundary_conditions=["none", wall],
    upper_boundary_conditions=[
        "absorbing_silver_mueller" if em else "neumann",
        "absorbing_silver_mueller" if em else wall],
    lower_boundary_conditions_particles=["none", "absorbing"],
    upper_boundary_conditions_particles=["absorbing", "absorbing"],
    warpx_potential_lo_z=p["target_V"], warpx_potential_hi_z=0.0,
    warpx_max_grid_size=4096, warpx_blocking_factor=32)
if em:
    solver = picmi.ElectromagneticSolver(grid=grid, method="Yee")
else:
    solver = picmi.ElectrostaticSolver(
        grid=grid, method="Multigrid", required_precision=case.poisson_tol,
        warpx_self_fields_verbosity=0)

electrons = picmi.Species(particle_type="electron", name="electrons")
ions = picmi.Species(name="ions", charge="q_e", mass=p["m_ion"])
species = {"electrons": electrons, "ions": ions}
kw = {}
if case.collisions:
    pairs = [("electrons", "electrons"), ("electrons", "ions"),
             ("ions", "ions")]
    # nu_ei / omega_pe is about 0.01, so every fifth step is ample.
    kw["warpx_collisions"] = [
        picmi.CoulombCollisions(name=f"coll_{a}_{b}", ndt_supercycle=5,
                                species=[species[a], species[b]])
        for a, b in pairs]

sim = picmi.Simulation(
    solver=solver, time_step_size=p["dt"], max_steps=p["n_steps"],
    particle_shape="linear", verbose=0, warpx_random_seed=case.seed,
    warpx_field_gathering_algo="energy-conserving" if em
    else "momentum-conserving",
    warpx_use_filter=False, warpx_sort_intervals=50, **kw)
for s in species.values():
    sim.add_species(s, layout=None)
for name, s in species.items():
    sim.add_diagnostic(picmi.ReducedDiagnostic(
        diag_type="BeamRelevant", name=f"moments_{name}",
        period=p["diag_period"], species=s))
for kind in ("FieldEnergy", "ParticleEnergy", "ParticleNumber"):
    sim.add_diagnostic(picmi.ReducedDiagnostic(
        diag_type=kind, name=kind, period=p["diag_period"] * 10))

sim.initialize_inputs()
sim.initialize_warpx()
q = make_particles(case, p)
pc = {}
for name in species:
    pc[name] = particle_containers.ParticleContainerWrapper(name)
    pc[name].add_particles(
        w=q["w"], unique_particles=False,
        **{a: q[f"{name}_{a}"] for a in ("x", "y", "z", "ux", "uy", "uz")})
n_start = pc["electrons"].get_particle_count()
print(f"{case.name}: {n_start} electrons, {p['nr']} x {p['nz']} cells, "
      f"{p['n_steps']} steps", flush=True)

rows, every = [], max(1, p["n_steps"] // p["snapshots"])


def thermal():
    """Bulk electron and ion temperature inside one plume radius."""
    warpx = sim.extension.warpx
    step = warpx.getistep(0)
    if step % every and step != p["n_steps"]:
        return
    row = [step, warpx.gett_new(0)]
    for name, m in (("ions", p["m_ion"]), ("electrons", 9.1093837e-31)):
        # By component name: `get_particle_r` fails in RZ in WarpX 26.12.
        g = {k: np.concatenate(pc[name].get_particle_real_arrays(
             k, 0, copy_to_host=True) or [np.zeros(0)])
             for k in ("r", "theta", "z", "ux", "uy", "uz")}
        g["x"] = g["r"] * np.cos(g["theta"])
        g["y"] = g["r"] * np.sin(g["theta"])
        if name == "ions":
            Rr = np.sqrt(0.5 * np.mean(g["x"]**2 + g["y"]**2))
            Rz = np.sqrt(np.mean(g["z"]**2))
        core = (g["x"]**2 + g["y"]**2) / Rr**2 + g["z"]**2 / Rz**2 < 1.0
        T = 0.0
        for a in "xyz":                    # remove the linear outflow
            r, v = g[a][core], g["u" + a][core]
            v = v - r * (r @ v) / (r @ r)
            T += m * np.mean((v - v.mean())**2) / 1.602176634e-19 / 3.0
        n_core = core.sum() * q["w"][0]
        half = 1.0 if case.geometry == "sphere" else 0.5
        # Fraction of a 3-D Gaussian inside one sigma, 0.19875.
        n_pk = n_core / 0.19875 / (half * (2*np.pi)**1.5 * Rr**2 * Rz)
        row += [Rr, Rz, T, n_pk, len(g["x"]) * q["w"][0]]
    rows.append(row)
    np.savetxt("thermal.txt", rows, header="step t Rr Rz Ti ni_peak Ni "
               "Rr Rz Te ne_peak Ne")


thermal()
callbacks.installcallback("afterstep", thermal)
t0 = time.time()
sim.step()
el = time.time() - t0
ns = el * 1e9 / (2.0 * n_start * p["n_steps"])
json.dump({"seconds": el, "ns_per_particle_step": ns},
          open("timing.json", "w"))
print(f"done in {el:.0f} s, {ns:.2f} ns per particle-step", flush=True)
'''


# ---------------------------------------------------------------------------
# Run sets
# ---------------------------------------------------------------------------

def _benchmark() -> list[ScalingCase]:
    # Reduced ion mass: the exact solution holds for any mass, and the run
    # length grows as its square root.
    return [ScalingCase(f"A_sphere_N{N}", N=N, U=0.0, geometry="sphere",
                        ion_mass_amu=400 * M_ELECTRON / AMU,
                        collisions=False, expansion_times=2.0)
            for N in (30, 60, 120)]


def _convergence() -> list[ScalingCase]:
    b = ScalingCase("B_base", N=60, U=0.05)
    return [b, replace(b, name="B_half_cell", cells_per_debye=2.0),
            replace(b, name="B_half_step", omega_dt=0.05),
            replace(b, name="B_4x_particles", n_particles=4 * b.n_particles),
            replace(b, name="B_bigger_box", box_radii=1.5 * b.box_radii),
            replace(b, name="B_tight_poisson", poisson_tol=1e-7),
            replace(b, name="B_seed2", seed=2),
            replace(b, name="B_seed3", seed=3)]


def _capped(c: ScalingCase) -> ScalingCase:
    """Never more macroparticles than real electrons."""
    return replace(c, n_particles=int(min(c.n_particles,
                                          plan(c)["n_real_electrons"])))


def _scan() -> list[ScalingCase]:
    # The Close et al. (2013) bare-tungsten shots start at N of about 10 to 60;
    # -1000 V over 65 mm is a bias of about 4 at 916 MHz and 14 at 315 MHz.
    # N = 160 lengthens the lever arm of the fit.
    return [_capped(ScalingCase(f"C_N{N}_U{U:g}_b{b:g}", N=N, U=U, bias=b))
            for N in (10, 20, 40, 80, 160) for U in (0.03, 0.05)
            for b in (0.0, 3.0, 15.0)]


def _controls() -> list[ScalingCase]:
    b = ScalingCase("D_base", N=60, U=0.05)

    def earlier(ratio):
        # The same plume met earlier: R ~ n^(-1/3), T ~ n^T_EXPONENT.
        g = ratio / b.start_ratio
        T = b.T_eV * g**T_EXPONENT
        N = b.N * g ** (0.5 - 1.0 / 3.0 - 0.5 * T_EXPONENT)
        return replace(b, name=f"D_start_{ratio:g}x", start_ratio=ratio,
                       T_eV=T, N=N, U=b.U * (b.T_eV / T) ** 0.5)
    return [_capped(c) for c in (
            replace(b, name="D_open", geometry="open"),
            replace(b, name="D_no_collisions", collisions=False),
            earlier(30.0), earlier(100.0),
            replace(b, name="D_smooth_start", smooth_start=True),
            replace(b, name="D_holdout1", N=15, U=0.045, bias=0.0),
            replace(b, name="D_holdout2", N=30, U=0.035, bias=7.0),
            replace(b, name="D_holdout3", N=110, U=0.04, bias=0.5))]


def _electromagnetic() -> list[ScalingCase]:
    b = ScalingCase("F_electrostatic", N=30, U=0.05, max_periods=5.0)
    return [b, replace(b, name="F_electromagnetic", solver="electromagnetic",
                       n_particles=2_000_000)]


RUN_SETS = {"A": _benchmark, "B": _convergence, "C": _scan, "D": _controls,
            "F": _electromagnetic}


def run_set(letter: str) -> list[ScalingCase]:
    """Cases of one set. Set E needs real shots: `case_from_expansion`."""
    if letter not in RUN_SETS:
        raise KeyError(f"unknown run set {letter!r}; have {sorted(RUN_SETS)}")
    return RUN_SETS[letter]()


def case_from_expansion(name: str, exp, target_field: float = 0.0,
                        f_Hz: float = 916e6, start_ratio: float = 10.0,
                        **kw) -> ScalingCase:
    """A run starting from a Stage-2 plume at ``start_ratio`` x resonance.

    ``target_field`` is the external field at the target [V/m].
    """
    n0 = start_ratio * resonant_density(f_Hz)
    ne = np.asarray(exp.n_e)
    i = int(np.argmin(np.abs(np.log(np.maximum(ne, 1e-300) / n0))))
    if not 0.5 < ne[i] / n0 < 2.0:
        raise ValueError(f"the plume never reaches n_e = {n0:.2e} m^-3")
    # `exp.T_eV` is the electron temperature in both expansion models.
    T, Rr, Rz = float(exp.T_eV[i]), float(exp.R_r[i]), float(exp.R_z[i])
    lam = debye_length(n0, T)
    v_te = np.sqrt(T * E_CHARGE / M_ELECTRON)
    # Never more macroparticles than real electrons.
    n_real = 0.5 * n0 * (2.0 * np.pi) ** 1.5 * Rr**2 * Rz
    kw["n_particles"] = int(min(kw.get("n_particles", ScalingCase.n_particles),
                                n_real))
    return ScalingCase(
        name, N=Rr / lam, U=float(exp.v_r[i]) / v_te, aspect=Rz / Rr, T_eV=T,
        bias=target_field * lam / T, f_Hz=f_Hz, start_ratio=start_ratio,
        ion_mass_amu=float(exp.material.A), **kw)


# ---------------------------------------------------------------------------
# Reading runs back
# ---------------------------------------------------------------------------

def _reduced(path: Path) -> np.ndarray:
    return np.atleast_2d(np.loadtxt(path, comments="#"))


def load_run(d: str | Path) -> dict:
    """Dipole trace and temperatures of a finished run."""
    d = Path(d)
    doc = json.loads((d / "case.json").read_text())
    red = d / "diags" / "reducedfiles"
    out = {"case": ScalingCase(**doc["case"]), "plan": doc["plan"]}
    w, z = {}, {}
    for s in ("electrons", "ions"):
        a = _reduced(red / f"moments_{s}.txt")
        a = a[a[:, 0] > 0]      # written before the particles were added
        head = (red / f"moments_{s}.txt").open().readline()
        cols = [h.split("]")[-1].split("(")[0].strip()
                for h in head.lstrip("#").split()]
        t, z[s], w[s] = a[:, 1], a[:, cols.index("z_mean")], a[:,
                                                    cols.index("charge")]
    m = min(len(w["electrons"]), len(w["ions"]))
    # Charge absorbed by the target sits at z = 0 and adds nothing.
    out["t"] = t[:m]
    out["p"] = (np.abs(w["ions"][:m]) * z["ions"][:m]
                - np.abs(w["electrons"][:m]) * z["electrons"][:m])
    out["q_electrons"], out["q_ions"] = w["electrons"][:m], w["ions"][:m]
    th = _reduced(d / "thermal.txt")
    out["thermal"] = {"t": th[:, 1], "R_r": th[:, 2], "R_z": th[:, 3],
                      "T_i": th[:, 4], "n_i": th[:, 5], "T_e": th[:, 9],
                      "n_e": th[:, 10]}
    tm = d / "timing.json"
    out["timing"] = json.loads(tm.read_text()) if tm.is_file() else None
    return out


def demodulate(t: np.ndarray, p: np.ndarray, f_Hz: float,
               cycles: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Slow part and amplitude at ``f_Hz`` of a trace, both versus time.

    A Gaussian window with a standard deviation of ``cycles`` / 2 periods
    slides along the trace; the amplitude response has a full width at half
    maximum of 0.75 f / ``cycles``. Points without a full window (four
    standard deviations each side) are NaN: a truncated window lets the slow
    part leak into the band.
    """
    t, p = np.asarray(t, float), np.asarray(p, float)
    dt = np.median(np.diff(t))
    if 1.0 / (f_Hz * dt) < 4.0:
        raise ValueError("fewer than four samples per receiver period")
    s = 0.5 * cycles / f_Hz
    half = int(4 * s / dt)
    if len(t) < 2 * half + 1:
        raise ValueError("trace shorter than the analysis window")
    g = np.exp(-0.5 * (np.arange(-half, half + 1) * dt / s) ** 2)
    g /= g.sum()

    def smooth(x):
        out = np.full(len(x), np.nan, dtype=np.result_type(x, float))
        out[half:len(x) - half] = np.convolve(x, g, "valid")
        return out
    return smooth(p), 2.0 * np.abs(smooth(p * np.exp(-2j * np.pi * f_Hz * t)))


def analyse(run: dict, r_sensor: float = 0.30, theta_deg: float = 90.0,
            cycles: float = 10.0) -> dict:
    """xi (slow and RF), cooling exponent and field at the sensor."""
    c, p, th = run["case"], run["plan"], run["thermal"]
    t = run["t"]
    good = np.isfinite(th["T_e"]) & (th["T_e"] > 0) & (th["n_i"] > 0)
    if good.sum() < 3:
        raise ValueError("the plume lost its electrons: no temperature")
    th = {k: v[good] for k, v in th.items()}
    slow, amp = demodulate(t, run["p"], c.f_Hz, cycles)
    n_res = resonant_density(c.f_Hz)
    dens = np.interp(t, th["t"], th["n_i"])

    def scale(at):
        A = 2.0 * np.pi * np.interp(at, th["t"], th["R_r"]) \
            * np.interp(at, th["t"], th["R_z"])
        return EPS_0 * A * np.interp(at, th["t"], th["T_e"])
    xi_rf, xi_slow = amp / scale(t), slow / scale(t)
    # Start-up ringing is at the initial plasma frequency, well above f. The
    # band responds once the peak density nears resonance.
    ok = np.isfinite(amp) & (dens < 3.0 * n_res)
    if not ok.any():
        raise ValueError("the run ended before the plume neared resonance")
    i = int(np.flatnonzero(ok)[np.argmax(amp[ok])])
    j = int(np.nanargmin(np.where(np.isfinite(slow),
                                  np.abs(np.log(dens / n_res)), np.nan)))
    fld = dipole_field(amp[i], 2 * np.pi * c.f_Hz, r_sensor, theta_deg)
    image = 2.0 if c.geometry == "target" else 1.0
    slope = np.polyfit(np.log(th["n_i"]), np.log(th["T_e"]), 1)[0]
    T_res = float(np.interp(t[j], th["t"], th["T_e"]))
    R_res = float(np.interp(t[j], th["t"], th["R_r"]))
    v_te = np.sqrt(T_res * E_CHARGE / M_ELECTRON)
    lost = 1.0 - run["q_electrons"][-1] / run["q_electrons"][0]
    return {
        "name": c.name, "N": c.N, "U": c.U, "bias": c.bias,
        "N_res": R_res / debye_length(n_res, T_res), "U_res": p["v_r"] / v_te,
        "T_e_res_eV": T_res, "cooling_exponent": float(slope),
        "xi_slow": float(xi_slow[j]), "xi_rf": float(xi_rf[i]),
        "t_peak_s": float(t[i]), "p_rf_C_m": float(amp[i]),
        "E_rf_V_m": image * fld["E"], "r_sensor": r_sensor,
        "bandwidth_Hz": 0.75 * c.f_Hz / cycles,
        "electron_charge_lost": float(lost),
        "electron_macro_weight": p["weight"],
    }


def expected_gaussian_expansion(t, sigma0: float, T_eV: float, m_ion: float):
    """Exact collisionless expansion of a Gaussian sphere: (sigma, T_e).

    Dorozhkina & Semenov, PRL 81, 2691 (1998), for equal initial electron and
    ion temperatures; confirmed experimentally by Laha et al., PRL 99, 155001
    (2007). Valid while sigma >> lambda_D.
    """
    tau2 = m_ion * sigma0**2 / (2.0 * T_eV * E_CHARGE)
    g = 1.0 + np.asarray(t, float) ** 2 / tau2
    return sigma0 * np.sqrt(g), T_eV / g


def fit_power_law(results: list[dict], key: str = "xi_rf",
                  bias: float = 0.0) -> dict:
    """Fit ``key = C N^a U^b`` at one bias; returns C, a, b and rms error."""
    rows = [r for r in results if r["bias"] == bias and r[key] > 0]
    X = np.array([[1.0, np.log(r["N"]), np.log(r["U"])] for r in rows])
    if len(rows) < 4 or np.linalg.matrix_rank(X) < 3:
        raise ValueError("need at least 4 runs spanning N and U at this bias")
    y = np.log([r[key] for r in rows])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {"C": float(np.exp(b[0])), "a_N": float(b[1]), "b_U": float(b[2]),
            "rms_log": float(np.sqrt(np.mean((X @ b - y) ** 2))),
            "n": len(rows)}
