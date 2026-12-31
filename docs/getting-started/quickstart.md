# Quickstart

This guide walks through a first end-to-end run of the reduced four-stage chain, reading the diagnostic output, running a velocity sweep, and generating a ParaView scene. Everything here runs on a laptop in seconds using only NumPy, SciPy, and PyYAML.

---

## 1. Verify Your Setup

Run the built-in environment check and published validation suite:

```bash
HVI_EMP_WORKERS=1 python -m hvi_emp doctor
python -m hvi_emp validate
```

`validate` compares the reduced model against 36 published shock, ionisation, charge-yield, and EMP benchmarks (33 pass, 3 tracked open items; see [Validation & Uncertainty](../physics/validation.md)).

To inspect the 8 built-in materials (`Al`, `Fe`, `W`, `Cu`, `SiO2`, `Kapton`, `Olivine`, `Dolomite`):

```bash
python -m hvi_emp materials
```

---

## 2. Run a Single Impact Scenario

Run a reference meteoroid impact (1 ng iron sphere hitting aluminium at 50 km/s, normal incidence) using the recommended high-velocity configuration (Tillotson EOS + two-temperature expansion + 30 µT LEO geomagnetic field):

```bash
python -m hvi_emp run \
  --projectile Fe --target Al \
  --mass 1e-12 --velocity 50e3 \
  --eos-model tillotson --expansion-model 2T --B0 3e-5
```

Add `--json` to emit a machine-readable summary, or `--quiet` to suppress `RuntimeWarning`s on stdout (all warnings remain recorded in `sc.warnings`).

The equivalent Python call:

```python
from hvi_emp import run_scenario

sc = run_scenario(
    "Fe", "Al",
    mass=1e-12,
    velocity=50e3,
    eos_model="tillotson",
    expansion_model="2T",
    B0=3e-5,
)
print(sc.summary())
```

---

## 3. Reading the Output

`sc.summary()` prints one block per physical stage plus a list of active validity warnings:

1. **Stage 1 — Impact (`sc.impact`):** Peak shock pressure, kinetic energy, total vapour mass vs superheated plasma mass (`m_plasma`), initial temperature `T_eV`, mean charge state `Zbar`, and formation charge `Q_free`.
   - *Key distinction:* `m_vapour` includes two-phase material at the boiling point that recondenses into dust; `m_plasma` is the superheated subset available for ionisation and expansion.
2. **Stage 2 — Expansion (`sc.expansion`):** Integration window, asymptotic plume radii `(R_r, R_z)`, shell-resolved **frozen charge `Q_frozen`**, freeze-out epoch, and the collisional → collisionless transition epoch.
   - *Key distinction:* Compare `Q_frozen` (not `impact.Q_free`) against Retarding Potential Analyser (RPA) measurements; dense-core recombination reduces free charge substantially during expansion.
3. **Geomagnetic Cavity (`sc.cavity`, when `B0 > 0`):** Raizer pressure-balance radius $R_B$, turnaround time, magnetic Reynolds number $\mathrm{Re}_m$, and low-frequency magnetic-dipole pulse at the sensor.
4. **Stage 3 — EMP (`sc.emp`):** Broadband peak $|E|$ and $|B|$, radiated energy, band-integrated fields, and resonant-shell narrowband responses (e.g. 315 MHz and 916 MHz) with near/far-field parameter $kr$.
   - *Key distinction:* Compare the resonant-shell narrowband values against tuned antenna measurements, and always quote the closure bracket (`closure="debye"` vs `"fletcher"`). Broadband peak fields are for the declared receiver `bandwidth` (1 GHz by default).
5. **Stage 4 — Coupling & Verdict (`sc.charging`, `sc.coupling`, `sc.assessment`):** Surface floating potential, dielectric differential voltage and ESD risk, metallic-wall and Bethe slot-aperture shielding, induced loop/monopole voltage, and qualitative spacecraft anomaly verdict.
6. **Validity Warnings (`sc.warnings`):** Explicit flags whenever a scenario extrapolates outside a model's validated regime (e.g., linear $U_s$–$u_p$ above ~30 km/s, strong coupling $\Gamma > 1$, or oblique incidence > 45°).

---

## 4. Run a Velocity Sweep

Sweep impact velocity from 15 to 70 km/s across all available CPU cores:

```bash
python -m hvi_emp sweep --projectile Fe --target Al --mass 1e-12 --vmin 15e3 --vmax 70e3 -n 20
```

Or run the worked examples (each writes diagnostic figures into `figures/` when `matplotlib` is installed):

```bash
python examples/01_single_impact.py      # full 4-stage chain + 6-panel figure
python examples/02_velocity_sweep.py     # Q(v), T_e(v), E(v) vs empirical scalings
python examples/03_sensitivity.py        # parameter & EMP closure sensitivity
python examples/04_olympus_anomaly.py    # Perseid / Olympus-1 anomaly assessment
```

---

## 5. Generate a First 3D Visualization

Write a ParaView `.vti` / `.pvd` scene directly from the reduced chain (no external solvers needed):

```bash
python examples/14_impact_scenes.py --quality draft --out quick_viz
python scripts/quicklook.py --run-dir quick_viz
```

Open `quick_viz/plume/plume.pvd` in ParaView (or run `pvbatch quick_viz/plume/scene_plume.py`) to inspect the expanding plasma cloud.

---

## Next Steps

- For Python recipes, Hydra configs, Slurm arrays, and Snakemake pipelines, see [Reduced Model & Batch Workflows](../guides/reduced-model.md).
- To replace reduced stages with LAMMPS, M2C, Idefix/OpenMHD, and PIConGPU/WarpX, see [Multiphysics Waterfall](../guides/multiphysics-waterfall.md).
- To understand the equations, assumptions, and uncertainty brackets, see [Physical Model & Theory](../physics/theory.md) and [Validation & Uncertainty](../physics/validation.md).
