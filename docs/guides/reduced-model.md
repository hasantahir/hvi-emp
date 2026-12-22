# Reduced Model & Batch Workflows

The pure-Python reduced chain runs an end-to-end four-stage impact scenario in under a second. It is designed for rapid trade studies, sensitivity sweeps, closure bracketing, and generating consistent initial conditions for production solvers.

---

## 1. Command-Line Interface

All core operations are accessible through `python -m hvi_emp` (or `hvi-emp` after `pip install -e .`):

```bash
# Single scenario
python -m hvi_emp run --projectile Fe --target Al --mass 1e-12 --velocity 50e3 \
  --eos-model tillotson --expansion-model 2T --B0 3e-5 --json out.json

# Velocity sweep across CPU cores
python -m hvi_emp sweep --projectile Fe --target Al --mass 1e-12 \
  --vmin 20e3 --vmax 72e3 -n 20 --eos-model tillotson --expansion-model 2T

# Environment check, benchmark validation, and material catalog
HVI_EMP_WORKERS=1 python -m hvi_emp doctor
python -m hvi_emp validate
python -m hvi_emp materials

# Generate a LAMMPS MD deck directly
python -m hvi_emp lammps --material W --velocity 9e3 --out in.impact
```

Pass `--quiet` before the subcommand (`python -m hvi_emp --quiet run ...`) to silence `RuntimeWarning`s on stderr; all validity warnings are still preserved in the JSON digest and text summary.

---

## 2. Python API Recipes

### Running Individual Stages

Every stage accepts and returns a compact dataclass, so you can re-run downstream stages (such as changing sensor distance, shielding, or EMP closure) without recomputing upstream stages:

```python
from hvi_emp import (
    IRON, ALUMINIUM, Projectile,
    simulate_impact, simulate_expansion, simulate_emp,
    simulate_charging, couple_to_structure, anomaly_assessment,
)
from hvi_emp.expansion_2t import simulate_expansion_2t
from hvi_emp.magnetic import simulate_diamagnetic_cavity

proj = Projectile(IRON, mass=1e-12, velocity=50e3, angle_deg=0.0)
imp  = simulate_impact(proj, ALUMINIUM, eos_model="tillotson", warn=False)
exp  = simulate_expansion_2t(imp, aspect0=0.5)
cav  = simulate_diamagnetic_cavity(exp, B0=30e-6)

# Bracket EMP amplitude across the three closures without re-running Stages 1-2
emp_low = simulate_emp(exp, r_sensor=0.30, closure="debye")
emp_cal = simulate_emp(exp, r_sensor=0.30, closure="calibrated")
emp_hi  = simulate_emp(exp, r_sensor=0.30, closure="fletcher")

chg = simulate_charging(exp, standoff=0.10, initial_potential=-200.0)
cpl = couple_to_structure(emp_cal, cavity=cav, shielding_dB=40.0, aperture_length=0.05)
verdict = anomaly_assessment(chg, cpl)
```

### Multi-Parameter Sweeps in Parallel

`velocity_sweep` automatically distributes work across available CPU cores via `hvi_emp.parallel`:

```python
import numpy as np
from hvi_emp import velocity_sweep

sw = velocity_sweep(
    "Fe", "Al",
    mass=1e-12,
    velocities=np.linspace(20e3, 72e3, 25),
    eos_model="tillotson",
    expansion_model="2T",
)
for v, q, e_pk in zip(sw["velocity"], sw["Q_frozen"], sw["E_peak"]):
    print(f"v={v/1e3:5.1f} km/s  Q_frozen={q:.2e} C  E_peak={e_pk:.2e} V/m")
```

Set `HVI_EMP_WORKERS=1` to force single-process execution (useful inside MPI jobs or debuggers).

### Substituting Custom Stages

Because interfaces are plain dataclasses, external results drop in cleanly:

- **Custom Stage 1 (hydrocode / MD):** Pass any object providing `m_plasma`, `material_mix`, `plasma` (`IonisationState`), `r_plume0`, and `v_expansion` into `simulate_expansion` or `simulate_expansion_2t`.
- **Custom Stage 3 (PIC):** Read `t`, `n_e`, `T_eV`, `R_r`, `R_z`, `nu_ei`, `v_r`, `v_z`, `material`, and `transition` from `ExpansionResult` (or use `WarpXEMPConfig.from_expansion` / `PIConGPUConfig.from_expansion`).
- **Custom charge-separation closure:** Add a branch to `hvi_emp.emp.separation_from_shell`.

---

## 3. Declarative Runs with YAML & Hydra

`hvi_emp.run` reads validated YAML configurations from `hvi_emp/conf/` (`scenario/default.yaml`, `sweep/`, `cluster/`) and validates every field through `hvi_emp.schema` before executing.

```bash
# Run default YAML config (works with or without Hydra installed)
python -m hvi_emp.run

# Override parameters on the command line (Hydra syntax)
python -m hvi_emp.run scenario.velocity=60000.0 scenario.eos_model=tillotson scenario.expansion_model=2T

# Multi-run parameter grid (requires hydra-core)
python -m hvi_emp.run -m scenario.projectile=Fe,Al scenario.velocity=30000.0,50000.0,70000.0
```

> **YAML 1.1 numeric formatting:** Always include a decimal point and signed exponent (e.g., `5.0e+04` or `50000.0`) rather than `50e3`. PyYAML parses `50e3` as a string, and `hvi_emp.schema.require_number` intentionally rejects string-encoded numbers with an explicit `ConfigError`.

---

## 4. HPC Batch Execution: Slurm & Snakemake

### Slurm Job Arrays

Generate and submit Slurm array jobs from a YAML sweep specification (`workflows/slurm/`):

```bash
# Write array manifest and batch script for a parameter sweep
python -m hvi_emp.run --slurm-array sweep=velocity_grid
sbatch slurm_array.sh
```

Within each Slurm task, set `HVI_EMP_WORKERS=${SLURM_CPUS_PER_TASK:-1}` to match the allocated core count cleanly.

### Snakemake Reproducible DAGs

`workflows/Snakefile` defines a reproducible DAG covering validation, sweeps, figure generation, and optional solver stages:

```bash
snakemake -s workflows/Snakefile --cores 8
```

---

## 5. Worked Examples Index

All scripts in `examples/` run from the repository root and print full numerical tables even when `matplotlib` is absent:

| Script | Purpose |
| :--- | :--- |
| `examples/01_single_impact.py` | End-to-end four-stage scenario + 6-panel diagnostic figure |
| `examples/02_velocity_sweep.py` | Charge yield $Q(v)$, $T_e(v)$, and $E(v)$ against empirical power laws |
| `examples/03_sensitivity.py` | Sensitivity to `n_decay`, `core_scale`, `plume_expansion_factor`, and EMP closure |
| `examples/04_olympus_anomaly.py` | Perseid meteoroid / Olympus-1 anomaly assessment |
| `examples/05_lammps_impact.py` | Stage 1 LAMMPS MD impact + comparison with reduced Stage 1 |
| `examples/06_warpx_openmhd_decks.py` | Generate WarpX PIC and OpenMHD cavity decks from a scenario |
| `examples/07_fletcher2021_replication.py` | Complete Fletcher (2021) multi-solver replication suite |
| `examples/08_vti_visualisation.py` | Write ParaView `.vti` / `.pvd` 3D volume series |
| `examples/09_gpu_solver_decks.py` | Generate Idefix + PIConGPU GPU solver problem directories |
| `examples/11_fletcher_threshold.py` | Quantitative breakdown of the W → Al vaporisation threshold gap |
| `examples/13_m2c_oblique_impact.py` | 3D Cartesian oblique impact M2C deck + cost estimate |
| `examples/14_impact_scenes.py` | Dual impact/plume `.vti` scenes with GPU ParaView scene scripts |
| `examples/15_md_ejecta_fragments.py` | LAMMPS ejecta fragmentation, cutoff sensitivity, and `.vtp` renders |

---

## 6. Interpreting Results Responsibly

| Category | Reliability | Notes |
| :--- | :--- | :--- |
| Shock pressure & vaporisation thresholds | **High** (validated to ~1–2% on Al with zero free parameters) | Use `eos_model="tillotson"` or `TabularEOS` above ~30 km/s |
| Relative comparisons & mass/velocity scaling | **High** | Reliable for ranking materials, geometries, and operating regimes |
| Absolute frozen charge yield $Q_{\rm frozen}$ | **~1 decade** | Quote `expansion.Q_final`, not `impact.Q_free` |
| Absolute EMP amplitude & induced voltage | **~2 decades (~191× closure bracket)** | Always quote `debye`–`fletcher` bracket; verify with PIC when critical |
| Emitted RF spectral peak frequency | **Open problem** | Resonant-shell narrowband response maps to experimental antenna bands; unconstrained transition-epoch $f_{pe}$ sits orders of magnitude higher |
