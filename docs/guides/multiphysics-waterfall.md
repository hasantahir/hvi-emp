# Multiphysics Waterfall

No single simulation code can resolve a hypervelocity impact from picosecond atomic bonds to microsecond metre-scale electromagnetic radiation:

- **Atomistic MD (LAMMPS)** resolves shock melting, cratering, and ejecta fragmentation from first principles, but is limited to ~10–40M atoms (~10 nm, ~100 ps).
- **Multi-material Hydrocodes (M2C)** resolve continuum crater formation, oblique asymmetry, projectile–target mixing, and coupled non-ideal Saha ionisation over microseconds, without kinetic charge separation.
- **MHD (Idefix / OpenMHD)** resolves geomagnetic diamagnetic cavity expansion and collapse in the collisional magnetised regime (cm–m scales), without kinetic EMP radiation.
- **Electromagnetic PIC (PIConGPU / WarpX)** resolves kinetic charge separation and radiated EMP directly, but must be initialised at a late-plume epoch where $\omega_{pe}$ and $\lambda_D$ are tractable.

`hvi-emp` bridges these codes through a shared material library, physical unit conversions, and state handoffs so every production deck is initialised consistently from the same impact scenario.

---

## 1. Choosing the Right Solver for Each Stage

Every bridge generates runnable decks and post-processes solver output even when the external binary is not installed.

| Stage | Solver | GPU | Geometry / Physics | When to Use |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **M2C** (default) | No (MPI) | 2D axisymmetric or **3D Cartesian** FV, level sets, Tillotson/ANEOS, non-ideal Saha | Oblique impacts, real crater & mixing morphology, coupled continuum ionisation |
| **1** | **LAMMPS** | Yes (Kokkos) | Classical EAM MD (nm scale, 10–100 ps) | First-principles shock/release, ejecta fragment distributions, atomistic visualisation |
| **1** | iSALE (optional) | No (2D serial) | Axisymmetric continuum shock physics | Only if you already have iSALE access and need benchmarked Lagrangian crater volume |
| **2** | **Idefix** (default) | Yes (Kokkos) | Spherical or Cartesian, ideal + resistive/Hall/ambipolar MHD | Spherical cavity geometry matching the plume, easiest GPU build |
| **2** | **OpenMHD** | Yes (CUDA Fortran) | Uniform Cartesian ideal MHD | Independent MHD verification or existing OpenMHD builds |
| **3** | **PIConGPU** (default) | Yes (GPU-native) | 2D3V / 3D3V EM PIC, fixed probe particles, native openPMD | Production GPU EMP runs; probe particles act as virtual antennas |
| **3** | **WarpX** | Yes (CUDA build) | 2D / 3D EM PIC (PICMI or native input) | Reproducing the Fletcher & Close (2017) setup or CPU-only prototyping |

Idefix and OpenMHD normalise from the exact same Stage-2 state (verified to machine precision in the test suite), and PIConGPU and WarpX match $\lambda_D$ and grid scales identically.

---

## 2. Orchestrating the Full Chain (`run_full_chain.py`)

`scripts/run_full_chain.py` manages a unified run directory (`full_chain/` by default) containing decks, outputs, a state manifest (`manifest.json`), and a composite ParaView movie script:

```bash
# 1. Inspect status and generate all decks for the default Fe -> Al (1 pg, 50 km/s) case
python scripts/run_full_chain.py --out full_chain --md-scale paper

# 2. Run the reduced model and post-process completed MD output
scripts/pipeline.sh --only reduced,md --md-scale paper --md-stride 1

# 3. Re-render the composite movie after any new solver stage finishes
scripts/pipeline.sh --render-only --render-env ablation --ffmpeg-env ffmpeg-env
```

Every stage is idempotent: finished stages are recorded in `manifest.json` and skipped on subsequent runs.

---

## 3. Stage 1A: LAMMPS Molecular Dynamics

### Setup and Absorbing Boundaries

`hvi_emp.solvers.lammps_stage1` implements the single-crystal impact protocol of Fraile et al. (*Nucl. Fusion* **62**, 026034, 2022) with scale presets (`tiny`, `small`, `medium`, `paper`, `fraile`).

For all scale presets (`config_for_scale(...)`), `absorbing_boundaries=True` is enabled by default to prevent ejecta from bouncing off the top box boundary or shock waves reflecting off the target walls:

- `boundary f f f` with `thermo_modify lost ignore` so escaped ejecta exit cleanly.
- Padded vacuum and lateral margin around the target block.
- Frozen bottom 2 atomic layers (`fix fbottom gbottom setforce 0.0 0.0 0.0`) to anchor the substrate.
- Disjoint lateral and sub-bottom Langevin shock-absorbing collar (`fix fabsorb gabsorb langevin 300.0 300.0 $(100.0*dt) 43`), natively accelerated on Kokkos GPUs.

### Running on GPU (Kokkos) or CPU (MPI)

Generate a `paper`-scale deck (~11.2M atoms):

```bash
python scripts/run_full_chain.py --out full_chain --md-scale paper
```

Run on a single Kokkos CUDA GPU (e.g., RTX A5000 or RTX 5090):

```bash
OMP_NUM_THREADS=1 bash -c 'cd full_chain/md && lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.impact'
```

> **VRAM note for 11M+ atoms:** If Kokkos fails allocating `neighlist:neighbors`, reduce the neighbor skin distance in `in.impact` from `neighbor 2.0 bin` to `neighbor 1.0 bin` (or drop the optional `c_coord` dump column). See [Troubleshooting](troubleshooting.md#kokkos-gpu-oom-allocating-neighlistneighbors).

Run on multi-core CPU with MPI:

```bash
cd full_chain/md && mpirun -np 64 lmp -in in.impact
```

### Streaming Post-Processing & Fragmentation

Classical EAM potentials have no electrons. `hvi_emp.solvers.lammps_postprocess` streams `impact.dump` frame-by-frame to compute:

1. **Per-cell thermal temperature** from local velocity dispersion (subtracting cell bulk drift so fast cold ejecta are never misclassified as hot plasma).
2. **Inferred LTE Saha charge state** (`Zbar`, `n_e`) at each cell's local density and temperature—always tagged as inferred in the `.pvd` provenance header.
3. **Geometric ejecta & fragment clustering** (`hvi_emp.solvers.fragments`) using a connected-components cutoff equal to `1.4×` the full-frame median nearest-neighbour spacing (avoiding progressive merging as ejecta disperse). Report `cutoff_sensitivity()` alongside any fragment size distribution $N(\ge m)$.

```bash
python examples/15_md_ejecta_fragments.py --run --sensitivity
```

To hand MD ejecta directly into Stages 2–4 of the reduced chain:

```python
from hvi_emp import simulate_expansion, simulate_emp
from hvi_emp.solvers.lammps_stage1 import LammpsImpactConfig, run_impact

res = run_impact(LammpsImpactConfig(material="W", velocity=9e3, projectile_radius=1.3e-9))
exp = simulate_expansion(res.to_impact_handoff(), t_end=1e-6)
emp = simulate_emp(exp)
```

---

## 4. Stage 1B: M2C Multi-Material Hydrocode

`hvi_emp.solvers.m2c_stage1` writes complete M2C problem directories (`input.st`, numeric-only NIST `AtomicData/`, and `README.txt` with exact run commands and CFL cost estimates).

```python
from hvi_emp.materials import get_material
from hvi_emp.solvers.m2c_stage1 import M2CConfig, write_problem_directory

cfg = M2CConfig(
    projectile=get_material("al"),
    target=get_material("al"),
    diameter=1e-3,
    velocity=1e4,
    angle_deg=45.0,       # 3D Cartesian oblique impact
)
res = write_problem_directory(cfg, "m2c_oblique", cores=64)
print(res["command"])
```

Run with MPI:

```bash
cd m2c_oblique
mpirun -np 64 "${M2C_HOME:?set M2C_HOME}"/m2c input.st
```

### Important M2C Conventions

- **Units (`TO_M2C`):** M2C operates in `mm`, `g`, `s`, `K`, `A` (note that pressure $\text{g}/(\text{mm}\cdot\text{s}^2) = \text{Pa}$ and charge $\text{A}\cdot\text{s} = \text{C}$ have unit conversion factor `1.0`). All conversions are handled automatically and pinned by unit tests.
- **Atomic data & `PartitionFunctionEvaluation`:** The bridge writes ground-state NIST `I_<Z>.txt`, `E_<Z>_<r>.txt`, and `g_<Z>_<r>.txt` without `#` comments (M2C's `>> double` parser corrupts commented files) and sets `PartitionFunctionEvaluation = OnTheFly` so single-level ground-state tables do not trigger M2C's cubic-spline assertion. Supply full NIST excited-level tables before switching to `CubicSplineInterpolation`.
- **Ambient chamber gas:** Setting `ambient="ar"` reproduces a vacuum-chamber experiment; as shown by Islam et al. (2023), shock-compressed ambient gas ionises independently of target vaporisation.
- **Monitor long runs:** Use `python scripts/watch_m2c.py <run_dir>` to detect `dt` collapse or thermodynamic stalls early (see [Troubleshooting](troubleshooting.md#m2c-runtime-failures)).

### Reading M2C Output into Stages 2–3

```python
from hvi_emp.materials import get_material
from hvi_emp.solvers.m2c_stage1 import read_ionization_probes, to_plume_state

probes = read_ionization_probes("m2c_oblique/results/ionization_probes.txt")
plume = to_plume_state(probes, get_material("al"))
```

---

## 5. Stage 2: Magnetised Plume Cavity (Idefix & OpenMHD)

Both bridges initialise a Gaussian self-similar plume expanding into a uniform magnetised ambient (e.g., LEO $B_0 = 30\;\mu\text{T}$) and emit analytic Raizer pressure-balance estimates ($R_B$, turnaround time, characteristic frequency) as a verification target.

**Idefix (recommended, spherical GPU MHD):**

```python
from hvi_emp import run_scenario
from hvi_emp.solvers.idefix_stage2 import IdefixConfig, write_problem_directory

sc = run_scenario("Fe", "Al", mass=1e-9, velocity=59e3, eos_model="tillotson", expansion_model="2T")
cfg = IdefixConfig.from_expansion(sc.expansion, B0=3e-5)
out = write_problem_directory(cfg, "cavity_idefix", gpu_arch="BLACKWELL120", mpi=True)
print(out["cmake"])
```

Idefix outputs VTK files directly readable by ParaView and by `read_idefix_vtk` (via `$IDEFIX_DIR/pytools/vtk_io.py`).

**OpenMHD (Cartesian CPU/GPU MHD):**

```python
from hvi_emp.solvers.openmhd_stage2 import OpenMHDConfig, write_model_f90, write_run_notes

cfg = OpenMHDConfig.from_expansion(sc.expansion, B0=3e-5, B_angle_deg=0.0)
write_model_f90(cfg, "openmhd_cavity/model.f90")
write_run_notes(cfg, "openmhd_cavity/RUN.md")    # includes Alfvén -> SI conversion factors
```

---

## 6. Stage 3: Electromagnetic PIC (PIConGPU and WarpX)

Resolving the collisional → collisionless transition epoch directly ($f_{pe} \sim 10^{14}\;\text{Hz}$, $\Delta t \sim 10^{-16}\;\text{s}$) is intractable over metre/nanosecond sensor scales. Both PIC bridges expose the late-plume epoch selection explicitly via `at_frequency` (matching Fletcher & Close 2017):

**WarpX (PICMI script or native inputs):**

```python
from hvi_emp import run_scenario
from hvi_emp.solvers.warpx_stage3 import (
    WarpXEMPConfig, write_picmi_script, write_warpx_inputs,
    load_warpx_probe, compare_with_reduced_model,
)

sc = run_scenario("Fe", "W", mass=1e-16, velocity=50e3)
cfg = WarpXEMPConfig.from_expansion(sc.expansion, at_frequency=916e6)

write_picmi_script(cfg, "warpx_run/warpx_emp.py")
write_warpx_inputs(cfg, "warpx_run/inputs")

# After executing WarpX:
probe = load_warpx_probe("warpx_run/diags", x=0.30, z=0.0)
print(compare_with_reduced_model(probe, sc.emp))
```

Check `cfg.grid()["debye_resolved"]` before running: under-resolved Yee grids experience numerical heating and should be interpreted qualitatively.

**PIConGPU (GPU-native with fixed probe particles):**

```python
from hvi_emp.solvers.picongpu_stage3 import PIConGPUConfig, write_problem_directory

cfg = PIConGPUConfig.from_expansion(sc.expansion, at_frequency=916e6)
out = write_problem_directory(cfg, "picongpu_run")
print(out["build_command"])   # automatically selects -DPRECISION_PIC=precision64Bit when needed
```

Before compiling PIConGPU, check `.param` compatibility with your installed version:

```bash
python scripts/fix_picongpu_params.py picongpu_run --dry-run
```

Comparing the PIC probe trace against `sc.emp` (`debye` vs `calibrated` vs `fletcher` closure) and the Close et al. (2013) 1.9 mV/m measurement directly closes the framework's dominant Stage-3 uncertainty.

---

## 7. Benchmark Case Study: Replicating Fletcher (2021)

`examples/07_fletcher2021_replication.py` generates the full solver suite to replicate Fletcher, *Characterizing Electromagnetic Pulses from Hypervelocity Impact Plasmas* (NRL/MR/6757-20-10,138, 2021):

```bash
python examples/07_fletcher2021_replication.py
python examples/11_fletcher_threshold.py          # quantifies the W -> Al vaporisation threshold gap
```

| Fletcher (2021) Target | Open-Source Bridge | What It Tests |
| :--- | :--- | :--- |
| Figs. 4–5 (W → Al, 12–62 km/s velocity series) | **M2C** (2D axisymmetric + non-ideal Saha) | Vaporisation threshold, plume density, $T_e$, and $\bar{Z}$ |
| Fig. 6 (30° oblique impact) | **M2C** (3D Cartesian) | Downrange ejecta and plasma asymmetry |
| Figs. 6–7 (geomagnetic cavity, $B_\parallel$ and $B_\perp$) | **Idefix** / **OpenMHD** | Cavity radius $R_B$, turnaround time, low-frequency signature |
| Hydrocode → PIC EMP handoff | **PIConGPU** / **WarpX** | Charge-separation radiation and $\delta = \xi\lambda_D$ closure test |

### The 10–20 km/s vs 36 km/s Tungsten Vaporisation Disagreement

Fletcher (2021) reports complete vaporisation of tungsten on aluminium between 10 and 20 km/s using ALEGRA with SESAME + LMD pressure ionisation, whereas classical Ahrens–O'Keefe release waste-heat yields 36 km/s (`examples/11_fletcher_threshold.py`):

- **Shock deposition energy** ($u_p^2 / 2 \ge E_{\rm vap}$) crosses at **14 km/s** (inside Fletcher's 10–20 km/s band).
- **Isentropic release waste heat** retains only ~12% of shock internal energy after decompression, crossing at **36 km/s**.

M2C allows testing this directly at the cheapest velocities (12 and 22 km/s) by toggling continuum lowering:

1. **Run A (`ionisation="ideal"`):** Baseline without continuum lowering.
2. **Run B (`ionisation="non-ideal", depression_model="Ebeling"`):** Tests whether continuum lowering shifts the threshold into the 10–20 km/s band.
3. **Run C (`depression_model="Griem"`):** Tests sensitivity to the IPD model itself.

> **Honest Scope Limits:** Open-source M2C + Idefix/OpenMHD decouples crater formation from the magnetic field (valid while crater plasma $\beta \gg 1$, invalid for in-crater currents) and does not reproduce ALEGRA's proprietary LMD conductivity model bit-for-bit. Expect agreement in physical trends and order of magnitude rather than exact digits.
