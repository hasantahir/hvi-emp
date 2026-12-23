# Multiphysics Waterfall

No single simulation code can resolve a hypervelocity impact from picosecond atomic bonds to microsecond metre-scale electromagnetic radiation:

- **Atomistic MD (LAMMPS)** resolves shock melting, cratering, oblique ejecta, thin-plate / Whipple perforation, and fragment distributions from first principles, but is limited to ~10–40M atoms (~10 nm, ~100 ps).
- **Continuum SPH (`miluphcuda` CUDA SPH & OpenCourant / OpenRadioss SPH)** resolves solid-state cratering, oblique ejecta, and mm/cm thin-plate & Whipple-shield perforation into **true zero-density vacuum** with Tillotson or Mie–Grüneisen + Johnson–Cook strength models, without an artificial Eulerian background gas floor.
- **Multi-material Hydrocodes (M2C)** resolve continuum crater formation, oblique asymmetry, projectile–target mixing, and coupled non-ideal Saha ionisation over microseconds, without kinetic charge separation.
- **MHD (Idefix / OpenMHD)** resolves geomagnetic diamagnetic cavity expansion/collapse and 2D half-space oblique magnetic field-line draping in the collisional magnetised regime (cm–m scales), without kinetic EMP radiation.
- **Electromagnetic PIC (PIConGPU / WarpX)** resolves kinetic charge separation and radiated EMP directly, either from reduced Stage-2 states or directly from M2C handoff clouds (`warpx_from_handoff.py`), at a late-plume epoch where $\omega_{pe}$ and $\lambda_D$ are tractable.

`hvi-emp` bridges these codes through a shared material library, physical unit conversions, and state handoffs so every production deck is initialised consistently from the same impact scenario.

---

## 1. Choosing the Right Solver for Each Stage

Every bridge generates runnable decks and post-processes solver output even when the external binary is not installed.

| Stage | Solver | GPU | Geometry / Physics | When to Use |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **M2C** (default FV) | No (MPI) | 2D axisymmetric or **3D Cartesian** FV, level sets, Tillotson/ANEOS, non-ideal Saha | Oblique impacts, real crater & mixing morphology, coupled continuum ionisation & WarpX handoff |
| **1** | **`miluphcuda`** (`sph` branch) | Yes (CUDA) | 2D / 3D Lagrangian SPH, Tillotson EOS, von Mises plasticity, **true vacuum boundary**, post-process non-ideal Saha | Fletcher Fig. 6 oblique cratering & hot vapor plume into true vacuum without ambient gas drag |
| **1** | **OpenCourant / OpenRadioss** | No (OpenMP) | 3D mm/cm SPH, Johnson–Cook strength, Mie–Grüneisen EOS, tensile spall cutoff | Macroscopic Fraunhofer-style thin-plate & 2-plate Whipple-shield perforation |
| **1** | **LAMMPS** | Yes (Kokkos) | Classical EAM MD (nm scale, 10–100 ps), oblique fly-in, graded 3-shell PML, thin-plate / Whipple | First-principles shock/release, rear perforation spall clouds, fragment size distributions |
| **1** | iSALE (optional) | No (2D serial) | Axisymmetric continuum shock physics | Only if you already have iSALE access and need benchmarked Lagrangian crater volume |
| **2** | **Idefix** (default) | Yes (Kokkos) | Spherical, **2D Cartesian half-space** (`fig6_halfspace`), or 3D Cartesian; ideal + resistive MHD | Spherical diamagnetic cavity (`fig6_parallel`), oblique horizontal-$B_0$ draping (`fig6_halfspace`), or 3D `fig7` |
| **2** | **OpenMHD** | Yes (CUDA Fortran) | Uniform Cartesian ideal MHD | Independent MHD verification or existing OpenMHD builds |
| **3** | **PIConGPU** (default) | Yes (GPU-native) | 2D3V / 3D3V EM PIC, fixed probe particles (`probes_only=True`), native openPMD | Production GPU EMP runs; lossless probe archiving without 80+ GB 3D dumps |
| **3** | **WarpX** | Yes (CUDA build) | 2D-RZ Theta-Implicit (Newton–GMRES) & 3D EM PIC (PICMI or native input) | Direct M2C-to-PIC handoff (`warpx_from_handoff.py`) or Fletcher & Close (2017) setup |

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
- Padded vacuum and lateral margin around the target block, with `standoff_radii=2.5` and `early_frames=12` to capture pre-impact fly-in and early shock breakout cleanly.
- **Graded 3-shell Langevin PML** (`damp = 0.30 → 0.08 → 0.02 ps`) surrounding the target interior plus a **fixed outer cradle** (`setforce 0 0 0`) to eliminate shock reflections from the substrate walls on Kokkos GPUs.
- **Oblique impacts** (`angle_deg` in `[0, 80)°`) with automatic uprange projectile aiming and downrange vacuum padding so the tilted trajectory strikes the target centre cleanly.
- **Kokkos VRAM tuning knobs** (`neighbor_skin`, `include_coord`, `sort_dump`) and extended `MD_SCALES` durations (up to 100 ps at `paper` scale).

### Atomistic Thin-Plate & Whipple-Shield Perforation (`--mode md`)

To simulate nm-scale ballistic perforation with both a front ejecta cone and a rear debris cloud with tumbling spall shards, use `plate_perforation_config(...)` or the end-to-end driver `scripts/run_plate_perforation.py --mode md`:

```bash
# Single atomistic Al thin plate (free rear face, perimeter PML clamp, Kokkos GPU)
python scripts/run_plate_perforation.py --mode md --material Al \
  --velocity-kms 10 --t-prod-ps 20 --outdir runs/plates/md_plate_al

# Two-plate atomistic Whipple shield (front bumper + rear witness plate)
python scripts/run_plate_perforation.py --mode md --material Al \
  --velocity-kms 12 --whipple --t-prod-ps 20 --outdir runs/plates/md_whipple_al
```

Unlike semi-infinite cratering decks, `plate_perforation_config` clamps only the outer lateral perimeter rim so both the front (`+z`) and rear (`-z`) plate faces expand freely into open vacuum, then runs streaming fragment clustering (`convert_dump(..., fragments=True)`) and renders Fraunhofer side-on `md_fragments.mp4` and `md_thermal.mp4` movies via `pvbatch`.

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

For full 2D-RZ mesh handoff to WarpX PIC (Fletcher's waterfall step 2 → 3), run `scripts/m2c_handoff.py` to locate the collisional → collisionless frame (or pass `--time` to select the peak-collisionless frame in ambient-gas M2C runs with explicit collisional-share provenance):

```bash
python scripts/m2c_handoff.py runs/m2c_c20/al_al_v32kms/results --scan-all --time 1.0e-7
python scripts/warpx_from_handoff.py runs/m2c_c20/al_al_v32kms/handoff/plume --ion Al --t-max-transits 0.1
cd runs/m2c_c20/al_al_v32kms/warpx && DISPLAY= OMP_NUM_THREADS=1 mpirun -np 16 python warpx_from_handoff.py
```

---

## 4B. Stage 1C: CUDA SPH (`miluphcuda`, `sph` branch)

Eulerian grid hydrocodes (M2C) require an artificial ambient gas floor (e.g. 100 Pa) because finite-volume Riemann solvers cannot evolve a $10^{12}$ solid-to-vacuum jump; that background gas can decelerate and adiabatically cool the plume before it becomes collisionless. On the repository's **`sph` branch**, `hvi_emp.solvers.miluphcuda_stage1` bridges [`miluphcuda`](https://github.com/christophmschaefer/miluphcuda) (native 2D/3D CUDA SPH) to model solid-to-vapour hypervelocity cratering directly into **true zero-density vacuum** using verified Tillotson EOS constants and von Mises elastic-plastic strength (`SOLID=1`, `VON_MISES_PLASTICITY=1`, `PALPHA_POROSITY=0`).

Because upstream `miluphcuda` does not include ionisation natively, `postprocess_sph_frame()` applies `hvi_emp`'s non-ideal Saha tables (`IonisationTable.Zbar(n_h, T_K)`) locally per particle (matching Fletcher et al., *Phys. Plasmas* **22**, 093504, 2015, Sec. II.A.2). Run an end-to-end 30° oblique Al → Al @ 30 km/s impact, Saha `.vtp`/`.pvd` export, Fletcher Fig. 6 3-panel movie, and Stage-2 Idefix handoff JSON in one command:

```bash
# On the sph branch (or worktree ~/hvi-emp-sph), after scripts/install_miluphcuda.sh:
python scripts/run_miluphcuda_fletcher.py \
  --velocity-kms 30 --angle-deg 30 --ppr 16 --width-radii 18 --depth-radii 10 \
  --t-end-scale 12 --n-outputs 50 --rk-precision 1e-4 \
  --outdir runs/sph_fletcher/al30_oblique30
```

Outputs include `vtp/sph_XXXX.vtp` + `sph.pvd` (ParaView), `fletcher_sph_fig6.{png,mp4}`, `summary.json`, and `idefix_handoff.json`. *(Note: in 2D plane-strain, raw particle mass and `total_charge_C` are per unit out-of-plane metre; `summary.json` also reports `total_charge_3d_equiv_C` scaled by projectile diameter $D$.)*

---

## 4C. Stage 1D: Macroscopic SPH Thin-Plate & Whipple Perforation (`openradioss_plate`)

`hvi_emp.solvers.openradioss_plate` and `scripts/run_plate_perforation.py --mode sph` complement nm-scale atomistic MD with real millimetre-to-centimetre metallic plate and 2-plate Whipple-shield perforation using OpenRadioss / OpenCourant SPH (`/SPHCEL`, `/PROP/SPH`, Johnson–Cook `/MAT/LAW4` with thermal softening, Mie–Grüneisen `/EOS/GRUNEISEN`, and tensile spall cutoff $P_{\min}$, in `kg, mm, ms` units):

```bash
# Macroscopic 60x60x2.5 mm Al thin plate hit by 5 mm Al sphere at 7 km/s
python scripts/run_plate_perforation.py --mode sph --material Al \
  --velocity-kms 7 --plate-width-mm 60 --plate-thickness-mm 2.5 \
  --projectile-mm 5 --dx-mm 0.45 --t-end-ms 0.014 --n-frames 60 \
  --threads 16 --outdir runs/plates/sph_plate_al

# Add --whipple for a 2-plate Whipple bumper + rear witness plate
python scripts/run_plate_perforation.py --mode sph --material Al --whipple \
  --velocity-kms 7 --rear-thickness-mm 2.5 --rear-gap-mm 15 \
  --dx-mm 0.45 --t-end-ms 0.015 --n-frames 60 --threads 16 \
  --outdir runs/plates/sph_whipple_al
```

Built-in Johnson–Cook parameter sets cover `Al` (Al6061-T6), `Cu` (OFHC), and `Fe` (Armco Fe). The driver runs `starter_linux64_gf`, `engine_linux64_gf`, and `anim_to_vtk_linux64_gf`, then renders Fraunhofer side-on `sph_strain.mp4` (`SPHELEM_Plastic_Strain`) and `sph_energy.mp4` (`SPHELEM_Specific_Energy`).

---

## 5. Stage 2: Magnetised Plume Cavity (Idefix & OpenMHD)

Both bridges initialise a Gaussian self-similar plume expanding into a uniform magnetised ambient (e.g., LEO $B_0 = 30\;\mu\text{T}$) and emit analytic Raizer pressure-balance estimates ($R_B$, turnaround time, characteristic frequency) as a verification target.

**Idefix (recommended — spherical cavity, 2D half-space oblique draping, or 3D Cartesian GPU MHD):**

```python
from hvi_emp import run_scenario
from hvi_emp.solvers.idefix_stage2 import (
    IdefixConfig, fletcher_idefix_config, write_problem_directory,
)

# 1. Axisymmetric spherical diamagnetic cavity from a reduced Stage-2 expansion
sc = run_scenario("Fe", "Al", mass=1e-9, velocity=59e3, eos_model="tillotson", expansion_model="2T")
cfg = IdefixConfig.from_expansion(sc.expansion, B0=3e-5)
out = write_problem_directory(cfg, "cavity_idefix", gpu_arch="BLACKWELL120", mpi=True)

# 2. Fletcher Fig. 6 2D half-space: 30 deg oblique plume lifting horizontal B0 off conducting wall y = 0
cfg_hs = fletcher_idefix_config("fig6_halfspace")
write_problem_directory(cfg_hs, "full_chain/idefix_fig6_halfspace", gpu_arch="BLACKWELL120", mpi=False)
```

High-contrast low-$\beta$ cavities default to TVD `Linear` reconstruction, `hll` Riemann solver, and vector-potential constrained transport (`-DIdefix_EVOLVE_VECTOR_POTENTIAL=ON`, preserving $|\nabla\cdot\mathbf{B}| \sim 10^{-16}$). After running a `fig6_halfspace` case, render the 3-panel Fletcher Fig. 6 visualization (density, Saha $\log_{10} n_e$ + exact $\Psi$ magnetic field-line contours, masked plume temperature) and MP4:

```bash
python scripts/render_idefix_fig6.py full_chain/idefix_fig6_halfspace --movie
python scripts/render_idefix_fig6.py full_chain/idefix_fig6_halfspace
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

**PIConGPU (GPU-native 3D3V EM PIC with fixed probe particles):**

```python
from hvi_emp.solvers.picongpu_stage3 import PIConGPUConfig, write_input_set

# Pass probes_only=True on multi-run sweeps to record the 32,768-point probe
# shell without writing 80+ GB of full 3D openPMD field dumps per run.
cfg = PIConGPUConfig.from_expansion(
    sc.expansion, max_cells=256, gpu_memory_GB=32.0, probes_only=True,
)
write_input_set(cfg, "picongpu_run", gpu="RTX5090", picongpu_root="/path/to/picongpu")
```

Before compiling PIConGPU, check `.param` compatibility with your installed version (0.9+ `FieldTmpSolvers` and `species.param` declarations are handled automatically):

```bash
python scripts/fix_picongpu_params.py picongpu_run --dry-run
```

For coupled hydrocode-to-PIC runs, `scripts/warpx_from_handoff.py` generates a WarpX 25.03-compatible 2D-RZ **Theta-Implicit EM** script using `NewtonNonlinearSolver` + `GMRESLinearSolver` (converging unconditionally for $\omega_{pe}\Delta t > 1$), `absorbing_silver_mueller` + `pec` target boundaries, AMReX `blocking_factor=8`-aligned cell counts, and `--t-max-transits` to bound runtime to the radiating RF window.

**Plume-scaling runs (`scripts/warpx_scaling.py`):** RZ electrostatic runs that measure the charge separation $\xi$ and the electron cooling the reduced model has to assume. A half-Gaussian plume with $N = R/\lambda_D$ of 30–240 expands through the 916 MHz resonance on a conducting, optionally biased target. Electrons start on top of ions with no imposed drift.

```bash
python scripts/warpx_scaling.py list                          # sets A-D and F, with estimated GPU hours
python scripts/warpx_scaling.py write A B --out runs/warpx    # benchmark and convergence first
(cd runs/warpx/A_sphere_N30 && python run.py)
python scripts/warpx_scaling.py benchmark runs/warpx/A_*      # against the exact expansion solution
python scripts/warpx_scaling.py analyse runs/warpx/C_* --csv scan.csv
python scripts/warpx_scaling.py shots shots.csv               # set E, from a table of real shots
```

The runs contain no radiation, three-body recombination or ionisation; the field at 0.30 m is computed from the simulated dipole. WarpX needs RZ support and double precision. Checked on a CPU build of WarpX 26.12; not yet run on a GPU.

Comparing the PIC probe trace against `sc.emp` (`debye` vs `calibrated` vs `fletcher` closure via `compare_with_reduced_emp`) and the Close et al. (2013) 1.9 mV/m measurement directly closes the framework's dominant Stage-3 uncertainty.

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
| Fig. 6 (30° oblique solid crater + vacuum ejecta) | **`miluphcuda`** (`sph` branch, CUDA SPH + non-ideal Saha) or **M2C** (3D) | Oblique crater, subsurface shock, downrange plasma plume into true vacuum |
| Fig. 6 (oblique plume horizontal-$B_0$ draping) | **Idefix** (`fig6_halfspace`, `scripts/render_idefix_fig6.py`) | Conducting wall at $y=0$, horizontal field draping, evacuated cavity |
| Figs. 6–7 (geomagnetic cavity, $B_\parallel$ and $B_\perp$) | **Idefix** (`fig6_parallel`, `fig7_perpendicular`) / **OpenMHD** | Cavity radius $R_B$, turnaround time, low-frequency signature |
| Hydrocode → PIC EMP handoff | **PIConGPU** / **WarpX** (`m2c_handoff.py` → `warpx_from_handoff.py`) | Charge-separation radiation and $\delta = \xi\lambda_D$ closure test |

---

## 8. Unattended Multi-Day Campaigns (`scripts/campaign_queue.py`)

For workstation campaigns mixing CPU MPI/OpenMP jobs (M2C, WarpX, OpenCourant SPH) with exclusive GPU jobs (LAMMPS Kokkos, `miluphcuda`, Idefix, PIConGPU), `scripts/campaign_queue.py` provides a lock-safe, resource-aware DAG scheduler that checks physical CPU budget, `nvidia-smi` GPU exclusivity, and free disk space before launching each job:

```bash
# Initialize a campaign queue
python scripts/campaign_queue.py init campaign.json --log-dir runs/logs

# Queue independent or dependent jobs (safe to run while the daemon is live)
python scripts/campaign_queue.py add campaign.json \
  --id sph_al30 --cmd "python scripts/run_miluphcuda_fletcher.py ..." \
  --cpus 2 --gpu-exclusive --priority 14

python scripts/campaign_queue.py add campaign.json \
  --id mhd_al30 --cmd "python run_idefix.py" \
  --cpus 2 --gpu-exclusive --after sph_al30 --priority 12

# Run unattended inside tmux (stays alive for live additions)
python scripts/campaign_queue.py run campaign.json \
  --poll 30 --max-cpus 32 --min-free-gb 30 --keep-alive

# Inspect live status, retry failed jobs, or cancel superseded jobs
python scripts/campaign_queue.py status campaign.json
python scripts/campaign_queue.py retry campaign.json <job_id>
python scripts/campaign_queue.py cancel campaign.json <job_id>
```

Use `--allow-failed-dep` on downstream handoff jobs when an upstream hydrocode run (such as M2C) aborted late after already writing usable frames.

### The 10–20 km/s vs 36 km/s Tungsten Vaporisation Disagreement

Fletcher (2021) reports complete vaporisation of tungsten on aluminium between 10 and 20 km/s using ALEGRA with SESAME + LMD pressure ionisation, whereas classical Ahrens–O'Keefe release waste-heat yields 36 km/s (`examples/11_fletcher_threshold.py`):

- **Shock deposition energy** ($u_p^2 / 2 \ge E_{\rm vap}$) crosses at **14 km/s** (inside Fletcher's 10–20 km/s band).
- **Isentropic release waste heat** retains only ~12% of shock internal energy after decompression, crossing at **36 km/s**.

M2C allows testing this directly at the cheapest velocities (12 and 22 km/s) by toggling continuum lowering:

1. **Run A (`ionisation="ideal"`):** Baseline without continuum lowering.
2. **Run B (`ionisation="non-ideal", depression_model="Ebeling"`):** Tests whether continuum lowering shifts the threshold into the 10–20 km/s band.
3. **Run C (`depression_model="Griem"`):** Tests sensitivity to the IPD model itself.

> **Honest Scope Limits:** Open-source M2C + Idefix/OpenMHD decouples crater formation from the magnetic field (valid while crater plasma $\beta \gg 1$, invalid for in-crater currents) and does not reproduce ALEGRA's proprietary LMD conductivity model bit-for-bit. Expect agreement in physical trends and order of magnitude rather than exact digits.
