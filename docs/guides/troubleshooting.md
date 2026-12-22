# Troubleshooting

Quick symptom-to-fix index for Python setup, production solver builds, GPU/MPI runtime failures, and ParaView rendering.

---

## 1. Python Environment & `doctor`

### `doctor` hangs during self-test

- **Cause:** On Linux, importing MPI-backed Python bindings (`lammps` or `pywarpx`) during the solver check initialises Open MPI/MPICH background threads. When `doctor`'s subsequent self-test spawns a `ProcessPoolExecutor` using `fork`, the forked child deadlocks on inherited MPI locks and ignores `Ctrl-C`.
- **Fix:** Run `doctor` with single-worker mode:
  ```bash
  HVI_EMP_WORKERS=1 python -m hvi_emp doctor
  ```
  If a session is already stuck, terminate it from another terminal with `pkill -9 -f "hvi_emp doctor"`.

### `ImportError: attempted relative import with no known parent package`

- **Cause:** Running a package module directly (`python hvi_emp/solvers/lammps_stage1.py`).
- **Fix:** Invoke as a module from the repository root: `python -m hvi_emp.solvers.lammps_stage1 --help`.

### `ValueError: unconverted data remains: .4.0` on `import lammps`

- **Cause:** Upstream conda-forge LAMMPS packaging ships 5-component version strings (e.g., `2025.7.22.4.0`), which break `lammps/__init__.py`'s 3-part `strptime` parser.
- **Fix:** Inside `hvi_emp`, always import through `hvi_emp.solvers.import_lammps()`, which patches metadata parsing automatically. Outside `hvi_emp`, either use the PyPI wheel (`pip install lammps mpich`) or set `__version__ = 0` at the end of `$CONDA_PREFIX/lib/python*/site-packages/lammps/__init__.py`.

### `Abort(...): Fatal error in internal_Comm_size: Invalid communicator`

- **Cause:** Mixed MPICH and Open MPI libraries in the same conda environment (commonly triggered by installing `petsc` alongside `lammps`).
- **Fix:** Diagnose with `python -c "from hvi_emp.solvers import mpi_conflict; print(mpi_conflict())"`. Pin a single MPI family (`conda install -c conda-forge "mpi=*=openmpi"`) or move M2C into a separate environment.

### `pip install pywarpx` returns HTTP 404

- **Cause:** There is no `pywarpx` distribution on PyPI.
- **Fix:** Install WarpX from conda-forge (`conda create -n warpx -c conda-forge warpx`, CPU-only), Spack (`spack install warpx +python compute=cuda`), or CMake from `BLAST-WarpX/warpx` (see [Installation](../getting-started/installation.md#56-warpx-stage-3-electromagnetic-pic)).

### Results do not update after editing a `Material`

- **Cause:** `phase_thresholds`, `spinodal_volume`, and Saha ionisation tables are cached by material name.
- **Fix:** Restart the Python process or assign a distinct `name` to the modified `Material`.

---

## 2. Physics Warnings & Expected Exceptions

| Message | Meaning & Action |
| :--- | :--- |
| `ValueError: No vapour produced by this impact` | Low-level `simulate_expansion` was called below the complete-vaporisation threshold. Use `run_scenario` (which returns `expansion=None` with a warning), raise impact speed, or use a lower-threshold target (`Dolomite`). |
| `no collisional->collisionless transition inside the integration window` | Increase `t_end` (10–100×) for large or slow plumes. |
| `RuntimeWarning: particle velocity ... exceeds the validated linear Us-Up range` | Expected above ~30 km/s with `eos_model="linear"`. Switch to `eos_model="tillotson"` or supply a `TabularEOS` (SESAME/ANEOS). |
| `Gamma = ... > 1: the plasma starts strongly coupled` | Informational. Raise `plume_expansion_factor` to hand off later at lower density, and check sensitivity. |
| `emission_at_frequency` returns `reached: False` | The plume never passes through the resonant $n_e$ for that frequency during `[t0, t_end]`. Extend `t_end` for lower frequencies. |

---

## 3. M2C Build & Runtime Failures

### Build failures on conda-forge

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `Could not find Eigen3 compatible with version 3.3 (found 5.0.1)` | Conda installed Eigen 5.x | `conda install -c conda-forge "eigen=3.4.*" -y` and wipe `~/src/m2c/build` before re-running `cmake ..` |
| `bison: No such file or directory` | Parser generator missing | `conda install -c conda-forge bison flex -y` |
| `Utils.cpp: fatal error: version.h: No such file or directory` | Out-of-source build writes `version.h` into `build/`, not source root | Run `make -C ~/src/m2c/build VersionHeader`, then `ln -sf ~/src/m2c/build/version.h ~/src/m2c/version.h`, then `make -C ~/src/m2c/build -j16` |
| `Cannot find PETSc` | `PETSC_DIR` unset | `export PETSC_DIR=$CONDA_PREFIX` |

### M2C runtime failures

1. **Abort with `Signal 6 (SIGABRT)` in `VarFcnTillot::getTemperature`:**
   - *Cause:* Upstream M2C's Tillotson EOS asserts when a vaporised, low-density cell falls below the condensed reference curve.
   - *Fix:* Apply and self-test the repository patch, then rebuild:
     ```bash
     python scripts/patch_m2c_tillotson.py "$M2C_HOME" --apply
     make -C "$M2C_HOME" -j16
     python scripts/patch_m2c_tillotson.py "$M2C_HOME" --selftest
     ```

2. **`AtomicIonizationData.cpp:218: Assertion 'expmin<expmax' failed`:**
   - *Cause:* `CubicSplineInterpolation` cannot build a spline over a single ground-state level (`E = 0`).
   - *Fix:* Keep `PartitionFunctionEvaluation = OnTheFly` (default in `m2c_stage1.py`) unless you supply full multi-level NIST excitation tables in `AtomicData/E_*` and `g_*`.

3. **Zero ionisation (`rmax = 0`) or nonsense `Zbar`:**
   - *Cause:* `#` comments inside `AtomicData/I_<Z>.txt` cause M2C's `file >> double` loop to fill the table with zeros, or `E_<Z>_<r>.txt` / `g_<Z>_<r>.txt` files are missing.
   - *Fix:* Let `write_problem_directory()` generate all three numeric-only file sets; keep human notes only in `AtomicData/README.txt`.

4. **Silent `dt` collapse (`dt < 1e-13 s`, wall-clock stalls):**
   - *Cause:* High-speed interface cells or stiff Tillotson/Saha transients drive explicit CFL step collapse.
   - *Fix:* Monitor runs with `python scripts/watch_m2c.py <run_dir>`, verify the Tillotson patch is active, and check whether `cells_per_radius` or the ambient vacuum density floor (`rho_min`) is too aggressive.

---

## 4. GPU, CUDA, and Kokkos (LAMMPS / Idefix / PIConGPU)

### `nvcc fatal: Unsupported gpu architecture 'compute_120'` (RTX 50-series)

- **Cause:** CUDA toolkit is older than 12.8 (e.g., system CUDA 12.0).
- **Fix:** `conda install -c conda-forge cuda-toolkit=12.9 -y` and verify `nvcc --version` reports ≥ 12.8 before configuring CMake or `pic-build`.

### `Cannot use -kokkos on without KOKKOS installed`

- **Cause:** `lmp` on `PATH` is a CPU-only build (the conda-forge `lammps` default without `cuda*`).
- **Fix:** Point explicitly to your Kokkos CUDA build (e.g., `~/src/lammps/build/lmp`) or install a CUDA variant (`conda install -c conda-forge "lammps=*=cuda*"`).

### Kokkos GPU OOM allocating `neighlist:neighbors`

- **Cause:** At `paper` scale (~11.2M atoms), `neighbor 2.0 bin` plus a full neighbor list (triggered by `compute coord`) can exceed 24–32 GB GPU VRAM when combined with Kokkos device buffers.
- **Fix:**
  1. Check `nvidia-smi` to confirm no other process is occupying GPU memory.
  2. In `full_chain/md/in.impact`, tighten the neighbor skin: change `neighbor 2.0 bin` to `neighbor 1.0 bin`.
  3. If memory is still tight, remove `compute coord` and `c_coord` from the `dump` line (not used by `lammps_postprocess.py`, which computes temperature and fragments from coordinates and velocities).

### `Fix MINIMIZE/kk not compatible with Kokkos communication` warnings

- **Cause:** Harmless Kokkos warning during the initial energy-minimisation (`minimize`) step before NVE dynamics begin.
- **Fix:** No action needed; once `run` begins, Kokkos runs fully on the GPU.

### Idefix aborts on Blackwell RTX 50-series with `Unknown device in cuda warp per sm allocation granularity`

- **Cause:** Idefix 2.3.0 ships Kokkos 4.5, which predates Blackwell `sm_120` warp-allocation tables.
- **Fix:** Update Idefix's bundled Kokkos submodule to ≥ 4.7, wipe `CMakeCache.txt`/`CMakeFiles`, and configure with `-DKokkos_ARCH_BLACKWELL120=ON -DIdefix_RECONSTRUCTION=Linear -DIdefix_EVOLVE_VECTOR_POTENTIAL=ON`:
  ```bash
  git -C ~/src/idefix/src/kokkos fetch --tags
  git -C ~/src/idefix/src/kokkos checkout 4.7.04
  ```

### PIConGPU build errors on duplicate `UsedParticle*` declarations, `FieldTmpSolvers`, or missing `openPMD` MPI

- **Duplicate `UsedParticle*`:** Newer PIConGPU versions define `UsedField2Particle`, `UsedParticleCurrentSolver`, `UsedParticlePusher`, and `UsedParticleShape` in `species.param`. Run `python scripts/fix_picongpu_params.py <pic_dir>` before `pic-build`.
- **`FieldTmpSolvers` undefined (PIConGPU 0.9+):** Fixed in `picongpu_stage3.py` (`fileOutput.param` now emits `FieldTmpSolvers`); regenerate the case or pass `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` when building with CMake 4.x.
- **`--openPMD.period` unrecognised:** Occurs when `openPMD-api` was built without MPI (`nompi` ADIOS2) so `find_package(openPMD COMPONENTS MPI)` silently skipped it. Install MPI-enabled `openpmd-api` + `adios2` (`mpi_openmpi*`) and pass `-DPIC_USE_openPMD=ON` to `pic-build`.
- **Disk filling on 3D `.bp` dumps:** Set `probes_only=True` in `PIConGPUConfig.from_expansion(...)` and archive probes to compressed `.npz` right after each run.

### WarpX 25.03 RZ Implicit Handoff Errors (`warpx_from_handoff.py`)

- **`domain size not divisible by blocking_factor`:** Fixed in `warpx_handoff.py` (`nr`, `nz` now round up to multiples of `8`, preserving `dx`).
- **`PML are not implemented in RZ geometry with FDTD`:** Fixed in `warpx_handoff.py` (sets native `boundary.field_lo = ["none", "absorbing_silver_mueller"]`, `boundary.field_hi = ["absorbing_silver_mueller", "pec"]`).
- **`AttributeError: 'Simulation' object has no attribute 'particles'`:** Fixed in `warpx_handoff.py` (uses `pywarpx.particle_containers.ParticleContainerWrapper(name).add_particles(...)`).
- **`Picard solver failed to converge` (period-2 oscillation when $\omega_{pe}\Delta t > 1$):** Fixed in `warpx_handoff.py` (uses `NewtonNonlinearSolver` + `GMRESLinearSolver`, which converges in ~2–3 Newton steps per timestep). Pass `--t-max-transits 0.1` when only the radiating RF window (~1–2 µs) is needed.

### `miluphcuda` CUDA SPH build or input errors (`sph` branch)

- **`/usr/local/cuda-12.8/bin/nvcc: not found` or missing `libconfig.h`:** Upstream `miluphcuda`'s `Makefile` hardcodes `/usr/local/cuda-12.8` and system HDF5/libconfig paths. Install `libconfig` (`conda install -c conda-forge libconfig -y`) and build with `bash scripts/install_miluphcuda.sh --dim 2 --arch sm_120`.
- **`#error You cannot choose VON_MISES_PLASTICITY and COLLINS_PLASTICITY_SIMPLE` or `ERROR in input file, particle no. 1`:** Upstream `include/parameter.h` enables `COLLINS_PLASTICITY_SIMPLE 1` and `PALPHA_POROSITY 1` by default (adding extra porosity input columns). `scripts/install_miluphcuda.sh` automatically disables both for solid-metal Tillotson impacts, matching `miluphcuda_stage1.py`'s exact 13-column (2D) / 20-column (3D) `src/io.cu` ASCII layout.

---

## 5. ParaView & Video Assembly

### Black frames from `pvbatch`

- **Cause:** Either (a) missing/stale `.pvd` index files, or (b) empty scalar fields in the data.
- **Fix:** Run the ParaView-free pre-flight diagnostic and repair tools:
  ```bash
  python scripts/check_render_data.py full_chain
  python scripts/repair_pvd.py full_chain          # rebuilds missing .pvd without touching frames
  python scripts/quicklook.py --run-dir full_chain # confirms non-empty field data
  ```

### `ffmpeg` missing or fails with `Unknown encoder 'libx264'` / shared-library errors

- **Cause:** ParaView/solver conda environments pin media libraries that conflict with GPL `ffmpeg`/`x264`.
- **Fix:** Install `ffmpeg` in an isolated environment (`conda create -n ffmpeg-env -c conda-forge "ffmpeg=*=gpl_*" x264 -y`) and let `scripts/pipeline.sh` auto-discover it—or pass `--ffmpeg-env ffmpeg-env` / `--ffmpeg /path/to/ffmpeg` explicitly.

### `Authorization required` spam from `lmp` or `pvbatch` over SSH

- **Cause:** Forwarded X11 `DISPLAY` variable pointing to an unauthenticated display.
- **Fix:** Prefix with `DISPLAY=` for `lmp`, and pass `--force-offscreen-rendering` to `pvbatch`.
