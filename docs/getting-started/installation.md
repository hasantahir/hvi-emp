# Installation

`hvi-emp` has two installation tiers:

1. **Core reduced framework** — Pure Python (`numpy`, `scipy`, `pyyaml`). Runs anywhere (Linux, macOS, Windows) in seconds and can generate input decks for every external solver without installing those solvers.
2. **Optional production solvers & visualization** — External C++/Fortran/CUDA codes (`LAMMPS`, `M2C`, `miluphcuda`, `OpenCourant`/`OpenRadioss`, `Idefix`, `OpenMHD`, `PIConGPU`, `WarpX`) plus `ParaView` and `ffmpeg` for headless 3D rendering.

---

## 1. Core Python Environment

Create a dedicated conda/mamba environment (Python 3.10–3.12 recommended):

```bash
conda create -n hvi -c conda-forge python=3.11 numpy scipy pyyaml matplotlib pytest -y
conda activate hvi
```

Install `hvi-emp` in editable mode using `--no-deps` so `pip` does not overwrite conda-forge's compiled NumPy/SciPy libraries:

```bash
pip install -e . --no-deps
```

Optional Python extras for workflow orchestration and post-processing:

```bash
pip install openpmd-api picmistandard      # WarpX / PIConGPU openPMD output & PICMI scripts
pip install hydra-core                     # structured YAML experiment sweeps
pip install pyvista                        # optional Python VTK inspection
```

Verify the installation:

```bash
HVI_EMP_WORKERS=1 python -m hvi_emp doctor
python -m hvi_emp validate
```

> **Note on `HVI_EMP_WORKERS=1`:** When MPI-backed Python modules (`lammps`, `pywarpx`) are installed in the same environment, running `doctor` with `HVI_EMP_WORKERS=1` prevents `ProcessPoolExecutor` from forking after MPI initialisation. See [Troubleshooting](../guides/troubleshooting.md#doctor-hangs-during-self-test).

---

## 2. Package Manager & MPI Discipline

If you install compiled solvers via conda, follow two rules to prevent broken environments:

1. **Use `libmamba` or `micromamba`.** Modern conda (≥ 23.10) uses `libmamba` by default. On older installations, either enable it (`conda config --set solver libmamba`) or bootstrap a standalone micromamba binary via `scripts/install_solvers.sh --bootstrap-mamba`.
2. **Never mix MPICH and Open MPI in one environment.** Installing `petsc` (for M2C) next to `lammps` can silently pull Open MPI for one and MPICH for the other, causing `Invalid communicator` aborts at runtime. Pin a single MPI family (`conda install -c conda-forge "mpi=*=openmpi"`) or keep M2C in its own environment. Check for mismatches at any time:

```bash
python -c "from hvi_emp.solvers import mpi_conflict; print(mpi_conflict())"
```

---

## 3. GPU Toolchain & Compute Capability

If you are building GPU solvers from source, verify your CUDA toolkit version first:

```bash
which nvcc && nvcc --version
nvidia-smi
```

**Blackwell GPUs (RTX 5080/5090, RTX PRO 6000, `sm_120`) require CUDA Toolkit ≥ 12.8.** Earlier toolkits (e.g. Ubuntu's default CUDA 12.0) cannot target `sm_120`. Install CUDA 12.9 directly into your conda environment without touching system packages:

```bash
conda install -c conda-forge cuda-toolkit=12.9 -y
```

Target flags by GPU architecture (`python -m hvi_emp doctor` prints the exact flags for your hardware):

| GPU | Compute Cap | LAMMPS / Idefix (Kokkos) | `miluphcuda` | PIConGPU | WarpX | OpenMHD (`nvfortran`) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| V100 | 70 | `Kokkos_ARCH_VOLTA70` | `sm_70` | `cuda:70` | `AMReX_CUDA_ARCH=7.0` | `-gpu=cc70` |
| A100 / A30 | 80 | `Kokkos_ARCH_AMPERE80` | `sm_80` | `cuda:80` | `AMReX_CUDA_ARCH=8.0` | `-gpu=cc80` |
| RTX A5000 / 3090 | 86 | `Kokkos_ARCH_AMPERE86` | `sm_86` | `cuda:86` | `AMReX_CUDA_ARCH=8.6` | `-gpu=cc86` |
| L40 / RTX 4090 | 89 | `Kokkos_ARCH_ADA89` | `sm_89` | `cuda:89` | `AMReX_CUDA_ARCH=8.9` | `-gpu=cc89` |
| H100 / H200 | 90 | `Kokkos_ARCH_HOPPER90` | `sm_90` | `cuda:90` | `AMReX_CUDA_ARCH=9.0` | `-gpu=cc90` |
| B200 | 100 | `Kokkos_ARCH_BLACKWELL100` | `sm_100` | `cuda:100` | `AMReX_CUDA_ARCH=10.0` | `-gpu=cc100` |
| **RTX 5080 / 5090** | **120** | `Kokkos_ARCH_BLACKWELL120` | `sm_120` | `cuda:120` | `AMReX_CUDA_ARCH=12.0` | `-gpu=cc120` |

> **Blackwell note:** `sm_120` (consumer/workstation Blackwell GB202/GB203) is distinct from `sm_100` (datacentre B200). Use `BLACKWELL120` / `cuda:120` / `12.0` for RTX 50-series GPUs.

---

## 4. Automated Solver Installer

An idempotent, non-root helper script installs and configures the optional solvers into `$HOME/src` (override via `HVI_SRC_DIR`) and writes environment variables to `$HOME/.hvi_emp_solvers.env`:

```bash
scripts/install_solvers.sh --dry-run            # inspect planned actions
scripts/install_solvers.sh m2c idefix openmhd   # install specific solvers
source ~/.hvi_emp_solvers.env
```

The sections below document the manual build steps and known build requirements for each solver.

---

## 5. Production Solvers

### 5.1 M2C — Stage 1 Multi-Material Hydrocode + Non-Ideal Saha (CPU/MPI)

M2C (GPLv3, [github.com/kevinwgy/m2c](https://github.com/kevinwgy/m2c)) is the default Stage-1 continuum hydrocode. It supports 2D axisymmetric and 3D oblique impacts with coupled non-ideal Saha ionisation.

**Prerequisites in conda** (note `eigen=3.4.*`, since M2C's CMake rejects Eigen 5.x, and `bison`/`flex` for its input parser):

```bash
conda install -c conda-forge petsc openmpi cmake "eigen=3.4.*" bison flex -y
export PETSC_DIR=$CONDA_PREFIX
```

**Clone, build, and apply the Tillotson stability patch:**

```bash
git clone https://github.com/kevinwgy/m2c.git ~/src/m2c
mkdir -p ~/src/m2c/build && cd ~/src/m2c/build
cmake ..
make -j16 VersionHeader
ln -sf ~/src/m2c/build/version.h ~/src/m2c/version.h
make -j16
export M2C_HOME=~/src/m2c/build
```

Apply and verify `hvi-emp`'s Tillotson EOS stability patch (prevents `Signal 6` aborts in low-density vaporised cells):

```bash
python scripts/patch_m2c_tillotson.py "$M2C_HOME" --apply
make -C "$M2C_HOME" -j16
python scripts/patch_m2c_tillotson.py "$M2C_HOME" --selftest
```

Verify the M2C input grammar against the cloned source:

```bash
python -m hvi_emp.solvers.m2c_stage1 --check ~/src/m2c
```

> **`M2C_HOME` vs source path:** `M2C_HOME` must point to the build directory containing the `m2c` binary (`~/src/m2c/build`), while `--check` reads `IoData.cpp` in the source tree (`~/src/m2c`).

---

### 5.2 LAMMPS — Stage 1 Molecular Dynamics (CPU/MPI & Kokkos CUDA)

**Option A — Prebuilt conda-forge package (CPU or CUDA):**

```bash
conda install -c conda-forge "lammps=*=*mpi_openmpi*" -y   # CPU MPI
# or for Ampere/Ada GPUs (note: conda-forge CUDA builds use a fixed PTX target):
conda install -c conda-forge "lammps=*=cuda*" -y
```

`hvi_emp.solvers.import_lammps()` automatically works around LAMMPS's upstream conda-forge metadata bug (`ValueError: unconverted data remains: .4.0`).

**Option B — Native Kokkos CUDA build from source (recommended for RTX 5090 / Blackwell):**

```bash
git clone -b stable --depth 1 https://github.com/lammps/lammps.git ~/src/lammps
cmake -S ~/src/lammps/cmake -B ~/src/lammps/build \
  -D CMAKE_BUILD_TYPE=Release \
  -D BUILD_MPI=ON \
  -D PKG_MANYBODY=ON \
  -D PKG_KOKKOS=ON \
  -D Kokkos_ENABLE_CUDA=ON \
  -D Kokkos_ENABLE_OPENMP=ON \
  -D Kokkos_ARCH_BLACKWELL120=ON \
  -D CMAKE_CXX_COMPILER=~/src/lammps/lib/kokkos/bin/nvcc_wrapper
cmake --build ~/src/lammps/build -j16
```

Verify Kokkos GPU support:

```bash
~/src/lammps/build/lmp -k on g 1 -h | head -n 6
```

---

### 5.3 Idefix — Stage 2 Magnetised Plume Cavity (CPU & Kokkos CUDA)

Idefix bundles Kokkos as a git submodule (`--recurse-submodules` is required) and compiles per problem directory:

```bash
git clone --recurse-submodules https://github.com/idefix-code/idefix.git ~/src/idefix
export IDEFIX_DIR=~/src/idefix
```

**Blackwell GPUs (RTX 50-series, `sm_120`) require Kokkos ≥ 4.7.** Idefix 2.3.0 bundles Kokkos 4.5, which aborts at runtime on `sm_120` with `Unknown device in cuda warp per sm allocation granularity`. Bump the bundled submodule before configuring (also done automatically by `scripts/install_solvers.sh idefix`):

```bash
git -C ~/src/idefix/src/kokkos fetch --tags
git -C ~/src/idefix/src/kokkos checkout 4.7.04
```

Build inside any problem directory generated by `hvi_emp.solvers.idefix_stage2` (high-contrast cavities default to TVD `Linear` reconstruction + `hll` Riemann solver + vector-potential constrained transport):

```bash
cd cavity_run
cmake "$IDEFIX_DIR" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DIdefix_MHD=ON \
  -DIdefix_RECONSTRUCTION=Linear \
  -DIdefix_EVOLVE_VECTOR_POTENTIAL=ON \
  -DKokkos_ENABLE_CUDA=ON \
  -DKokkos_ARCH_BLACKWELL120=ON
make -j16
./idefix
```

---

### 5.4 OpenMHD — Stage 2 Alternative MHD Solver (Fortran/MPI & CUDA Fortran)

OpenMHD builds in place inside each problem directory (`a.out` serial, `ap.out` MPI):

```bash
git clone https://github.com/zenitani/OpenMHD.git ~/src/OpenMHD
export OPENMHD=~/src/OpenMHD
cd "$OPENMHD/2D_basic" && make
```

The `*_gpu` problem directories use CUDA Fortran (`.cuf`) and require `nvfortran` and `nvshmem` from the NVIDIA HPC SDK.

---

### 5.5 PIConGPU — Stage 3 GPU-Native Electromagnetic PIC

PIConGPU (GPLv3, [github.com/ComputationalRadiationPhysics/picongpu](https://github.com/ComputationalRadiationPhysics/picongpu)) requires Boost, CMake, MPI, CUDA, and openPMD-api/ADIOS2:

```bash
git clone https://github.com/ComputationalRadiationPhysics/picongpu.git ~/src/picongpu
export PICSRC=~/src/picongpu
export PATH=$PICSRC/bin:$PATH
export PIC_EXAMPLES=$PICSRC/share/picongpu/examples
export PIC_BACKEND="cuda"
```

After generating a case directory with `hvi_emp.solvers.picongpu_stage3`, verify `.param` compatibility against your PIConGPU release and build with 64-bit precision (required because 20–50 km/s ion drift has $\gamma - 1 \sim 10^{-9}$, below float32 epsilon):

```bash
python scripts/fix_picongpu_params.py full_chain/pic --dry-run
pic-build -b "cuda:120" -c "-DPRECISION_PIC=precision64Bit"
```

---

### 5.6 WarpX (Stage 3 Electromagnetic PIC)

> **No PyPI wheel:** `pip install pywarpx` does not exist on PyPI (returns HTTP 404). The `pywarpx` module comes from a conda-forge, Spack, or CMake build of `BLAST-WarpX/warpx`.

**Route A — conda-forge (CPU-only, fastest setup):**

The conda-forge `warpx` package is **CPU-only** (no CUDA support; see `warpx-feedstock` issue #89). Install it in an isolated environment to avoid dependency conflicts:

```bash
conda create -n warpx -c conda-forge warpx -y
```

**Route B — CMake from source with CUDA (GPU):**

```bash
git clone https://github.com/BLAST-WarpX/warpx.git ~/src/warpx
cmake -S ~/src/warpx -B ~/src/warpx/build \
  -DWarpX_COMPUTE=CUDA \
  -DAMReX_CUDA_ARCH=12.0 \
  -DWarpX_PYTHON=ON \
  -DWarpX_DIMS="2;3"
cmake --build ~/src/warpx/build -j16
```

**Route C — Spack with CUDA:**

```bash
spack install warpx +python compute=cuda
spack load warpx +python
```

---

### 5.7 `miluphcuda` — Stage 1 CUDA SPH (`sph` branch)

[`miluphcuda`](https://github.com/christophmschaefer/miluphcuda) (GPLv3, Schaefer et al., *A&A* **590**, A19, 2016) is a native 2D/3D CUDA Smoothed Particle Hydrodynamics solver with Tillotson EOS in SI units, von Mises elastic-plastic strength, and a true zero-density vacuum boundary.

The `miluphcuda` bridge, installer, and end-to-end Fletcher runner live on the repository's `sph` branch (`git checkout sph` or a separate worktree `git worktree add ~/hvi-emp-sph sph`). Build it cleanly for your GPU using the automated installer (which installs `libconfig` into the active conda environment, disables conflicting rock-porosity/Collins macros in `include/parameter.h`, enables `SOLID=1`, `VON_MISES_PLASTICITY=1`, `INTEGRATE_ENERGY=1`, `INTEGRATE_DENSITY=1`, `HDF5IO=1`, and overrides upstream's hardcoded CUDA/HDF5 Makefile paths):

```bash
conda install -c conda-forge libconfig -y
bash scripts/install_miluphcuda.sh --dim 2 --arch sm_120   # or --dim 3
export MILUPHCUDA_BIN=$HOME/src/miluphcuda/miluphcuda
```

---

### 5.8 OpenCourant / OpenRadioss — Macroscopic SPH Thin-Plate & Whipple Perforation

Macroscopic millimetre-to-centimetre thin-plate and 2-plate Whipple-shield perforation (`hvi_emp.solvers.openradioss_plate`, `scripts/run_plate_perforation.py --mode sph`) uses OpenRadioss / OpenCourant Linux64 prebuilt binaries (`starter_linux64_gf`, `engine_linux64_gf`, `anim_to_vtk_linux64_gf`) with Johnson–Cook strength (`/MAT/LAW4`) and Mie–Grüneisen EOS (`/EOS/GRUNEISEN`).

Install the prebuilt OpenRadioss Linux64 release (e.g. under `~/src/OpenRadioss` or `$OPENRADIOSS_PATH`) and ensure `starter_linux64_gf`, `engine_linux64_gf`, and `anim_to_vtk_linux64_gf` are discoverable on `PATH` or via `OPENRADIOSS_EXEC_DIR` / `RAD_CFG_PATH`.

---

### 5.9 iSALE — Stage 1 Optional Continuum Hydrocode

iSALE requires an academic licence request ([isale-code.github.io/access.html](https://isale-code.github.io/access.html)). If you already have access, put `iSALE2D` on `PATH` or set `ISALE` to its prefix; otherwise use **M2C** (§5.1) or **`miluphcuda`** (§5.7).

---

## 6. Visualization: ParaView and Isolated `ffmpeg-env`

Install ParaView (includes headless `pvbatch`) into your primary environment or use the system package:

```bash
conda install -c conda-forge paraview -y
```

**Encoding movies (`libx264`) without breaking ParaView:** ParaView and scientific solver stacks frequently pin legacy media libraries that conflict with GPL-enabled `ffmpeg`/`libx264`. Create a small dedicated environment for `ffmpeg`:

```bash
conda create -n ffmpeg-env -c conda-forge "ffmpeg=*=gpl_*" x264 -y
```

Verify that it encodes with `libx264`:

```bash
env -u LD_LIBRARY_PATH ~/.conda/envs/ffmpeg-env/bin/ffmpeg -hide_banner -encoders | grep libx264
```

`scripts/pipeline.sh` automatically discovers a sibling `ffmpeg-env` environment (or accepts `--ffmpeg-env <name>` / `--ffmpeg /path/to/ffmpeg`) and isolates `LD_LIBRARY_PATH` during movie assembly while running `pvbatch` from your render environment.

---

## 7. Persisting Environment Variables

Add your solver paths to `~/.hvi_emp_solvers.env` and source it from `~/.bashrc`:

```bash
export M2C_HOME=$HOME/src/m2c/build
export IDEFIX_DIR=$HOME/src/idefix
export OPENMHD=$HOME/src/OpenMHD
export PICSRC=$HOME/src/picongpu
export MILUPHCUDA_BIN=$HOME/src/miluphcuda/miluphcuda
export PATH=$PICSRC/bin:$PATH
```

Run a final health check:

```bash
HVI_EMP_WORKERS=1 python -m hvi_emp doctor
```
