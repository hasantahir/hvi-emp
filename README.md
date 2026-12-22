# HVI-EMP

**Hypervelocity Impact Plasma and Electromagnetic Pulse Modelling Framework**

`hvi-emp` models the full physical chain from hypervelocity micrometeoroid or orbital-debris impact (5–72 km/s) on spacecraft surfaces to shock vaporisation, expanding plasma plume dynamics, geomagnetic cavity formation, electromagnetic pulse (EMP) radiation, and spacecraft surface/circuit coupling.

The framework combines two complementary layers:

1. **A self-contained reduced-physics chain** in pure Python (NumPy + SciPy) that runs a complete four-stage scenario in under a second for parameter sweeps, scaling laws, and uncertainty bracketing.
2. **Production solver bridges** that initialise, run, and post-process high-fidelity codes—**LAMMPS** (atomistic MD, including oblique impacts and thin-plate / Whipple-shield perforation), **M2C** (multi-material hydrocode with coupled non-ideal Saha ionisation), **miluphcuda** (CUDA SPH with Tillotson EOS on the `sph` branch), **OpenCourant / OpenRadioss** (macroscopic SPH plate & Whipple-shield perforation), **Idefix** / **OpenMHD** (spherical, 2D half-space oblique, and 3D magnetised plume cavities), and **PIConGPU** / **WarpX** (electromagnetic PIC)—using the same material library and state handoffs.

---

## Quick Start

Install from source (Python ≥ 3.9, NumPy, SciPy, PyYAML):

```bash
pip install -e .
```

Verify the environment and run the published benchmark suite:

```bash
HVI_EMP_WORKERS=1 python -m hvi_emp doctor
python -m hvi_emp validate
```

Run a reference hypervelocity impact (1 pg Fe → Al at 50 km/s, normal incidence):

```bash
python -m hvi_emp run --projectile Fe --target Al --mass 1e-12 --velocity 50e3 --eos-model tillotson --expansion-model 2T
```

Or from Python:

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

## Four-Stage Physics Architecture

Each stage consumes a compact physical state from the preceding stage, allowing the reduced chain and external production solvers to be mixed freely.

| Stage | Physical Regime | Reduced Model (`hvi_emp`) | Production Solver Bridges |
| :--- | :--- | :--- | :--- |
| **1. Impact & Ionisation** | Shock compression, isentropic release, phase partition, multi-species Saha + Ebeling–Padé IPD, cratering & plate perforation | `eos.py`, `impact.py`, `ionization.py`, `jetting.py` | **M2C** (2D/3D FV + non-ideal Saha), **miluphcuda** (2D/3D CUDA SPH + Saha, `sph` branch), **LAMMPS** (nm-scale MD, oblique & thin-plate/Whipple), **OpenCourant / OpenRadioss** (mm/cm SPH plate & Whipple perforation), iSALE (optional) |
| **2. Plume Expansion** | Self-similar 1T / 2T Anisimov expansion, three-body & radiative freeze-out, Raizer diamagnetic cavity, field-line draping | `expansion.py`, `expansion_2t.py`, `radiation.py`, `magnetic.py` | **Idefix** (spherical, 2D half-space oblique, & 3D GPU MHD), **OpenMHD** (Cartesian CPU/GPU MHD) |
| **3. EMP Radiation** | Resonant-shell & broadband dipole radiation with closure bracket, ground-plane image, WKB plasma cutoff | `emp.py` | **PIConGPU** (GPU-native 3D3V EM PIC, `probes_only` mode), **WarpX** (CPU/CUDA EM PIC & 2D-RZ Theta-Implicit M2C handoff) |
| **4. Spacecraft Coupling** | Implicit floating-potential charging, breakdown/ESD risk, Bethe slot shielding, wall skin depth, loop/monopole induction | `coupling.py`, `pipeline.py` | Downstream consumer of reduced or PIC/MHD fields |

---

## Validation Snapshot

Every physics module is verified against both internal conservation laws (`scripts/physics_audit.py`: **575 / 575** invariants passing) and published experimental or hydrocode benchmarks (`python -m hvi_emp validate`: **34 / 36** passing, 2 explicitly tracked open items).

| Quantity | Model | Reference | Source |
| :--- | :--- | :--- | :--- |
| Al shock thresholds (linear / Tillotson) | 94 / 374 / 1504 GPa (84 / 161 / 587 GPa) | 80–95 / 165–380 / 500–1500 GPa | Ahrens & O'Keefe (1972); SESAME |
| Fe → Al charge-yield velocity exponent $\beta$ (40–72 km/s) | 4.12 (Tillotson + 2T) / 6.74 (linear + 1T) | 3.48 ± 0.4 | Close et al. (2013) |
| Fe → W 916 MHz narrowband E-field at 0.3 m | Bracketed by $\delta = \xi\lambda_D$ ($\xi = 1\text{–}100$, calibrated $\xi = 30$) | 1.9 mV/m | Close et al. (2013); Fletcher & Close (2017) |
| W → Al 40 km/s multi-species Saha $T_e$ | 0.94 eV | ~1.0 eV | Fletcher (2021) |

> **Scope & Uncertainty:** Absolute EMP amplitude carries a ~191× closure uncertainty across the $\delta = \xi\lambda_D$ bracket because charge-separation dynamics are not resolved in the reduced model. Use PIC (`PIConGPU` or `WarpX`) to replace this closure when absolute field amplitude is critical. See [Validation & Uncertainty](docs/physics/validation.md) for the full breakdown of all 36 checks and open physics gaps.

---

## Documentation

### Getting Started
- [Installation](docs/getting-started/installation.md) — Python environment, optional solvers (M2C, LAMMPS, `miluphcuda`, OpenCourant/OpenRadioss, Idefix, OpenMHD, PIConGPU, WarpX), GPU toolchains (CUDA ≥ 12.8 & Kokkos ≥ 4.7 for RTX 50-series), ParaView, and isolated `ffmpeg-env`.
- [Quickstart](docs/getting-started/quickstart.md) — First single impact, reading output blocks and validity warnings, running sweeps, and generating quicklook figures.

### User Guides
- [Reduced Model & Batch Workflows](docs/guides/reduced-model.md) — CLI, Python API recipes, Hydra configuration, Slurm parameter arrays, and Snakemake DAGs.
- [Multiphysics Waterfall](docs/guides/multiphysics-waterfall.md) — End-to-end production workflow across LAMMPS (oblique & thin-plate/Whipple), `miluphcuda` CUDA SPH, OpenCourant SPH perforation, M2C, Idefix (including 2D half-space Fig. 6 draping) / OpenMHD, PIConGPU / WarpX, and unattended `campaign_queue.py` scheduling.
- [Visualization & ParaView Pipeline](docs/guides/visualization.md) — `.vti`/`.vtp` volume and particle scenes, Fraunhofer side-on plate/Whipple renders, Fletcher Fig. 6 MHD/SPH 3-panel movies, field provenance tags, headless `pvbatch`, and `scripts/pipeline.sh`.
- [Troubleshooting](docs/guides/troubleshooting.md) — Symptom-to-fix index for solver builds, MPI/CUDA traps, M2C failure modes, Kokkos VRAM limits, and rendering issues.

### Physics & Verification
- [Physical Model & Theory](docs/physics/theory.md) — Equations, closures, citations, and explicit modelling boundaries across Stages 1–4.
- [Validation & Uncertainty](docs/physics/validation.md) — Benchmark suite (36 cases, `--csv` DOI export), physics audit (575 invariants), Tillotson + 2T $\beta$ progression, and the ~191× EMP closure bracket.
- [Materials & Equations of State](docs/physics/materials.md) — Built-in YAML material library, physics-bound validation, custom materials, and `TabularEOS` (SESAME/ANEOS).
- [Paper Figures & Reproducibility](paper/README.md) — Reproducible manuscript figures, CSV data tables, and checksummed manifest (`python paper/make_figures.py`).

### Reference & Development
- [API Reference](docs/reference/api.md) — `run_scenario`, stage-level signatures, and result-object fields.
- [Performance & Scaling](docs/reference/performance.md) — CPU/GPU scaling rules, MD and M2C cost models, and `scripts/benchmark.py`.
- [Contributing](CONTRIBUTING.md) — Running the test suite, physics audit gate, and coding conventions.
- [Changelog](CHANGELOG.md) — Version history and notable fixes.

---

## Citation

Use GitHub's **Cite this repository** button (backed by [`CITATION.cff`](CITATION.cff)) to cite `hvi-emp`. For the underlying physical models, see the full reference list in [Physical Model & Theory](docs/physics/theory.md#references) and the DOI-indexed validation sources in [`hvi_emp/references.py`](hvi_emp/references.py) (exportable via `python -m hvi_emp validate --csv validation.csv`).
